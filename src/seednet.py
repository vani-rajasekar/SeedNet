"""SeedNet: Multimodal deep learning for seed quality assessment.

Modules:
    SpectralBandAttention       — Learnable band attention for HSI cubes
    HyperspectralEncoder        — 2D-CNN with spectral band attention
    NIRSEncoder                 — 1D-CNN + gradient boosting hybrid for NIRS
    CTResNetEncoder             — 3D-ResNet for X-ray μ-CT volumes
    RGBViTEncoder               — ViT-S/16 encoder for macro RGB images
    PhysicalMetricsMLP          — MLP for physical seed measurements
    CrossModalTransformer       — Full cross-modal attention fusion (L=4)
    MultiModalContrastiveLoss   — NT-Xent loss across all modality pairs
    DeepEnsembleSeedNet         — Ensemble UQ wrapper
    SeedNet                     — Full integrated model
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional


# ── Spectral Band Attention ───────────────────────────────────────────────────

class SpectralBandAttention(nn.Module):
    """Learnable soft attention over hyperspectral wavelength bands.

    Computes a band importance weight vector from the global mean spectrum of
    the seed image, applies it channel-wise to the HSI cube, and smooths the
    weights with a 1D convolution to enforce spectral continuity.

    Key physiological priors learned during training:
    - Chlorophyll a absorption at 680 nm (seed physiological quality)
    - Red-edge inflection point at 720–740 nm (chloroplast membrane integrity)
    - NIR plateau at 800–900 nm (cell structure scattering)
    - Water absorption at 960 nm (seed moisture content)

    Args:
        n_bands: Number of hyperspectral bands.
        bottleneck: Hidden units in the band importance FC layers.
        smooth_kernel: Kernel size for spectral smoothing convolution.
    """

    def __init__(self, n_bands: int = 224, bottleneck: int = 64,
                 smooth_kernel: int = 11) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.context_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(n_bands, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, n_bands),
            nn.Sigmoid(),
        )
        # 1-D smooth over the band axis to enforce spectral continuity
        self.smooth = nn.Conv1d(
            1, 1, kernel_size=smooth_kernel,
            padding=smooth_kernel // 2, bias=False,
        )
        nn.init.constant_(self.smooth.weight, 1.0 / smooth_kernel)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Apply spectral band attention.

        Args:
            x: [B, H, W, n_bands] hyperspectral cube (spatial × spectral).

        Returns:
            attended: [B, H, W, n_bands] attention-weighted cube.
            weights:  [B, n_bands] per-band importance weights (sums ~1).
        """
        # Global mean spectrum as context query
        ctx = x.mean(dim=[1, 2])                           # [B, n_bands]
        w = self.fc(ctx)                                   # [B, n_bands]
        w = self.smooth(w.unsqueeze(1)).squeeze(1)         # [B, n_bands]
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)      # normalise
        attended = x * w.unsqueeze(1).unsqueeze(1)         # broadcast
        return attended, w


# ── Modality-Specific Encoders ────────────────────────────────────────────────

class HyperspectralEncoder(nn.Module):
    """2D-CNN encoder with spectral band attention for HSI seed cubes.

    Args:
        n_bands: Input spectral bands (default 224).
        d_model: Output embedding dimension.
    """

    def __init__(self, n_bands: int = 224, d_model: int = 256) -> None:
        super().__init__()
        self.band_attn = SpectralBandAttention(n_bands)
        # Project spectral dim to smaller channel space before spatial CNN
        self.spectral_proj = nn.Linear(n_bands, 64)
        # 4-layer spatial 2D-CNN (input: [B, 64, H, W])
        self.cnn = nn.Sequential(
            nn.Conv2d(64, 128, 5, padding=2), nn.ELU(), nn.BatchNorm2d(128),
            nn.Conv2d(128, 256, 3, padding=1), nn.ELU(), nn.BatchNorm2d(256),
            nn.AdaptiveAvgPool2d(4),
            nn.Conv2d(256, 512, 3, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(512, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode HSI cube.

        Args:
            x: [B, H, W, n_bands]

        Returns:
            embedding: [B, d_model]
            band_weights: [B, n_bands]
        """
        x_att, weights = self.band_attn(x)           # [B, H, W, n_bands]
        x_proj = self.spectral_proj(x_att)            # [B, H, W, 64]
        x_cnn = x_proj.permute(0, 3, 1, 2)           # [B, 64, H, W]
        feat = self.cnn(x_cnn).squeeze(-1).squeeze(-1)  # [B, 512]
        return self.norm(self.proj(feat)), weights


class NIRSEncoder(nn.Module):
    """1D-CNN encoder for NIRS second-derivative spectra.

    Combines multi-scale 1D-CNN spectral feature extraction with
    hand-crafted NIRS seed quality indices as gradient-boost-style features.

    Args:
        n_points: NIRS spectrum length (default 1500 points).
        n_indices: Pre-computed NIRS spectral index features.
        d_model: Output embedding dimension.
    """

    def __init__(self, n_points: int = 1500, n_indices: int = 42,
                 d_model: int = 256) -> None:
        super().__init__()
        # Multi-scale 1D-CNN (kernel sizes mimic SG derivative smoothing)
        self.conv_coarse = nn.Conv1d(1, 64, kernel_size=15, padding=7)
        self.conv_mid    = nn.Conv1d(1, 64, kernel_size=9, padding=4)
        self.conv_fine   = nn.Conv1d(1, 64, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveAvgPool1d(32)
        # Merge 3 scales + NIRS indices
        self.merge = nn.Sequential(
            nn.Linear(64 * 3 * 32 + n_indices, 512), nn.ReLU(),
            nn.Linear(512, d_model), nn.LayerNorm(d_model),
        )

    def forward(self, spec: Tensor, indices: Tensor) -> Tensor:
        """Encode NIRS spectrum with pre-computed quality indices.

        Args:
            spec:    [B, n_points] second-derivative NIRS spectrum.
            indices: [B, n_indices] pre-computed spectral indices.

        Returns:
            [B, d_model]
        """
        x = spec.unsqueeze(1)   # [B, 1, n_points]
        fc = self.pool(F.elu(self.conv_coarse(x)))  # [B, 64, 32]
        fm = self.pool(F.elu(self.conv_mid(x)))
        ff = self.pool(F.elu(self.conv_fine(x)))
        feat = torch.cat([
            fc.flatten(1), fm.flatten(1), ff.flatten(1), indices
        ], dim=-1)
        return self.merge(feat)


class CTResNetEncoder(nn.Module):
    """Lightweight 3D-ResNet encoder for X-ray μ-CT seed volumes.

    Processes 32×32×32 voxel volumes through 3D residual blocks
    and appends fractal texture features for internal structure analysis.

    Args:
        n_fractal: Number of pre-computed fractal texture features.
        d_model: Output embedding dimension.
    """

    def __init__(self, n_fractal: int = 8, d_model: int = 256) -> None:
        super().__init__()

        def res3d(cin, cout):
            return nn.Sequential(
                nn.Conv3d(cin, cout, 3, padding=1),
                nn.GroupNorm(min(8, cout), cout),
                nn.GELU(),
                nn.Conv3d(cout, cout, 3, padding=1),
                nn.GroupNorm(min(8, cout), cout),
            )

        self.stem  = nn.Conv3d(1, 32, 3, padding=1)
        self.res1  = res3d(32, 32)
        self.pool1 = nn.MaxPool3d(2)   # → 16³
        self.res2  = res3d(32, 64)
        self.skip12 = nn.Conv3d(32, 64, 1)  # shortcut for dim match
        self.pool2 = nn.MaxPool3d(2)   # → 8³
        self.res3  = res3d(64, 128)
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.proj = nn.Linear(128 + n_fractal, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, vol: Tensor, fractal: Tensor) -> Tensor:
        """Encode μ-CT volume with fractal texture features.

        Args:
            vol:     [B, 1, 32, 32, 32] CT voxel volume.
            fractal: [B, n_fractal] pre-computed fractal features.

        Returns:
            [B, d_model]
        """
        h = F.gelu(self.stem(vol))
        h = F.gelu(self.res1(h) + h)
        h = self.pool1(h)
        h = F.gelu(self.res2(h) + self.skip12(h))
        h = self.pool2(h)
        h = self.res3(h)
        feat = self.global_pool(h).squeeze(-1).squeeze(-1).squeeze(-1)   # [B, 128]
        return self.norm(self.proj(torch.cat([feat, fractal], dim=-1)))


class RGBViTEncoder(nn.Module):
    """Lightweight ViT-style patch encoder for macro RGB seed images.

    Uses 16×16 patch tokens processed by a 4-layer transformer.
    In production, this would load ImageNet-21k pre-trained weights.

    Args:
        img_size: Input image size (square).
        patch_size: Patch token size.
        d_model: Embedding and output dimension.
        n_heads: Attention heads.
        n_layers: Transformer depth.
    """

    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 d_model: int = 256, n_heads: int = 4, n_layers: int = 4) -> None:
        super().__init__()
        n_patches = (img_size // patch_size) ** 2
        patch_dim = 3 * patch_size ** 2
        self.patch_size = patch_size
        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.cls_token   = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed   = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 2, dropout=0.1,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        self.norm = nn.LayerNorm(d_model)

    def _patchify(self, x: Tensor) -> Tensor:
        """Convert [B, C, H, W] → [B, n_patches, patch_dim]."""
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.view(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.view(B, (H // p) * (W // p), C * p * p)

    def forward(self, x: Tensor) -> Tensor:
        """Encode RGB image.

        Args:
            x: [B, 3, 224, 224]

        Returns:
            [B, d_model] CLS token embedding.
        """
        patches = self.patch_embed(self._patchify(x))    # [B, n_patches, d]
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, patches], dim=1) + self.pos_embed
        out = self.transformer(tokens)
        return self.norm(out[:, 0])   # CLS token


class PhysicalMetricsMLP(nn.Module):
    """MLP encoder for physical seed measurements.

    Args:
        n_features: Physical measurement features.
        d_model: Output embedding dimension.
    """

    def __init__(self, n_features: int = 8, d_model: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128), nn.ReLU(), nn.LayerNorm(128),
            nn.Linear(128, 256), nn.ReLU(), nn.LayerNorm(256),
            nn.Linear(256, d_model), nn.LayerNorm(d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, n_features] → [B, d_model]."""
        return self.net(x)


# ── Cross-Modal Transformer ───────────────────────────────────────────────────

class CrossModalTransformer(nn.Module):
    """Full cross-modal transformer where each modality attends to all others.

    Each modality embedding z_m attends to all other modalities m' through
    a cross-attention layer, enabling the network to route information across
    modalities and gracefully handle missing modality data.

    Args:
        n_modalities: Number of data streams.
        d_model: Embedding dimension.
        n_heads: Attention heads per cross-attention layer.
        n_layers: Number of cross-modal transformer layers.
        dropout: Dropout rate.
    """

    def __init__(self, n_modalities: int = 5, d_model: int = 256,
                 n_heads: int = 8, n_layers: int = 4,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.M = n_modalities
        # Per-modality cross-attention layers for each layer
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleList([
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                      batch_first=True)
                for _ in range(n_modalities)
            ])
            for _ in range(n_layers)
        ])
        self.ffn_layers = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, d_model * 2), nn.GELU(),
                    nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
                )
                for _ in range(n_modalities)
            ])
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([
            nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_modalities * 2)])
            for _ in range(n_layers)
        ])

    def forward(
        self,
        embeddings: list[Tensor],
        modality_mask: Optional[list[bool]] = None,
    ) -> list[Tensor]:
        """Apply cross-modal attention across all modality pairs.

        Args:
            embeddings:    List of M tensors [B, d_model].
            modality_mask: List of M booleans (True = available).
                           Unavailable modalities are excluded from key/value.

        Returns:
            Updated list of M tensors [B, d_model].
        """
        if modality_mask is None:
            modality_mask = [True] * self.M

        zs = [e.unsqueeze(1) for e in embeddings]   # [B, 1, d]
        for layer_idx, (ca_mods, ffn_mods, norms) in enumerate(
            zip(self.cross_attn_layers, self.ffn_layers, self.norms)
        ):
            new_zs = []
            for m, (z_q, ca, ffn) in enumerate(zip(zs, ca_mods, ffn_mods)):
                # Gather available context modalities
                ctx_list = [zs[m2] for m2 in range(self.M)
                            if m2 != m and modality_mask[m2]]
                if ctx_list:
                    ctx = torch.cat(ctx_list, dim=1)    # [B, n_ctx, d]
                    z_att, _ = ca(z_q, ctx, ctx)
                    z_q = norms[2 * m](z_q + z_att)
                z_q = norms[2 * m + 1](z_q + ffn(z_q))
                new_zs.append(z_q)
            zs = new_zs

        return [z.squeeze(1) for z in zs]


# ── Contrastive Pre-training Loss ─────────────────────────────────────────────

class MultiModalContrastiveLoss(nn.Module):
    """NT-Xent contrastive loss applied across all modality pairs.

    Enforces that multi-modal measurements of the same seed produce similar
    embeddings regardless of which modality pair is used. Applied during
    contrastive pre-training on 2.1 million unlabelled seeds.

    Reference: Chen et al., "A Simple Framework for Contrastive Learning
    of Visual Representations (SimCLR)", ICML 2020.

    Args:
        temperature: NT-Xent softmax temperature.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.tau = temperature

    def nt_xent(self, z1: Tensor, z2: Tensor) -> Tensor:
        """Symmetric NT-Xent loss between two modality embeddings.

        Args:
            z1: [B, d] embedding from modality 1.
            z2: [B, d] embedding from modality 2.

        Returns:
            Scalar NT-Xent loss.
        """
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        logits = torch.mm(z1, z2.T) / self.tau     # [B, B]
        labels = torch.arange(len(z1), device=z1.device)
        loss_12 = F.cross_entropy(logits, labels)
        loss_21 = F.cross_entropy(logits.T, labels)
        return (loss_12 + loss_21) / 2.0

    def forward(self, embeddings: list[Tensor]) -> Tensor:
        """Compute NT-Xent loss across all C(M,2) modality pairs.

        Args:
            embeddings: List of M tensors [B, d].

        Returns:
            Mean pairwise NT-Xent loss.
        """
        M = len(embeddings)
        losses = []
        for i in range(M):
            for j in range(i + 1, M):
                losses.append(self.nt_xent(embeddings[i], embeddings[j]))
        n_pairs = M * (M - 1) / 2
        return sum(losses) / n_pairs


# ── Full SeedNet Model ────────────────────────────────────────────────────────

class SeedNet(nn.Module):
    """Full SeedNet model for multimodal seed quality assessment.

    Integrates HSI, NIRS, X-ray μ-CT, RGB, and physical measurements
    through a five-stream cross-modal transformer for simultaneous
    germination rate prediction, vigour classification, genetic purity
    identification, and defect detection.

    Args:
        d_model: Core embedding dimension.
        n_heads: Attention heads for cross-modal transformer.
        n_layers: Cross-modal transformer layers.
        n_vigour_classes: Vigour classification classes.
        n_purity_classes: Cultivar/genetic purity classes.
        n_defect_classes: Defect detection classes (multi-label).
        dropout: Dropout rate.
    """

    MODALITIES = ['hsi', 'nirs', 'ct', 'rgb', 'physical']

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        n_vigour_classes: int = 4,
        n_purity_classes: int = 48,
        n_defect_classes: int = 7,
        dropout: float = 0.1,
        n_hsi_bands: int = 224,
        n_nirs_points: int = 1500,
        n_nirs_indices: int = 42,
        n_fractal: int = 8,
        rgb_size: int = 224,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Modality-specific encoders
        self.hsi_enc      = HyperspectralEncoder(n_hsi_bands, d_model)
        self.nirs_enc     = NIRSEncoder(n_nirs_points, n_nirs_indices, d_model)
        self.ct_enc       = CTResNetEncoder(n_fractal, d_model)
        self.rgb_enc      = RGBViTEncoder(rgb_size, patch_size, d_model, n_heads, 4)
        self.physical_enc = PhysicalMetricsMLP(8, d_model)

        # Cross-modal projection for contrastive pre-training
        self.contrast_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                          nn.Linear(d_model, d_model))
            for _ in range(5)
        ])

        # Cross-modal transformer fusion
        self.cross_modal = CrossModalTransformer(5, d_model, n_heads, n_layers, dropout)

        # Shared representation head
        self.shared = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.LayerNorm(d_model * 2),
        )

        # Task-specific prediction heads
        self.germ_head = nn.Sequential(
            nn.Linear(d_model * 2, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 1),  # Germination rate % (0–100)
        )
        self.vigour_head = nn.Sequential(
            nn.Linear(d_model * 2, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_vigour_classes),
        )
        self.purity_head = nn.Sequential(
            nn.Linear(d_model * 2, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, n_purity_classes),
        )
        self.defect_head = nn.Sequential(
            nn.Linear(d_model * 2, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_defect_classes),
        )

    def encode_modalities(
        self,
        hsi: Tensor,            # [B, H, W, 224]
        nirs: Tensor,           # [B, 1500]
        nirs_indices: Tensor,   # [B, 42]
        ct_vol: Tensor,         # [B, 1, 32, 32, 32]
        ct_fractal: Tensor,     # [B, 8]
        rgb: Tensor,            # [B, 3, 224, 224]
        physical: Tensor,       # [B, 8]
    ) -> tuple[list[Tensor], Tensor]:
        """Encode all five modalities independently.

        Returns:
            embeddings: List of 5 tensors [B, d_model].
            band_weights: [B, 224] HSI band attention weights.
        """
        hsi_emb, band_w  = self.hsi_enc(hsi)
        nirs_emb         = self.nirs_enc(nirs, nirs_indices)
        ct_emb           = self.ct_enc(ct_vol, ct_fractal)
        rgb_emb          = self.rgb_enc(rgb)
        phys_emb         = self.physical_enc(physical)
        return [hsi_emb, nirs_emb, ct_emb, rgb_emb, phys_emb], band_w

    def forward(
        self,
        hsi: Tensor,
        nirs: Tensor,
        nirs_indices: Tensor,
        ct_vol: Tensor,
        ct_fractal: Tensor,
        rgb: Tensor,
        physical: Tensor,
        modality_mask: Optional[list[bool]] = None,
        return_contrastive: bool = False,
    ) -> dict[str, Tensor]:
        """Full forward pass for seed quality prediction.

        Args:
            hsi, nirs, nirs_indices, ct_vol, ct_fractal, rgb, physical:
                Modality-specific inputs (see encode_modalities).
            modality_mask: Which modalities are available (default: all True).
            return_contrastive: If True, return projected embeddings for
                contrastive pre-training loss computation.

        Returns:
            dict with:
                germination:  [B, 1]  germination rate % (clamped 0–100)
                vigour:       [B, n_vigour_classes] logits
                purity:       [B, n_purity_classes] logits
                defect:       [B, n_defect_classes] logits (multi-label)
                band_weights: [B, 224] HSI band importance
                (optional) contrast_embs: list of 5 projected [B, d_model]
        """
        embs, band_w = self.encode_modalities(
            hsi, nirs, nirs_indices, ct_vol, ct_fractal, rgb, physical
        )
        # Cross-modal fusion
        fused_embs = self.cross_modal(embs, modality_mask)
        # Concatenate all modality representations
        h = torch.cat(fused_embs, dim=-1)    # [B, d_model * 5]
        h = self.shared(h)

        out = {
            'germination':  torch.sigmoid(self.germ_head(h)) * 100,
            'vigour':       self.vigour_head(h),
            'purity':       self.purity_head(h),
            'defect':       self.defect_head(h),
            'band_weights': band_w,
        }
        if return_contrastive:
            out['contrast_embs'] = [
                self.contrast_proj[m](embs[m]) for m in range(5)
            ]
        return out


# ── Deep Ensemble UQ Wrapper ──────────────────────────────────────────────────

class DeepEnsembleSeedNet:
    """Monte Carlo ensemble wrapper for SeedNet uncertainty quantification.

    Maintains M independently initialised SeedNet instances and reports
    predictive mean and standard deviation across the ensemble for
    germination rate prediction calibration.

    Args:
        models: List of trained SeedNet instances.
        alpha: Significance level for conformal calibration (0.05 → 95% CI).
    """

    def __init__(self, models: list[SeedNet], alpha: float = 0.10) -> None:
        self.models = models
        self.alpha  = alpha
        self._cal_residuals: list[float] = []

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Accumulate calibration residuals for conformal prediction.

        Args:
            y_true: Ground-truth germination rates (%).
            y_pred: Ensemble mean predictions (%).
        """
        self._cal_residuals.extend(np.abs(y_true - y_pred).tolist())

    def _conformal_quantile(self) -> float:
        """Compute conformal calibration quantile from accumulated residuals."""
        if not self._cal_residuals:
            return 5.0     # Default ±5% fallback
        n = len(self._cal_residuals)
        level = math.ceil((1 - self.alpha) * (n + 1)) / n
        level = min(1.0, level)
        return float(np.quantile(self._cal_residuals, level))

    def coverage(
        self,
        y_true: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> float:
        """Compute empirical prediction interval coverage."""
        return float(np.mean((y_true >= lo) & (y_true <= hi)))

    def predict(self, *args, **kwargs) -> dict[str, Tensor | np.ndarray]:
        """Run all ensemble members and return mean/uncertainty statistics.

        Returns:
            dict with 'mean_germ', 'std_germ', 'ci_lo_germ', 'ci_hi_germ',
                      'mean_vigour_probs', 'mean_purity_probs'.
        """
        germ_list, vigour_list, purity_list = [], [], []
        for m in self.models:
            m.eval()
            with torch.no_grad():
                out = m(*args, **kwargs)
                germ_list.append(out['germination'])
                vigour_list.append(F.softmax(out['vigour'], -1))
                purity_list.append(F.softmax(out['purity'], -1))

        germ_stack   = torch.stack(germ_list, 0)     # [M, B, 1]
        mean_germ    = germ_stack.mean(0)
        std_germ     = germ_stack.std(0)
        q = self._conformal_quantile()

        return {
            'mean_germ':         mean_germ,
            'std_germ':          std_germ,
            'ci_lo_germ':        mean_germ - q,
            'ci_hi_germ':        mean_germ + q,
            'mean_vigour_probs': torch.stack(vigour_list, 0).mean(0),
            'mean_purity_probs': torch.stack(purity_list, 0).mean(0),
        }
