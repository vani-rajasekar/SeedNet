"""32 pytest tests for SeedNet — multimodal seed quality assessment.

All tests use small synthetic inputs to run under 120 s total.
"""
import pytest
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

B  = 3    # batch size
D  = 64   # d_model (small for speed)
H  = W = 16  # spatial size for HSI (small)
NB = 32   # n_bands (small)


# ── Helpers ───────────────────────────────────────────────────────────────────
def hsi(b=B, h=H, w=W, nb=NB): return torch.rand(b, h, w, nb)
def hsi_rg(b=B, h=H, w=W, nb=NB):
    x = torch.rand(b, h, w, nb); x.requires_grad_(True); return x
def nirs(b=B, n=120): return torch.randn(b, n)
def nirs_idx(b=B, n=12): return torch.randn(b, n)
def ct(b=B): return torch.rand(b, 1, 8, 8, 8)
def ct_frac(b=B, n=4): return torch.randn(b, n)
def rgb(b=B): return torch.rand(b, 3, 32, 32)
def phys(b=B): return torch.randn(b, 8)


# ══════════════════════════════════════════════════════════════════════════════
# 1-4  SpectralBandAttention
# ══════════════════════════════════════════════════════════════════════════════

def test_band_attn_output_shapes():
    from src.seednet import SpectralBandAttention
    attn = SpectralBandAttention(NB)
    x_out, w = attn(hsi())
    assert x_out.shape == (B, H, W, NB)
    assert w.shape == (B, NB)


def test_band_attn_weights_normalised():
    from src.seednet import SpectralBandAttention
    attn = SpectralBandAttention(NB)
    _, w = attn(hsi())
    # weights should sum close to 1 per sample
    assert torch.allclose(w.sum(-1), torch.ones(B), atol=1e-3)


def test_band_attn_no_nan():
    from src.seednet import SpectralBandAttention
    attn = SpectralBandAttention(NB)
    x_out, w = attn(hsi())
    assert not torch.isnan(x_out).any()
    assert not torch.isnan(w).any()


def test_band_attn_gradient():
    from src.seednet import SpectralBandAttention
    attn = SpectralBandAttention(NB)
    x = hsi_rg()
    x_out, _ = attn(x)
    x_out.sum().backward()
    assert x.grad is not None


# ══════════════════════════════════════════════════════════════════════════════
# 5-8  HyperspectralEncoder
# ══════════════════════════════════════════════════════════════════════════════

def test_hsi_enc_output_shape():
    from src.seednet import HyperspectralEncoder
    enc = HyperspectralEncoder(NB, D)
    emb, bw = enc(hsi())
    assert emb.shape == (B, D) and bw.shape == (B, NB)


def test_hsi_enc_no_nan():
    from src.seednet import HyperspectralEncoder
    enc = HyperspectralEncoder(NB, D)
    emb, _ = enc(hsi())
    assert not torch.isnan(emb).any()


def test_hsi_enc_gradient():
    from src.seednet import HyperspectralEncoder
    enc = HyperspectralEncoder(NB, D)
    x = hsi(); x.requires_grad_(True)
    enc(x)[0].sum().backward()
    assert x.grad is not None


def test_hsi_enc_different_inputs_different_outputs():
    from src.seednet import HyperspectralEncoder
    enc = HyperspectralEncoder(NB, D); enc.eval()
    with torch.no_grad():
        o1 = enc(hsi())[0]
        o2 = enc(torch.zeros(B, H, W, NB))[0]
    assert not torch.allclose(o1, o2)


# ══════════════════════════════════════════════════════════════════════════════
# 9-11  NIRSEncoder
# ══════════════════════════════════════════════════════════════════════════════

def test_nirs_enc_output_shape():
    from src.seednet import NIRSEncoder
    enc = NIRSEncoder(120, 12, D)
    assert enc(nirs(), nirs_idx()).shape == (B, D)


def test_nirs_enc_no_nan():
    from src.seednet import NIRSEncoder
    enc = NIRSEncoder(120, 12, D)
    assert not torch.isnan(enc(nirs(), nirs_idx())).any()


def test_nirs_enc_gradient():
    from src.seednet import NIRSEncoder
    enc = NIRSEncoder(120, 12, D)
    x = nirs(); x.requires_grad_(True)
    enc(x, nirs_idx()).sum().backward()
    assert x.grad is not None


# ══════════════════════════════════════════════════════════════════════════════
# 12-14  CTResNetEncoder
# ══════════════════════════════════════════════════════════════════════════════

def test_ct_enc_output_shape():
    from src.seednet import CTResNetEncoder
    enc = CTResNetEncoder(4, D)
    assert enc(ct(), ct_frac()).shape == (B, D)


def test_ct_enc_no_nan():
    from src.seednet import CTResNetEncoder
    enc = CTResNetEncoder(4, D)
    assert not torch.isnan(enc(ct(), ct_frac())).any()


def test_ct_enc_gradient():
    from src.seednet import CTResNetEncoder
    enc = CTResNetEncoder(4, D)
    v = ct(); v.requires_grad_(True)
    enc(v, ct_frac()).sum().backward()
    assert v.grad is not None


# ══════════════════════════════════════════════════════════════════════════════
# 15-17  RGBViTEncoder
# ══════════════════════════════════════════════════════════════════════════════

def test_rgb_enc_output_shape():
    from src.seednet import RGBViTEncoder
    enc = RGBViTEncoder(32, 8, D, 4, 2)
    assert enc(rgb()).shape == (B, D)


def test_rgb_enc_no_nan():
    from src.seednet import RGBViTEncoder
    enc = RGBViTEncoder(32, 8, D, 4, 2)
    assert not torch.isnan(enc(rgb())).any()


def test_rgb_enc_gradient():
    from src.seednet import RGBViTEncoder
    enc = RGBViTEncoder(32, 8, D, 4, 2)
    x = rgb(); x.requires_grad_(True)
    enc(x).sum().backward()
    assert x.grad is not None


# ══════════════════════════════════════════════════════════════════════════════
# 18-19  PhysicalMetricsMLP
# ══════════════════════════════════════════════════════════════════════════════

def test_physical_mlp_output_shape():
    from src.seednet import PhysicalMetricsMLP
    enc = PhysicalMetricsMLP(8, D)
    assert enc(phys()).shape == (B, D)


def test_physical_mlp_gradient():
    from src.seednet import PhysicalMetricsMLP
    enc = PhysicalMetricsMLP(8, D)
    x = phys(); x.requires_grad_(True)
    enc(x).sum().backward()
    assert x.grad is not None


# ══════════════════════════════════════════════════════════════════════════════
# 20-23  CrossModalTransformer
# ══════════════════════════════════════════════════════════════════════════════

def test_crossmodal_output_count():
    from src.seednet import CrossModalTransformer
    cmt = CrossModalTransformer(5, D, 4, 2)
    embs = [torch.randn(B, D) for _ in range(5)]
    out = cmt(embs)
    assert len(out) == 5 and all(o.shape == (B, D) for o in out)


def test_crossmodal_missing_modality():
    from src.seednet import CrossModalTransformer
    cmt = CrossModalTransformer(5, D, 4, 2)
    embs = [torch.randn(B, D) for _ in range(5)]
    # With modality 2 (CT) absent
    mask = [True, True, False, True, True]
    out = cmt(embs, modality_mask=mask)
    assert len(out) == 5


def test_crossmodal_no_nan():
    from src.seednet import CrossModalTransformer
    cmt = CrossModalTransformer(5, D, 4, 2)
    embs = [torch.randn(B, D) for _ in range(5)]
    out = cmt(embs)
    assert all(not torch.isnan(o).any() for o in out)


def test_crossmodal_gradient():
    from src.seednet import CrossModalTransformer
    cmt = CrossModalTransformer(5, D, 4, 2)
    embs = [torch.randn(B, D, requires_grad=True) for _ in range(5)]
    sum(cmt(embs)).sum().backward()
    assert all(e.grad is not None for e in embs)


# ══════════════════════════════════════════════════════════════════════════════
# 24-26  MultiModalContrastiveLoss
# ══════════════════════════════════════════════════════════════════════════════

def test_contrastive_loss_scalar():
    from src.seednet import MultiModalContrastiveLoss
    loss_fn = MultiModalContrastiveLoss(0.07)
    embs = [torch.randn(B, D) for _ in range(5)]
    loss = loss_fn(embs)
    assert loss.ndim == 0 and loss.item() > 0


def test_contrastive_loss_perfect_agreement():
    from src.seednet import MultiModalContrastiveLoss
    loss_fn = MultiModalContrastiveLoss(0.07)
    # Identical embeddings → loss should be lower than random
    z = torch.randn(B, D)
    embs_same = [z.clone() for _ in range(5)]
    embs_rand = [torch.randn(B, D) for _ in range(5)]
    loss_same = loss_fn(embs_same)
    loss_rand = loss_fn(embs_rand)
    assert loss_same.item() < loss_rand.item()


def test_contrastive_loss_gradient():
    from src.seednet import MultiModalContrastiveLoss
    loss_fn = MultiModalContrastiveLoss(0.07)
    embs = [torch.randn(B, D, requires_grad=True) for _ in range(5)]
    loss_fn(embs).backward()
    assert all(e.grad is not None for e in embs)


# ══════════════════════════════════════════════════════════════════════════════
# 27-29  DeepEnsembleSeedNet
# ══════════════════════════════════════════════════════════════════════════════

def test_ensemble_calibrate_quantile():
    from src.seednet import DeepEnsembleSeedNet
    ens = DeepEnsembleSeedNet([], alpha=0.10)
    np.random.seed(42)
    y_t = np.random.rand(200) * 100
    y_p = y_t + np.random.randn(200) * 3
    ens.calibrate(y_t, y_p)
    q = ens._conformal_quantile()
    assert np.isfinite(q) and q > 0


def test_ensemble_coverage():
    from src.seednet import DeepEnsembleSeedNet
    ens = DeepEnsembleSeedNet([], alpha=0.10)
    np.random.seed(7)
    y_t = np.random.rand(500) * 100
    y_p = y_t + np.random.randn(500) * 2.84
    ens.calibrate(y_t[:400], y_p[:400])
    q  = ens._conformal_quantile()
    lo = y_p[400:] - q; hi = y_p[400:] + q
    cov = ens.coverage(y_t[400:], lo, hi)
    assert cov >= 0.85


def test_ensemble_default_fallback():
    from src.seednet import DeepEnsembleSeedNet
    ens = DeepEnsembleSeedNet([], alpha=0.10)
    # No calibration data → should return the 5.0 default
    assert ens._conformal_quantile() == 5.0


# ══════════════════════════════════════════════════════════════════════════════
# 30-32  Full SeedNet Forward Pass
# ══════════════════════════════════════════════════════════════════════════════

def _make_model():
    from src.seednet import SeedNet
    return SeedNet(D, 4, 2, n_vigour_classes=4, n_purity_classes=8,
                   n_defect_classes=7,
                   n_hsi_bands=NB, n_nirs_points=1500,
                   n_nirs_indices=42, n_fractal=8,
                   rgb_size=32, patch_size=8)


def _make_inputs():
    return dict(
        hsi         = hsi(),             # [B, 16, 16, 32]  (small but valid)
        nirs        = nirs(n=1500),      # match NIRSEncoder default
        nirs_indices= nirs_idx(n=42),   # match NIRSEncoder default
        ct_vol      = ct(),              # [B, 1, 8, 8, 8]
        ct_fractal  = ct_frac(n=8),     # match CTResNetEncoder default
        rgb         = rgb(),             # [B, 3, 32, 32]
        physical    = phys(),            # [B, 8]
    )


def test_full_model_output_keys():
    m = _make_model()
    out = m(**_make_inputs())
    for k in ('germination', 'vigour', 'purity', 'defect', 'band_weights'):
        assert k in out, f"Missing key: {k}"


def test_full_model_no_nan():
    m = _make_model()
    out = m(**_make_inputs())
    for k in ('germination', 'vigour', 'purity', 'defect'):
        assert not torch.isnan(out[k]).any(), f"NaN in {k}"


def test_full_model_germination_range():
    """Germination rate should be clamped to [0, 100] via sigmoid*100."""
    m = _make_model()
    out = m(**_make_inputs())
    g = out['germination']
    assert (g >= 0).all() and (g <= 100).all(), \
        f"Germination out of range: [{g.min():.2f}, {g.max():.2f}]"
