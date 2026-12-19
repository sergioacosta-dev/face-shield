"""Smoke test: the engine must load FaceNet + MTCNN on current PyTorch.

Regression for PyTorch >= 2.6 rejecting facenet-pytorch's old-format weights
(weights_only=True default). Runs offline once the weights are cached.
Run: python test_load.py   (or pytest test_load.py)
"""
import torch
from PIL import Image
from adversarial_engine import AdversarialEngine


def test_engine_loads_and_detects_nothing_in_blank_image():
    engine = AdversarialEngine()
    engine._load()
    assert engine._model is not None and engine._detector is not None
    assert engine.detect_faces(Image.new("RGB", (160, 160), "white")) == []


def test_load_does_not_leave_torch_load_patched():
    before = torch.load
    AdversarialEngine()._load()
    assert torch.load is before


def test_pgd_actually_moves_the_noise():
    """Regression: PGD started at the original, where the gradient is exactly 0, so
    sign() was 0 and ~2/3 of real face crops came out unprotected."""
    torch.manual_seed(0)
    engine = AdversarialEngine()
    engine._load()
    # smooth image: a face-like input (random noise does not reproduce the zero gradient)
    base = torch.linspace(-0.6, 0.6, 160).expand(3, 160, 160).contiguous()
    adv = engine._pgd(base, 0.10, 20)
    assert float((adv.cpu() - base).abs().max()) > 0.05


if __name__ == "__main__":
    test_pgd_actually_moves_the_noise()
    test_engine_loads_and_detects_nothing_in_blank_image()
    test_load_does_not_leave_torch_load_patched()
    print("ok")
