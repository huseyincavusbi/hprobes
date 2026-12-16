"""Tests for optional 4-bit quantized model support (issue #93)."""

import builtins

import pytest
import torch

import hprobes.cett as cett
from hprobes.cett import precompute_col_norms


def _fake_quantized_module(weight_tensor, quant_state, *, state_on_module=False):
    packed = torch.zeros(2, 2, dtype=torch.uint8)
    weight = type("FakeWeight", (), {})()
    weight.data = packed
    weight.quant_state = None if state_on_module else quant_state

    class FakeModule:
        def __init__(self):
            self.weight = weight
            self.quant_state = quant_state if state_on_module else None

    return FakeModule(), packed


def test_precompute_col_norms_uses_dequantized_4bit_weight(monkeypatch):
    W = torch.tensor([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]])
    module, packed = _fake_quantized_module(W, object())
    seen = {}

    def fake_dequantize(weight_data, quant_state):
        seen["data"] = weight_data
        seen["state"] = quant_state
        return W

    monkeypatch.setattr(cett, "get_mlp_down_proj", lambda model, layer: module)
    monkeypatch.setattr(cett, "_dequantize_4bit", fake_dequantize)
    norms = precompute_col_norms(object(), [0])
    assert seen["data"] is packed
    assert seen["state"] is module.weight.quant_state
    assert norms[0].shape == (3,)
    torch.testing.assert_close(norms[0], torch.norm(W, dim=0))


def test_precompute_col_norms_reads_module_quant_state_fallback(monkeypatch):
    W = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    module, packed = _fake_quantized_module(W, object(), state_on_module=True)
    monkeypatch.setattr(cett, "get_mlp_down_proj", lambda model, layer: module)
    monkeypatch.setattr(
        cett, "_dequantize_4bit", lambda data, state: W if state is module.quant_state else None
    )
    norms = precompute_col_norms(object(), [0])
    torch.testing.assert_close(norms[0], torch.norm(W, dim=0))


def test_precompute_col_norms_rejects_packed_weight_without_state(monkeypatch):
    class PackedModule:
        weight = torch.zeros(2, 2, dtype=torch.uint8)

    monkeypatch.setattr(cett, "get_mlp_down_proj", lambda model, layer: PackedModule())
    with pytest.raises(ValueError, match="quant_state"):
        precompute_col_norms(object(), [0])


def test_dequantize_4bit_requires_bitsandbytes(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("bitsandbytes"):
            raise ImportError("no bitsandbytes")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"hprobes\[quant\]"):
        cett._dequantize_4bit(torch.zeros(1, dtype=torch.uint8), object())
