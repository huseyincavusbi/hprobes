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


class TestQuantizedCLIArgs:
    @pytest.mark.parametrize(
        ("handler", "argv"),
        [
            ("cmd_run", ["run", "--model", "m", "--data", "d.jsonl"]),
            ("cmd_extract", ["extract", "--model", "m", "--data", "d.jsonl", "--output", "o"]),
            ("cmd_validate", ["validate", "--probe", "p", "--model", "m"]),
            ("cmd_responses", ["responses", "--model", "m", "--data", "d.jsonl"]),
            ("cmd_transfer", ["transfer", "--probe", "p", "--model", "m", "--data", "d.jsonl"]),
        ],
    )
    def test_quantized_flags_parse(self, monkeypatch, handler, argv):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setattr(cli, handler, lambda args: captured.update(vars(args)))
        monkeypatch.setattr(
            sys,
            "argv",
            ["hprobes"] + argv + ["--load-in-4bit", "--bnb-compute-dtype", "float16"],
        )
        cli.main()
        assert captured["load_in_4bit"] is True
        assert captured["bnb_compute_dtype"] == "float16"

    def test_quantized_flags_default_off(self, monkeypatch):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setattr(cli, "cmd_run", lambda args: captured.update(vars(args)))
        monkeypatch.setattr(sys, "argv", ["hprobes", "run", "--model", "m", "--data", "d.jsonl"])
        cli.main()
        assert captured["load_in_4bit"] is False
        assert captured["bnb_compute_dtype"] == "auto"

    def test_invalid_bnb_dtype_rejected(self, monkeypatch):
        import sys

        from hprobes import cli

        monkeypatch.setattr(
            sys,
            "argv",
            ["hprobes", "run", "--model", "m", "--data", "d", "--bnb-compute-dtype", "int8"],
        )
        with pytest.raises(SystemExit):
            cli.main()


class TestQuantizedLoaderValidation:
    def test_rejects_cpu_and_mps_devices(self):
        from hprobes import cli

        for device in ("cpu", "mps"):
            with pytest.raises(ValueError, match="CUDA"):
                cli._resolve_4bit_device(device)

    def test_requires_cuda_available(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(ValueError, match="CUDA GPU"):
            cli._resolve_4bit_device("auto")

    def test_resolves_cuda_devices(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert cli._resolve_4bit_device("auto") == "cuda"
        assert cli._resolve_4bit_device("cuda") == "cuda"
        assert cli._resolve_4bit_device("cuda:1") == "cuda:1"

    def test_compute_dtype_auto(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        assert cli._resolve_4bit_compute_dtype("auto") == "bfloat16"
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        assert cli._resolve_4bit_compute_dtype("auto") == "float16"
        assert cli._resolve_4bit_compute_dtype("bfloat16") == "bfloat16"

    def test_dtype_conflict_rejected_before_loading(self, monkeypatch):
        import types

        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        args = types.SimpleNamespace(
            model="nonexistent/model",
            device="cuda",
            dtype="float16",
            trust_remote_code=False,
            load_in_4bit=True,
            bnb_compute_dtype="auto",
        )
        with pytest.raises(ValueError, match="--bnb-compute-dtype"):
            cli._load_model(args)

    def test_missing_bitsandbytes_raises_hint(self, monkeypatch):
        import types

        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        def _missing_bnb():
            raise ImportError("install hprobes[quant]")

        monkeypatch.setattr(cli, "_require_bitsandbytes", _missing_bnb)
        args = types.SimpleNamespace(
            model="nonexistent/model",
            device="cuda",
            dtype="auto",
            trust_remote_code=False,
            load_in_4bit=True,
            bnb_compute_dtype="auto",
        )
        with pytest.raises(ImportError, match=r"hprobes\[quant\]"):
            cli._load_model(args)
