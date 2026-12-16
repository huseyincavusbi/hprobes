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
    def test_resolve_auto_prefers_cuda(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(cli, "_uses_mps", lambda device: True)
        assert cli._resolve_4bit_device("auto") == "cuda"

    def test_resolve_auto_mps_when_no_cuda(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(cli, "_uses_mps", lambda device: True)
        assert cli._resolve_4bit_device("auto") == "mps"

    def test_resolve_auto_cpu_fallback(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(cli, "_uses_mps", lambda device: False)
        assert cli._resolve_4bit_device("auto") == "cpu"

    def test_explicit_devices(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(cli, "_uses_mps", lambda device: True)
        assert cli._resolve_4bit_device("cpu") == "cpu"
        assert cli._resolve_4bit_device("mps") == "mps"
        assert cli._resolve_4bit_device("cuda") == "cuda"
        assert cli._resolve_4bit_device("cuda:1") == "cuda:1"

    def test_explicit_cuda_unavailable_rejected(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(ValueError, match="torch.cuda.is_available"):
            cli._resolve_4bit_device("cuda")

    def test_explicit_mps_unavailable_rejected(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(cli, "_uses_mps", lambda device: False)
        with pytest.raises(ValueError, match="MPS is not available"):
            cli._resolve_4bit_device("mps")

    def test_compute_dtype_auto(self, monkeypatch):
        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        assert cli._resolve_4bit_compute_dtype("auto") == "bfloat16"
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        assert cli._resolve_4bit_compute_dtype("auto") == "float16"
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(cli, "_uses_mps", lambda device: True)
        assert cli._resolve_4bit_compute_dtype("auto") == "float16"
        monkeypatch.setattr(cli, "_uses_mps", lambda device: False)
        assert cli._resolve_4bit_compute_dtype("auto") == "bfloat16"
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


class TestQuantizationMetadata:
    META = {
        "method": "nf4",
        "quant_type": "nf4",
        "backend": "bitsandbytes",
        "compute_dtype": "bfloat16",
        "double_quant": True,
    }

    def test_probe_init_reads_model_quantization(self):
        import types

        from hprobes import HProbes

        model = types.SimpleNamespace(_hprobes_quantization=self.META)
        probe = HProbes(model, None)
        assert probe._quantization == self.META

    def test_extraction_fit_save_load_persist_quantization(self, tmp_path, monkeypatch):
        import json

        from hprobes import HProbes
        from test_probe import MODEL, SAMPLES, TOK

        monkeypatch.setattr(MODEL, "_hprobes_quantization", self.META, raising=False)
        probe = HProbes(MODEL, TOK)
        art = probe.extract_features(SAMPLES, options_key="options", answer_key="answer")
        assert art.meta["quantization"] == self.META

        fit = HProbes(None, None).fit_on_features(art, options_key="options")
        assert fit._quantization == self.META

        base = str(tmp_path / "probe")
        fit.save(base)
        doc = json.loads((tmp_path / "probe.json").read_text())
        assert doc["config"]["quantization"] == self.META
        loaded = HProbes.load(base, MODEL, TOK)
        assert loaded._quantization == self.META

    def test_response_extraction_persists_quantization(self, monkeypatch):
        from hprobes import HProbes
        from test_probe import MODEL, TOK

        samples = [
            {
                "question": f"Describe {i}.",
                "response": f"The answer is X{i}.",
                "answer_tokens": ["X"],
                "judge": i % 2 == 0,
            }
            for i in range(4)
        ]
        monkeypatch.setattr(MODEL, "_hprobes_quantization", self.META, raising=False)
        art = HProbes(MODEL, TOK).extract_features_from_responses(samples)
        assert art.meta["quantization"] == self.META

    def test_fingerprint_includes_quantization_metadata(self):
        from hprobes.rows import fingerprint_model

        model = torch.nn.Linear(4, 2)
        base = fingerprint_model(model, [0])
        model._hprobes_quantization = self.META
        assert fingerprint_model(model, [0]) != base

    def test_update_probe_causal_records_validation_quantization(self, tmp_path):
        import json

        from hprobes.cli import _update_probe_causal

        base = tmp_path / "probe"
        (tmp_path / "probe.json").write_text(json.dumps({"config": {}}))
        path = _update_probe_causal(str(base), {"h_neurons": {}}, quantization=self.META)
        doc = json.loads(path.read_text())
        assert doc["causal_validation"] == {"h_neurons": {}}
        assert doc["validation_quantization"] == self.META


class TestQuantizedLoaderSuccessPath:
    def test_build_4bit_config_metadata(self, monkeypatch):
        import types

        from hprobes import cli

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        monkeypatch.setattr(cli, "_require_bitsandbytes", lambda: object())
        args = types.SimpleNamespace(
            device="cuda", dtype="auto", load_in_4bit=True, bnb_compute_dtype="auto"
        )
        device, config, meta = cli._build_4bit_config(args)
        assert device == "cuda"
        assert meta == {
            "method": "nf4",
            "quant_type": "nf4",
            "backend": "bitsandbytes",
            "compute_dtype": "bfloat16",
            "double_quant": True,
        }
        assert getattr(config, "load_in_4bit", False) is True

    def test_load_model_4bit_passes_quantization_config(self, monkeypatch):
        import types

        import transformers

        from hprobes import cli

        captured = {}

        class FakeTok:
            @staticmethod
            def from_pretrained(name, **kwargs):
                return "tok"

        class FakeModel:
            def eval(self):
                return self

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(name, **kwargs):
                captured["kwargs"] = kwargs
                return FakeModel()

        class FakeConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        monkeypatch.setattr(transformers, "AutoTokenizer", FakeTok)
        monkeypatch.setattr(transformers, "AutoModelForCausalLM", FakeAutoModel)
        monkeypatch.setattr(transformers, "BitsAndBytesConfig", FakeConfig)
        monkeypatch.setattr(cli, "_require_bitsandbytes", lambda: object())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        args = types.SimpleNamespace(
            model="fake/model",
            device="auto",
            dtype="auto",
            trust_remote_code=False,
            load_in_4bit=True,
            bnb_compute_dtype="auto",
        )
        tokenizer, model = cli._load_model(args)
        assert tokenizer == "tok"
        assert captured["kwargs"]["device_map"] == "cuda"
        assert captured["kwargs"]["quantization_config"].kwargs == {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": torch.float16,
            "bnb_4bit_use_double_quant": True,
        }
        assert "dtype" not in captured["kwargs"]
        assert model._hprobes_quantization["compute_dtype"] == "float16"

    def test_load_keeps_target_quantization_when_saved_probe_is_unquantized(
        self, tmp_path, monkeypatch
    ):
        import json

        from hprobes import HProbes
        from test_probe import MODEL, SAMPLES, TOK

        base = str(tmp_path / "probe")
        fitted = HProbes(MODEL, TOK, l1_C=10).fit(
            SAMPLES, options_key="options", answer_key="answer"
        )
        fitted.save(base)
        doc = json.loads((tmp_path / "probe.json").read_text())
        assert doc["config"]["quantization"] is None

        meta = TestQuantizationMetadata.META
        monkeypatch.setattr(MODEL, "_hprobes_quantization", meta, raising=False)
        loaded = HProbes.load(base, MODEL, TOK)
        assert loaded._quantization == meta
