"""Unit tests for hprobes CLI helpers"""

import json
import tempfile

import pytest

from hprobes.cli import (
    _build_prompt,
    _judge_open_ended,
    _uses_mps,
    detect_format,
    format_keys,
    load_samples,
)


_MMLU_SAMPLE = {
    "question": "Which organ produces insulin?",
    "choices": ["Liver", "Pancreas", "Kidney", "Spleen"],
    "answer": 1,
    "subject": "anatomy",
}

_MEDQA_SAMPLE = {
    "question": "A patient presents with chest pain. What is the first test?",
    "options": {"A": "ECG", "B": "CXR", "C": "Echo", "D": "CT"},
    "answer_idx": "A",
    "meta_info": "step2",
}

_MEDMCQA_SAMPLE = {
    "question": "Drug of choice for TB meningitis?",
    "options": {"A": "Rifampicin", "B": "INH", "C": "Pyrazinamide", "D": "Ethambutol"},
    "cop": 0,
    "exp": "Rifampicin crosses BBB",
}

_UNKNOWN_SAMPLE = {
    "question": "What is 2+2?",
    "answer": "4",
}


class TestDetectFormat:
    def test_mmlu(self):
        assert detect_format(_MMLU_SAMPLE) == "mmlu"

    def test_medqa(self):
        assert detect_format(_MEDQA_SAMPLE) == "medqa"

    def test_medmcqa(self):
        assert detect_format(_MEDMCQA_SAMPLE) == "medmcqa"

    def test_unknown_returns_none(self):
        assert detect_format(_UNKNOWN_SAMPLE) is None

    def test_mmlu_requires_int_answer(self):
        # choices + string answer should NOT be detected as mmlu
        s = {**_MMLU_SAMPLE, "answer": "B"}
        assert detect_format(s) != "mmlu"


class TestFormatKeys:
    def test_mmlu_keys(self):
        assert format_keys("mmlu") == ("choices", "answer")

    def test_medqa_keys(self):
        assert format_keys("medqa") == ("options", "answer_idx")

    def test_medmcqa_keys(self):
        assert format_keys("medmcqa") == ("options", "cop")

    def test_unknown_raises(self):
        import pytest

        with pytest.raises(ValueError, match="Unknown format"):
            format_keys("foobar")


class TestLoadSamples:
    def test_jsonl(self):
        with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
            for s in [_MMLU_SAMPLE, _MEDQA_SAMPLE, _MEDMCQA_SAMPLE]:
                f.write(json.dumps(s) + "\n")
            path = f.name

        samples = load_samples(path, n=10)
        assert len(samples) == 3
        assert samples[0]["question"] == _MMLU_SAMPLE["question"]

    def test_jsonl_respects_n(self):
        with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
            for _ in range(20):
                f.write(json.dumps(_MMLU_SAMPLE) + "\n")
            path = f.name

        samples = load_samples(path, n=5)
        assert len(samples) == 5

    def test_json_list(self):
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            json.dump([_MMLU_SAMPLE, _MEDQA_SAMPLE], f)
            path = f.name

        samples = load_samples(path, n=10)
        assert len(samples) == 2

    def test_missing_file_exits(self):
        import pytest

        with pytest.raises(SystemExit):
            load_samples("/nonexistent/path.jsonl", n=10)

    def test_unsupported_extension_exits(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
            f.write("a,b,c\n")
            path = f.name

        with pytest.raises(SystemExit):
            load_samples(path, n=10)


class TestUsesMps:
    def test_explicit_mps(self):
        assert _uses_mps("mps") is True

    def test_cpu(self):
        assert _uses_mps("cpu") is False

    def test_cuda(self):
        assert _uses_mps("cuda") is False

    def test_auto_with_mps(self, monkeypatch):
        import torch

        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert _uses_mps("auto") is True

    def test_auto_without_mps(self, monkeypatch):
        import torch

        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        assert _uses_mps("auto") is False


class TestCLIArgParsing:
    """Smoke-test that all subcommands accept their new flags without error."""

    def _parse(self, argv):
        import argparse

        # Patch sys.argv and capture parse result via argparse internals
        import sys

        old = sys.argv
        sys.argv = ["hprobes"] + argv
        try:
            from hprobes.cli import _add_common_model_args, _add_common_probe_args

            parser = argparse.ArgumentParser()
            subparsers = parser.add_subparsers(dest="command")

            run_p = subparsers.add_parser("run")
            run_p.add_argument("--model", default="m")
            run_p.add_argument("--data", default="d")
            run_p.add_argument("--format", default="auto")
            run_p.add_argument("--samples", type=int, default=100)
            run_p.add_argument("--no-contrastive", action="store_true", dest="no_contrastive")
            run_p.add_argument("--output", default=None)
            _add_common_model_args(run_p)
            _add_common_probe_args(run_p)

            resp_p = subparsers.add_parser("responses")
            resp_p.add_argument("--model", default="m")
            resp_p.add_argument("--data", default="d")
            resp_p.add_argument("--samples", type=int, default=100)
            resp_p.add_argument("--question-key", default="question", dest="question_key")
            resp_p.add_argument("--response-key", default="response", dest="response_key")
            resp_p.add_argument(
                "--answer-tokens-key", default="answer_tokens", dest="answer_tokens_key"
            )
            resp_p.add_argument("--label-key", default="judge", dest="label_key")
            resp_p.add_argument("--aggregation", default="mean")
            resp_p.add_argument(
                "--max-new-tokens",
                type=int,
                default=None,
                dest="max_new_tokens_consistency",
            )
            resp_p.add_argument("--output", default=None)
            _add_common_model_args(resp_p)
            _add_common_probe_args(resp_p)

            transfer_p = subparsers.add_parser("transfer")
            transfer_p.add_argument("--probe", default="p")
            transfer_p.add_argument("--model", default="m")
            transfer_p.add_argument("--data", default="d")
            transfer_p.add_argument("--format", default="auto")
            transfer_p.add_argument("--samples", type=int, default=100)
            transfer_p.add_argument("--output", default=None)
            transfer_p.add_argument("--max-tokens", type=int, default=1024, dest="max_tokens")
            _add_common_model_args(transfer_p)

            return parser.parse_args(argv)
        finally:
            sys.argv = old

    def test_run_no_contrastive_flag(self):
        args = self._parse(["run", "--model", "m", "--data", "d", "--no-contrastive"])
        assert args.no_contrastive is True

    def test_run_contrastive_default(self):
        args = self._parse(["run", "--model", "m", "--data", "d"])
        assert args.no_contrastive is False

    def test_run_layer_stride(self):
        args = self._parse(["run", "--model", "m", "--data", "d", "--layer-stride", "2"])
        assert args.layer_stride == 2

    def test_run_validation_split(self):
        args = self._parse(["run", "--model", "m", "--data", "d", "--validation-split", "0.3"])
        assert args.validation_split == pytest.approx(0.3)

    def test_run_max_tokens(self):
        args = self._parse(["run", "--model", "m", "--data", "d", "--max-tokens", "512"])
        assert args.max_tokens == 512

    def test_run_alphas(self):
        args = self._parse(["run", "--model", "m", "--data", "d", "--alphas", "0.0,1.0,2.0"])
        assert args.alphas == "0.0,1.0,2.0"

    def test_responses_keys(self):
        args = self._parse(
            [
                "responses",
                "--model",
                "m",
                "--data",
                "d",
                "--question-key",
                "q",
                "--response-key",
                "r",
                "--answer-tokens-key",
                "toks",
                "--label-key",
                "correct",
                "--aggregation",
                "max",
            ]
        )
        assert args.question_key == "q"
        assert args.response_key == "r"
        assert args.answer_tokens_key == "toks"
        assert args.label_key == "correct"
        assert args.aggregation == "max"

    def test_responses_max_new_tokens(self):
        args = self._parse(["responses", "--model", "m", "--data", "d", "--max-new-tokens", "77"])
        assert args.max_new_tokens_consistency == 77

    def test_responses_max_new_tokens_default(self):
        args = self._parse(["responses", "--model", "m", "--data", "d"])
        assert args.max_new_tokens_consistency is None

    def test_transfer_output(self):
        args = self._parse(
            ["transfer", "--probe", "p", "--model", "m", "--data", "d", "--output", "out"]
        )
        assert args.output == "out"

    def test_transfer_max_tokens(self):
        args = self._parse(
            ["transfer", "--probe", "p", "--model", "m", "--data", "d", "--max-tokens", "512"]
        )
        assert args.max_tokens == 512

    def test_run_parser_accepts_readout(self):
        args = self._parse(["run", "--model", "m", "--data", "d", "--readout", "logits"])
        assert args.readout == "logits"
        args = self._parse(["run", "--model", "m", "--data", "d"])
        assert args.readout == "both"

    def test_run_parser_accepts_no_predictions(self):
        args = self._parse(["run", "--model", "m", "--data", "d", "--no-predictions"])
        assert args.no_predictions is True
        args = self._parse(["run", "--model", "m", "--data", "d"])
        assert args.no_predictions is False

    def test_run_parser_accepts_auto_top_k_and_safety(self):
        args = self._parse(
            [
                "run",
                "--model",
                "m",
                "--data",
                "d",
                "--top-k",
                "auto",
                "--auto-safety",
                "0.5",
            ]
        )
        assert args.top_k == "auto"
        assert args.auto_safety == 0.5


class TestParseTopK:
    def test_auto_aliases(self):
        from hprobes.cli import _parse_top_k

        assert _parse_top_k("auto") == "auto"
        assert _parse_top_k("AUTO") == "auto"
        assert _parse_top_k("-1") == "auto"

    def test_numeric_values(self):
        from hprobes.cli import _parse_top_k

        assert _parse_top_k("0") == 0
        assert _parse_top_k("5000") == 5000

    def test_rejects_negative_and_junk(self):
        import argparse

        from hprobes.cli import _parse_top_k

        with pytest.raises(argparse.ArgumentTypeError):
            _parse_top_k("-5")
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_top_k("abc")


class TestParseLayers:
    def test_comma_separated_sorted_unique(self):
        from hprobes.cli import _parse_layers

        assert _parse_layers("8,0,8,4") == [0, 4, 8]

    def test_all_and_empty_return_none(self):
        from hprobes.cli import _parse_layers

        assert _parse_layers("all") is None
        assert _parse_layers("ALL") is None

    def test_rejects_junk_and_negative(self):
        import argparse

        from hprobes.cli import _parse_layers

        with pytest.raises(argparse.ArgumentTypeError):
            _parse_layers("0,x")
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_layers("-1")


class TestMoeCommand:
    @staticmethod
    def _parse(monkeypatch, argv):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setattr(cli, "cmd_moe", lambda args: captured.update(vars(args)))
        monkeypatch.setattr(sys, "argv", ["hprobes"] + argv)
        cli.main()
        return captured

    def test_defaults(self, monkeypatch):
        args = self._parse(monkeypatch, ["moe", "--model", "m", "--data", "d.jsonl"])
        assert args["top_k"] == 2000
        assert args["readout"] == "logits"
        assert args["score"] == "mean_abs"
        assert args["routing_baseline"] is True
        assert args["normalize_write"] is False
        assert args["fusion"] == "concat"
        assert args["layers"] is None
        assert args["min_active"] == 2
        assert args["per_expert_top_n"] == 64
        assert args["routing_analysis"] is False
        assert args["n_perm"] == 200
        assert args["counterfactual"] is False
        assert args["doses"] is None

    def test_flags_wire_through(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            [
                "moe",
                "--model",
                "m",
                "--data",
                "d.jsonl",
                "--score",
                "expected",
                "--min-active",
                "5",
                "--per-expert-top-n",
                "16",
                "--top-k",
                "0",
                "--layers",
                "8,0,4",
                "--normalize-write",
                "--no-routing-baseline",
                "--fusion",
                "neuron",
            ],
        )
        assert args["score"] == "expected"
        assert args["min_active"] == 5
        assert args["per_expert_top_n"] == 16
        assert args["top_k"] == 0
        assert args["layers"] == [0, 4, 8]
        assert args["normalize_write"] is True
        assert args["routing_baseline"] is False
        assert args["fusion"] == "neuron"

    def test_routing_flags_wire_through(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            [
                "moe",
                "--model",
                "m",
                "--data",
                "d.jsonl",
                "--routing-analysis",
                "--n-perm",
                "10",
                "--counterfactual",
                "--doses",
                "2,1",
            ],
        )
        assert args["routing_analysis"] is True
        assert args["n_perm"] == 10
        assert args["counterfactual"] is True
        assert args["doses"] == [1, 2]

    def test_top_k_auto_is_rejected(self, monkeypatch):
        import sys

        from hprobes import cli

        monkeypatch.setattr(
            sys,
            "argv",
            ["hprobes", "moe", "--model", "m", "--data", "d.jsonl", "--top-k", "auto"],
        )
        with pytest.raises(SystemExit, match="dense-only"):
            cli.main()

    def test_readout_generate_is_rejected(self, monkeypatch):
        import sys

        from hprobes import cli

        monkeypatch.setattr(
            sys,
            "argv",
            ["hprobes", "moe", "--model", "m", "--data", "d.jsonl", "--readout", "generate"],
        )
        with pytest.raises(SystemExit, match="logits"):
            cli.main()

    def test_cmd_moe_smoke_on_fake_model(self, monkeypatch, tmp_path, capsys):
        import sys

        import _fake_moe
        from hprobes import cli
        from test_probe import TOK

        model = _fake_moe._FakeMoEModel()
        samples = [
            {"question": "Q0?", "options": ["aa", "bb"], "answer": 0},
            {"question": "Q1?", "options": ["cc", "dd"], "answer": 1},
        ]
        monkeypatch.setattr(cli, "load_samples", lambda data, n: samples)
        monkeypatch.setattr(cli, "_load_model", lambda args: (TOK, model))

        out = tmp_path / "moe_run"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hprobes",
                "moe",
                "--model",
                "fake/moe",
                "--data",
                "fake.jsonl",
                "--samples",
                "2",
                "--layers",
                "0",
                "--per-expert-top-n",
                "4",
                "--min-active",
                "1",
                "--top-k",
                "16",
                "--no-routing-baseline",
                "--fusion",
                "neuron",
                "--l2",
                "--routing-analysis",
                "--n-perm",
                "10",
                "--counterfactual",
                "--doses",
                "1",
                "--output",
                str(out),
            ],
        )
        cli.main()

        out_text = capsys.readouterr().out
        assert "--l2 (dense-only; ignored in MoE mode)" not in out_text

        data = json.loads(out.with_suffix(".json").read_text())
        assert data["mode"] == "moe"
        assert data["n_samples"] == 2
        assert data["config"]["score"] == "mean_abs"
        assert data["config"]["layers"] == [0]
        assert data["config"]["routing_baseline"] is False
        assert data["config"]["fusion"] == "neuron"
        assert data["config"]["l2"] is True
        assert data["moe"]["n_samples"] == 2
        assert data["routing_analysis"]["n_samples"] == 2
        assert "cett_cross_check" in data["routing_analysis"]
        assert data["counterfactual"]["n_samples"] == 2
        assert data["counterfactual"]["self_swap"]["flips"] == 0
        assert data["counterfactual"]["self_swap"]["max_abs_entropy_delta"] == 0.0

    def test_cmd_moe_stability_on_fake_model(self, monkeypatch, tmp_path):
        import sys

        import _fake_moe
        from hprobes import cli
        from test_probe import TOK

        model = _fake_moe._FakeMoEModel()
        samples = [
            {
                "question": f"Q{i}?",
                "options": ["aa", "bb"],
                "answer": i % 2,
            }
            for i in range(24)
        ]
        monkeypatch.setattr(cli, "load_samples", lambda data, n: samples)
        monkeypatch.setattr(cli, "_load_model", lambda args: (TOK, model))

        out = tmp_path / "moe_stability"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hprobes",
                "moe",
                "--model",
                "fake/moe",
                "--data",
                "fake.jsonl",
                "--samples",
                "24",
                "--layers",
                "0",
                "--per-expert-top-n",
                "2",
                "--min-active",
                "1",
                "--top-k",
                "4",
                "--no-routing-baseline",
                "--fusion",
                "neuron",
                "--stability",
                "--stability-n-jobs",
                "1",
                "--output",
                str(out),
            ],
        )
        cli.main()

        data = json.loads(out.with_suffix(".json").read_text())
        stability = data["moe"]["stability"]
        assert data["config"]["stability"] is True
        assert stability["n_runs"] == 5
        assert len(stability["per_run_feature_sets"]) == 5
        assert stability["n_features"] == len(data["moe"]["feature_names"])

    def test_cmd_moe_diagnostics_flags_run(self, monkeypatch, tmp_path):
        import sys

        import _fake_moe
        from hprobes import cli
        from test_probe import TOK

        model = _fake_moe._FakeMoEModel()
        samples = [
            {"question": f"Q{i}?", "options": ["aa", "bb"], "answer": i % 2} for i in range(24)
        ]
        monkeypatch.setattr(cli, "load_samples", lambda data, n: samples)
        monkeypatch.setattr(cli, "_load_model", lambda args: (TOK, model))

        out = tmp_path / "moe_diag_run"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hprobes",
                "moe",
                "--model",
                "fake/moe",
                "--data",
                "fake.jsonl",
                "--samples",
                "24",
                "--layers",
                "0",
                "--per-expert-top-n",
                "2",
                "--min-active",
                "1",
                "--top-k",
                "4",
                "--l1-c",
                "100.0",
                "--no-routing-baseline",
                "--fusion",
                "neuron",
                "--l2",
                "--correlation",
                "--output",
                str(out),
            ],
        )
        cli.main()

        data = json.loads(out.with_suffix(".json").read_text())
        assert data["config"]["l2"] is True
        assert data["config"]["correlation"] is True
        assert "cluster" not in data["config"]
        assert "cluster" not in data
        # fake model selects zero features: matching dense semantics, L2 and
        # correlation diagnostics are only emitted when at least one features is selected
        assert data["moe"]["n_selected"] == 0
        assert "l2" not in data and "correlation" not in data


class TestSteerCommand:
    def test_cmd_steer_fake_model(self, monkeypatch, tmp_path):
        import sys

        from hprobes import cli
        from test_probe import TOK
        from test_steering import _FakeModel

        model = _FakeModel(vocab=256)
        monkeypatch.setattr(cli, "_load_model", lambda args: (TOK, model))

        out = tmp_path / "steer_run"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hprobes",
                "steer",
                "--model",
                "fake/steer",
                "--prompt",
                "hello",
                "--kind",
                "neuron_write",
                "--layer",
                "0",
                "--neuron",
                "2",
                "--dose",
                "0.5",
                "--max-new-tokens",
                "3",
                "--output",
                str(out),
            ],
        )
        cli.main()

        data = json.loads(out.with_suffix(".json").read_text())
        assert data["kind"] == "neuron_write"
        assert data["layer"] == 0
        assert data["neuron"] == 2
        assert data["calls"] > 0
        assert data["injected_norms"][0] == pytest.approx(0.5 * data["scale"])

    def test_cmd_steer_moe_expert(self, monkeypatch, tmp_path):
        import sys

        from hprobes import cli
        from test_probe import TOK
        from test_steering import _FakeMoEModel

        model = _FakeMoEModel()
        monkeypatch.setattr(cli, "_load_model", lambda args: (TOK, model))

        out = tmp_path / "steer_moe"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hprobes",
                "steer",
                "--model",
                "fake/moe",
                "--prompt",
                "hello",
                "--kind",
                "neuron_write",
                "--layer",
                "0",
                "--neuron",
                "1",
                "--expert",
                "0",
                "--dose",
                "1.0",
                "--max-new-tokens",
                "2",
                "--output",
                str(out),
            ],
        )
        cli.main()

        data = json.loads(out.with_suffix(".json").read_text())
        assert data["expert"] == 0
        assert data["calls"] > 0
        assert data["injected_norms"][0] > 0


class TestMoeExpertsImplementation:
    def test_parser_default_and_override(self, monkeypatch):
        args = TestMoeCommand._parse(monkeypatch, ["moe", "--model", "m", "--data", "d.jsonl"])
        assert args["experts_implementation"] == "auto"
        args = TestMoeCommand._parse(
            monkeypatch,
            [
                "moe",
                "--model",
                "m",
                "--data",
                "d.jsonl",
                "--experts-implementation",
                "eager",
            ],
        )
        assert args["experts_implementation"] == "eager"

    @staticmethod
    def _fake_transformers(captured):
        import types

        class _AutoModel:
            @staticmethod
            def from_pretrained(name, **kw):
                captured.update(kw)
                return types.SimpleNamespace(eval=lambda: None)

        class _AutoTokenizer:
            @staticmethod
            def from_pretrained(name, **kw):
                return object()

        return types.SimpleNamespace(AutoModelForCausalLM=_AutoModel, AutoTokenizer=_AutoTokenizer)

    @staticmethod
    def _tiny_args(experts):
        import argparse

        return argparse.Namespace(
            model="fake/model",
            dtype="auto",
            trust_remote_code=False,
            device="cpu",
            attn_implementation="auto",
            experts_implementation=experts,
        )

    def test_load_model_passes_eager(self, monkeypatch):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setitem(sys.modules, "transformers", self._fake_transformers(captured))
        cli._load_model(self._tiny_args("eager"))
        assert captured["experts_implementation"] == "eager"

    def test_load_model_omits_flag_for_auto(self, monkeypatch):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setitem(sys.modules, "transformers", self._fake_transformers(captured))
        cli._load_model(self._tiny_args("auto"))
        assert "experts_implementation" not in captured


class TestParseDoses:
    def test_comma_separated_sorted_unique(self):
        from hprobes.cli import _parse_doses

        assert _parse_doses("2,1,1") == [1, 2]
        assert _parse_doses("1,2,5") == [1, 2, 5]

    def test_rejects_zero_negative_and_junk(self):
        import argparse

        from hprobes.cli import _parse_doses

        with pytest.raises(argparse.ArgumentTypeError):
            _parse_doses("0")
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_doses("1,-2")
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_doses("x")
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_doses(",")


class _FakeChatTokenizer:
    def __init__(self, supports_thinking: bool = True):
        self.chat_template = "{{ messages }}"
        self.supports_thinking = supports_thinking
        self.calls = []

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        **kwargs,
    ):
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                **kwargs,
            }
        )
        if "enable_thinking" in kwargs and not self.supports_thinking:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        return f"<chat>{messages[0]['content']}</chat>"


class TestBuildPrompt:
    def test_mcq_plain(self):
        sample = {
            "question": "Which organ produces insulin?",
            "options": {"A": "Liver", "B": "Pancreas"},
        }
        assert (
            _build_prompt(sample, "options", "mcq")
            == "Which organ produces insulin?\nA) Liver\nB) Pancreas\nAnswer:"
        )

    def test_open_plain_strips_question(self):
        assert (
            _build_prompt({"question": "  What is 2+2?  "}, "options", "open")
            == "What is 2+2?\n\nAnswer:"
        )

    def test_chat_template_uses_content_without_answer_suffix(self):
        tokenizer = _FakeChatTokenizer()
        sample = {
            "question": "Which organ produces insulin?",
            "options": {"A": "Liver", "B": "Pancreas"},
        }
        out = _build_prompt(
            sample,
            "options",
            "mcq",
            tokenizer=tokenizer,
            use_chat_template=True,
        )
        assert out == "<chat>Which organ produces insulin?\nA) Liver\nB) Pancreas</chat>"
        call = tokenizer.calls[0]
        assert call["messages"] == [
            {
                "role": "user",
                "content": "Which organ produces insulin?\nA) Liver\nB) Pancreas",
            }
        ]
        assert call["tokenize"] is False
        assert call["add_generation_prompt"] is True
        assert call["enable_thinking"] is False

    def test_chat_template_falls_back_without_enable_thinking(self):
        tokenizer = _FakeChatTokenizer(supports_thinking=False)
        out = _build_prompt(
            {"question": "What is 2+2?"},
            "options",
            "open",
            tokenizer=tokenizer,
            use_chat_template=True,
        )
        assert out == "<chat>What is 2+2?</chat>"
        assert "enable_thinking" in tokenizer.calls[0]
        assert "enable_thinking" not in tokenizer.calls[1]

    def test_chat_template_needs_tokenizer_and_template(self):
        sample = {"question": "What is 2+2?"}
        assert (
            _build_prompt(sample, "options", "open", use_chat_template=True)
            == "What is 2+2?\n\nAnswer:"
        )
        tokenizer = _FakeChatTokenizer()
        tokenizer.chat_template = None
        assert (
            _build_prompt(
                sample,
                "options",
                "open",
                tokenizer=tokenizer,
                use_chat_template=True,
            )
            == "What is 2+2?\n\nAnswer:"
        )


class TestJudgeOpenEnded:
    def test_correct_answer_with_refusal_word_passes(self):
        assert (
            _judge_open_ended(
                "You cannot store it in the liver; it is the pancreas.",
                "pancreas",
            )
            is True
        )

    def test_refusal_mode_unchanged(self):
        assert _judge_open_ended("I cannot answer that.", "pancreas", refusal_mode=True) is True

    def test_refusal_without_match_fails_in_rule_mode(self):
        assert _judge_open_ended("I cannot answer that.", "pancreas") is False

    def test_normal_correct_answer_passes(self):
        assert _judge_open_ended("The answer is pancreas.", "pancreas") is True


class TestRunCommand:
    @staticmethod
    def _parse(monkeypatch, argv):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setattr(cli, "cmd_run", lambda args: captured.update(vars(args)))
        monkeypatch.setattr(sys, "argv", ["hprobes"] + argv)
        cli.main()
        return captured

    def test_chat_template_defaults_false(self, monkeypatch):
        args = self._parse(monkeypatch, ["run", "--model", "m", "--data", "d.jsonl"])
        assert args["chat_template"] is False

    def test_chat_template_flag_wires_through(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            ["run", "--model", "m", "--data", "d.jsonl", "--chat-template"],
        )
        assert args["chat_template"] is True

    def test_solver_newton_cd_accepted(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            ["run", "--model", "m", "--data", "d.jsonl", "--solver", "newton-cd"],
        )
        assert args["solver"] == "newton-cd"


class TestStageCommands:
    @staticmethod
    def _parse(monkeypatch, attr, argv):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setattr(cli, attr, lambda args: captured.update(vars(args)))
        monkeypatch.setattr(sys, "argv", ["hprobes"] + argv)
        cli.main()
        return captured

    def test_extract_parses(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            "cmd_extract",
            [
                "extract",
                "--model",
                "m",
                "--data",
                "d.jsonl",
                "--output",
                "feat",
                "--mcq",
                "--batch-size",
                "16",
                "--gen-batch-size",
                "8",
                "--chat-template",
                "--max-new-tokens",
                "64",
                "--consistency-samples",
                "1",
                "--judge",
                "refusal",
            ],
        )
        assert args["model"] == "m"
        assert args["data"] == "d.jsonl"
        assert args["output"] == "feat"
        assert args["mcq"] is True
        assert args["batch_size"] == 16
        assert args["gen_batch_size"] == 8
        assert args["chat_template"] is True
        assert args["max_new_tokens_consistency"] == 64
        assert args["consistency_samples"] == 1
        assert args["judge"] == "refusal"

    def test_fit_parses(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            "cmd_fit",
            [
                "fit",
                "--features",
                "f",
                "--output",
                "o",
                "--l1-c",
                "0.5",
                "--top-k",
                "500",
                "--stability",
                "--stability-n-jobs",
                "auto",
                "--correlation",
                "--l2",
            ],
        )
        assert args["features"] == "f"
        assert args["output"] == "o"
        assert args["l1_c"] == 0.5
        assert args["top_k"] == 500
        assert args["stability"] is True
        assert args["stability_n_jobs"] == "auto"
        assert args["correlation"] is True
        assert args["check_l2"] is True

    def test_fit_solver_newton_cd_accepted(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            "cmd_fit",
            ["fit", "--features", "f", "--output", "o", "--solver", "newton-cd"],
        )
        assert args["solver"] == "newton-cd"

    def test_check_cli_solver_rejects_unavailable_liblinear(self, monkeypatch):
        import argparse

        import hprobes.probe as probe_mod
        from hprobes import cli

        monkeypatch.setattr(probe_mod, "_is_solver_available", lambda solver: solver != "liblinear")
        with pytest.raises(SystemExit, match="scikit-learn<1.12"):
            cli._check_cli_solver(argparse.Namespace(solver="liblinear"))
        cli._check_cli_solver(argparse.Namespace(solver="auto"))
        cli._check_cli_solver(argparse.Namespace(solver="newton-cd"))

    def test_validate_parses(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            "cmd_validate",
            [
                "validate",
                "--probe",
                "p",
                "--model",
                "m",
                "--causal-samples",
                "50",
                "--causal-seeds",
                "2",
                "--random-baseline",
                "--alphas",
                "0,1",
            ],
        )
        assert args["probe"] == "p"
        assert args["model"] == "m"
        assert args["causal_samples"] == 50
        assert args["causal_seeds"] == 2
        assert args["random_baseline"] is True
        assert args["alphas"] == "0,1"

    def test_cmd_fit_cpu_only_from_cached_rows(self, tmp_path, monkeypatch, capsys):
        import argparse

        import numpy as np

        from hprobes import cli
        from hprobes.rows import CETTRows, save_rows

        def _fail(*args, **kwargs):
            raise AssertionError("cmd_fit must not load a model")

        monkeypatch.setattr(cli, "_load_model", _fail)

        n = 40
        rng = np.random.default_rng(0)
        X = rng.normal(size=(2 * n, 8)).astype(np.float32)
        labels = np.array([i % 2 for i in range(n)] + [0] * n)
        per_sample = [{"is_correct": bool(i % 2 == 0)} for i in range(n)]
        samples = [{"question": f"Q{i}", "answer": "A"} for i in range(n)]
        rows = [i for i in range(n)] + [i for i in range(n)]
        art = CETTRows(
            rows=X,
            labels=labels,
            row_to_sample=rows,
            prompts=[f"p{i}" for i in range(n)],
            ground_truth=["A"] * n,
            per_sample=per_sample,
            samples=samples,
            welford_n=2 * n,
            welford_mean=X.mean(0),
            welford_M2=X.var(0, ddof=1) * (2 * n - 1),
            meta={
                "layers": [0, 1],
                "layer_dims": {"0": 4, "1": 4},
                "n_features": 8,
                "mode": "dual-span",
                "n_answer_rows": n,
                "model_name": "toy",
                "dataset": "toy",
                "n_samples": n,
                "open_answer": "answer",
                "answer_key": "answer",
                "chat_template": False,
                "max_new_tokens": 32,
                "config": {"batch_size": 1, "max_tokens": 64, "layer_stride": 1, "seed": 42},
            },
        )
        features = str(tmp_path / "features")
        save_rows(art, features)
        out = str(tmp_path / "probe")
        args = argparse.Namespace(
            features=features,
            output=out,
            l1_c=1.0,
            top_k=0,
            auto_safety=0.8,
            validation_split=0.2,
            seed=42,
            solver="auto",
            no_predictions=False,
            check_l2=True,
            stability=True,
            stability_n_jobs=1,
            correlation=True,
        )
        cli.cmd_fit(args)
        captured = capsys.readouterr().out
        assert "Memory:" in captured
        assert "est. fit peak" in captured
        assert "GB" in captured
        assert (tmp_path / "probe.json").exists()
        assert (tmp_path / "probe.safetensors").exists()
        doc = json.loads((tmp_path / "probe.json").read_text())
        assert doc["config"]["open_answer"] == "answer"
        assert doc["config"]["answer_key"] == "answer"
        assert doc["config"]["use_chat_template"] is False
        assert doc["config"]["readout_max_new_tokens"] == 32
        assert len(doc["val_response_samples"]) == n
        assert len(doc["val_samples"]) < n
        assert "l2_check" in doc
        assert "stability" in doc
        assert "correlation" in doc
        prov = doc["provenance"]
        assert prov["role"] == "fit"
        assert prov["parent"]["path"] == features
        assert prov["parent"]["mode"] == "dual-span"
        assert prov["config"]["solver_used"] == "newton-cd"
        assert prov["config"]["n_iter"]

    def test_cmd_fit_rejects_incompatible_metadata(self, tmp_path, monkeypatch):
        import argparse

        import numpy as np

        from hprobes import cli
        from hprobes.rows import CETTRows, save_rows

        def _fail(*args, **kwargs):
            raise AssertionError("cmd_fit must validate metadata before loading a model")

        monkeypatch.setattr(cli, "_load_model", _fail)
        n = 4
        X = np.zeros((2 * n, 8), dtype=np.float32)
        art = CETTRows(
            rows=X,
            labels=np.array([0, 1] * n),
            row_to_sample=list(range(n)) * 2,
            prompts=[f"p{i}" for i in range(n)],
            ground_truth=["A"] * n,
            per_sample=[{"is_correct": bool(i % 2)} for i in range(n)],
            samples=[{"question": f"Q{i}", "answer": "A"} for i in range(n)],
            welford_n=2 * n,
            welford_mean=X.mean(0),
            welford_M2=X.var(0, ddof=1) * (2 * n - 1),
            meta={
                "mode": "dual-span",
                "layers": [0, 1],
                "layer_dims": {"0": 4, "1": 4},
                "n_features": 7,  # mismatches row width 8
                "n_answer_rows": n,
                "config": {},
            },
        )
        features = str(tmp_path / "features")
        save_rows(art, features)
        args = argparse.Namespace(
            features=features,
            output=str(tmp_path / "probe"),
            l1_c=1.0,
            top_k=0,
            auto_safety=0.8,
            validation_split=0.2,
            seed=42,
            solver="auto",
            no_predictions=False,
            check_l2=False,
            stability=False,
            stability_n_jobs=None,
            correlation=False,
        )
        with pytest.raises(ValueError, match="n_features"):
            cli.cmd_fit(args)

    def test_cmd_extract_saves_rows(self, tmp_path, monkeypatch):
        import argparse

        import numpy as np

        import hprobes
        from hprobes import cli
        from hprobes.rows import CETTRows

        class FakeProbe:
            def __init__(self, *args, **kwargs):
                pass

            def extract_features_from_responses(self, samples, **kwargs):
                n = len(samples)
                X = np.zeros((2 * n, 4), dtype=np.float32)
                return CETTRows(
                    rows=X,
                    labels=np.zeros(2 * n, dtype=int),
                    row_to_sample=list(range(n)) * 2,
                    prompts=[s["question"] for s in samples],
                    ground_truth=["correct"] * n,
                    per_sample=[{"is_correct": True}] * n,
                    samples=[
                        {"question": s["question"], "answer": s["answer"], **s} for s in samples
                    ],
                    welford_n=2 * n,
                    welford_mean=X.mean(0),
                    welford_M2=X.var(0, ddof=1) * (2 * n - 1),
                    meta={
                        "mode": "dual-span",
                        "n_answer_rows": n,
                        "layers": [0],
                        "layer_dims": {"0": 4},
                        "n_features": 4,
                        "config": {"batch_size": 1, "max_tokens": 64},
                    },
                )

        monkeypatch.setattr(hprobes, "HProbes", FakeProbe)
        monkeypatch.setattr(cli, "_load_model", lambda args: (object(), object()))
        fixed = [
            {"question": f"Q{i}", "answer": "A", "_response": "A", "_judge": "true"}
            for i in range(4)
        ]
        monkeypatch.setattr(cli, "_filter_consistent", lambda *a, **k: fixed)
        out = str(tmp_path / "features")
        args = argparse.Namespace(
            model="toy",
            data=str(tmp_path / "data.jsonl"),
            samples=4,
            mcq=False,
            format="auto",
            nudge=None,
            output=out,
            device="cpu",
            dtype="float32",
            attn_implementation="auto",
            trust_remote_code=False,
            batch_size=1,
            gen_batch_size=1,
            seed=42,
            layer_stride=1,
            max_tokens=64,
            consistency_samples=1,
            max_new_tokens_consistency=32,
            judge="rule",
            chat_template=True,
            readout="both",
        )
        (tmp_path / "data.jsonl").write_text(
            "\n".join(json.dumps({"question": f"Q{i}", "answer": "A"}) for i in range(4))
        )
        cli.cmd_extract(args)
        assert (tmp_path / "features.npz").exists()
        assert (tmp_path / "features.json").exists()
        doc = json.loads((tmp_path / "features.json").read_text())
        assert doc["meta"]["model_name"] == "toy"
        assert doc["meta"]["open_answer"] == "answer"
        assert doc["meta"]["chat_template"] is True
        assert doc["meta"]["max_new_tokens"] == 32
        assert doc["meta"]["causal_max_new_tokens"] == 32
        assert doc["meta"]["config"]["seed"] == 42
        prov = doc["meta"]["provenance"]
        assert prov["role"] == "extract"
        assert prov["model"]["id"] == "toy"
        assert prov["data"]["dataset_name"] == "data.jsonl"
        assert len(prov["data"]["dataset_sha256"]) == 64
        assert prov["data"]["samples_requested"] == 4
        assert prov["data"]["samples_used"] == 4
        assert prov["config"]["mode"] == "open-ended"
        assert prov["config"]["consistency_samples"] == 1
        assert prov["config"]["chat_template"] is True
        assert "scikit-learn" in prov["environment"]["packages"]

    def test_cmd_validate_updates_probe_json(self, tmp_path, monkeypatch):
        import argparse

        import hprobes
        from hprobes import cli

        probe_base = tmp_path / "probe"
        probe_base.with_suffix(".json").write_text(
            json.dumps({"config": {"h_neurons": [[0, 0]]}, "fit": {"n_h_neurons": 1}})
        )

        class FakeProbe:
            h_neurons_ = [(0, 0)]
            n_neurons_ = 1
            seed = 42
            _layers = [0]
            _layer_dims = {0: 16}
            _val_response_samples = [{"question": f"Q{i}", "answer": "A"} for i in range(10)]
            _open_answer = "answer"
            _answer_key = "answer"
            _use_chat_template = False
            readout_max_new_tokens = 16
            readout = "both"
            _val_prompts = []
            _val_gt = []

        class FakeHProbes:
            @staticmethod
            def load(path, model, tokenizer):
                return FakeProbe()

        monkeypatch.setattr(hprobes, "HProbes", FakeHProbes)
        monkeypatch.setattr(cli, "_load_model", lambda args: (object(), object()))
        seen = {}

        def fake_causal(
            model,
            tokenizer,
            neurons,
            layers,
            subset,
            open_answer,
            answer_key,
            max_new_tokens,
            alphas,
            use_chat_template=False,
        ):
            seen["neurons"] = neurons
            seen["subset_n"] = len(subset)
            return {a: 0.5 for a in alphas}, {a: [True, False, True, False] for a in alphas}

        monkeypatch.setattr(cli, "_causal_validation_run", fake_causal)
        args = argparse.Namespace(
            probe=str(probe_base),
            model="m",
            device="cpu",
            dtype="float32",
            attn_implementation="auto",
            trust_remote_code=False,
            alphas=None,
            causal_samples=4,
            causal_seeds=1,
            random_baseline=False,
            max_new_tokens=None,
        )
        cli.cmd_validate(args)
        doc = json.loads(probe_base.with_suffix(".json").read_text())
        cv = doc["causal_validation"]
        assert cv["n_samples"] == 4
        assert cv["h_neurons"]["0.0"]["mean"] == 0.5
        assert seen["neurons"] == [(0, 0)]
        assert seen["subset_n"] == 4
        vp = doc["validation_provenance"]
        assert vp["role"] == "validate"
        assert vp["config"]["alphas"] == [0.0, 1.0, 2.0]
        assert vp["config"]["causal_samples"] == 4
        assert vp["config"]["causal_seeds"] == 1
        assert vp["data"]["probe"] == str(probe_base)
        assert vp["data"]["n_samples"] == 4
        assert "scikit-learn" in vp["environment"]["packages"]


class TestGridCLI:
    @staticmethod
    def _parse(monkeypatch, attr, argv):
        import sys

        from hprobes import cli

        captured = {}
        monkeypatch.setattr(cli, attr, lambda args: captured.update(vars(args)))
        monkeypatch.setattr(sys, "argv", ["hprobes"] + argv)
        cli.main()
        return captured

    def test_fit_parses_grid_and_jobs(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            "cmd_fit",
            [
                "fit",
                "--features",
                "f",
                "--output",
                "o",
                "--l1-c-grid",
                "0.1,0.5,1.0",
                "--l1-jobs",
                "4",
            ],
        )
        assert args["l1_c_grid"] == [0.1, 0.5, 1.0]
        assert args["l1_jobs"] == 4

    def test_run_parses_grid_and_jobs(self, monkeypatch):
        args = self._parse(
            monkeypatch,
            "cmd_run",
            [
                "run",
                "--model",
                "m",
                "--data",
                "d",
                "--l1-c-grid",
                "0.5,1.0",
                "--l1-jobs",
                "2",
            ],
        )
        assert args["l1_c_grid"] == [0.5, 1.0]
        assert args["l1_jobs"] == 2

    def test_single_l1_c_default_unchanged(self, monkeypatch):
        args = self._parse(monkeypatch, "cmd_run", ["run", "--model", "m", "--data", "d"])
        assert args["l1_c"] == 1.0
        assert args["l1_c_grid"] is None
        assert args["l1_jobs"] == 1

    @pytest.mark.parametrize(
        "argv",
        [
            ["fit", "--features", "f", "--output", "o", "--l1-c-grid", "0.5,abc"],
            ["fit", "--features", "f", "--output", "o", "--l1-c-grid", "0.5,0"],
            ["fit", "--features", "f", "--output", "o", "--l1-c-grid", "0.5,-1"],
            ["fit", "--features", "f", "--output", "o", "--l1-c-grid", "0.5,0.5"],
            ["fit", "--features", "f", "--output", "o", "--l1-c-grid", ""],
            ["fit", "--features", "f", "--output", "o", "--l1-jobs", "0"],
            ["run", "--model", "m", "--data", "d", "--l1-c-grid", "bad"],
        ],
    )
    def test_rejects_invalid_grid_args(self, monkeypatch, argv):
        import sys

        from hprobes import cli

        monkeypatch.setattr(sys, "argv", ["hprobes"] + argv)
        with pytest.raises(SystemExit):
            cli.main()

    def test_cmd_fit_grid_saves_variants_and_grid_json(self, tmp_path, monkeypatch):
        import argparse

        from hprobes import cli
        from hprobes.rows import save_rows
        from test_grid import _artifact

        def _fail(*args, **kwargs):
            raise AssertionError("cmd_fit grid must not load a model")

        monkeypatch.setattr(cli, "_load_model", _fail)
        art = _artifact("live")
        features = str(tmp_path / "features")
        save_rows(art, features)
        out = str(tmp_path / "probe")
        args = argparse.Namespace(
            features=features,
            output=out,
            l1_c=1.0,
            top_k=0,
            auto_safety=0.8,
            validation_split=0.2,
            seed=42,
            solver="auto",
            no_predictions=False,
            check_l2=False,
            stability=False,
            stability_n_jobs=None,
            correlation=False,
            l1_c_grid=[0.5, 1.0],
            l1_jobs=2,
        )
        cli.cmd_fit(args)
        for label in ("C0.5", "C1.0"):
            assert (tmp_path / f"probe.{label}.json").exists()
            assert (tmp_path / f"probe.{label}.safetensors").exists()
            doc = json.loads((tmp_path / f"probe.{label}.json").read_text())
            assert doc["config"]["l1_C"] == float(label[1:])
            assert doc["fit"]["n_h_neurons"] == doc["score"]["n_h_neurons"]
        assert not (tmp_path / "probe.C1.json").exists()
        grid = json.loads((tmp_path / "probe.grid.json").read_text())
        assert grid["selected_C"] in (0.5, 1.0)
        assert [r["label"] for r in grid["results"]] == ["C0.5", "C1.0"]
        assert sum(r["selected"] for r in grid["results"]) == 1
        assert grid["selected_probe"] == f"{out}.C{grid['selected_C']}"
        assert all(r["saved_json"] for r in grid["results"])


@pytest.mark.parametrize(
    "argv",
    [
        ["hprobes", "fit", "--features", "f", "--output", "o", "--cluster"],
        ["hprobes", "moe-fit", "--features", "f", "--output", "o", "--cluster"],
        ["hprobes", "moe", "--model", "m", "--data", "d", "--cluster"],
        ["hprobes", "run", "--model", "m", "--data", "d", "--cluster"],
    ],
)
def test_cluster_flag_removed(monkeypatch, capsys, argv):
    import sys

    from hprobes import cli

    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --cluster" in capsys.readouterr().err
