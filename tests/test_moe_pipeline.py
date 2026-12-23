"""Tests for the staged MoE pipeline (#103): frozen rows, solver parity, open-ended capture."""

import numpy as np
import pytest
import torch

import _fake_moe
from hprobes import HProbes
from hprobes.moe import (
    MoECapture,
    fit_moe_probe,
    load_moe_rows,
    moe_intervention_maps,
    parse_moe_feature_name,
    save_moe_rows,
)
from test_probe import _Tokenizer


class _ChatTokenizer(_Tokenizer):
    chat_template = "dummy"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages)


class _SeqMoE(_fake_moe._FakeMoEModel):
    """Fake MoE whose decision-position hidden varies with the full prompt."""

    def forward(self, input_ids=None, attention_mask=None, **kw):
        from types import SimpleNamespace

        ids = input_ids[0]
        hidden = self.embed(ids)
        hidden = hidden + hidden.mean(dim=0, keepdim=True)
        e0 = ids % self.num_experts
        e1 = (ids + 1) % self.num_experts
        top_k_index = torch.stack([e0, e1], dim=-1)
        top_k_weights = torch.full(top_k_index.shape, 1.0 / self.k, dtype=torch.float)
        out = self.model.layers[0].mlp.experts(hidden, top_k_index, top_k_weights)
        logits = self.head(hidden + out)
        return SimpleNamespace(logits=logits.unsqueeze(0))


def _mcq_samples(n=8):
    return [
        {"question": f"Q{i}?", "options": ["aa", "bb", "cc", "dd"], "answer": i % 2}
        for i in range(n)
    ]


def _open_samples(n=4):
    return [
        {
            "question": f"Question {i}?",
            "answer": "alpha",
            "_response": f"answer {i} is alpha",
            "_judge": "true" if i % 2 == 0 else "false",
        }
        for i in range(n)
    ]


def test_save_load_moe_rows_roundtrip(tmp_path):
    model = _fake_moe._FakeMoEModel()
    tok = _Tokenizer()
    probe = HProbes(model, tok, l1_C=1.0, seed=42, readout="logits")
    samples = _mcq_samples(6)
    artifact = probe.extract_moe_features(
        samples, layers=[0], per_expert_top_n=2, top_k=8, min_active=1
    )
    artifact.meta["provenance"] = {"stage": "extract", "config": {"seed": 42}}
    base = str(tmp_path / "frozen")
    paths = save_moe_rows(artifact, base)
    assert len(paths) == 2
    loaded = load_moe_rows(base)
    assert np.array_equal(loaded.labels, artifact.labels)
    assert loaded.samples == artifact.samples
    assert loaded.capture_meta == artifact.capture_meta
    assert loaded.meta == artifact.meta
    assert len(loaded.feats) == len(artifact.feats)
    assert len(loaded.routings) == len(artifact.routings)
    for a, b in zip(loaded.feats, artifact.feats):
        assert set(a.keys()) == set(b.keys())
        for key in a:
            assert a[key][0] == b[key][0]
            assert torch.equal(a[key][1], b[key][1])
            assert torch.equal(a[key][2], b[key][2])
    for a, b in zip(loaded.routings, artifact.routings):
        assert torch.equal(a, b)


def test_staged_fit_matches_one_shot_moe_and_uses_newton_cd(tmp_path):
    samples = _mcq_samples(8)
    model = _fake_moe._FakeMoEModel()
    tok = _Tokenizer()
    one = HProbes(model, tok, l1_C=1.0, seed=42, readout="logits", solver="auto")
    one.fit_moe(
        samples,
        layers=[0],
        per_expert_top_n=2,
        top_k=8,
        min_active=1,
        routing_baseline=False,
    )
    assert one.moe_["solver_used"] == "newton-cd"

    artifact = HProbes(model, tok, l1_C=1.0, seed=42, readout="logits").extract_moe_features(
        samples, layers=[0], per_expert_top_n=2, top_k=8, min_active=1
    )
    base = str(tmp_path / "frozen")
    save_moe_rows(artifact, base)
    loaded = load_moe_rows(base)
    staged = fit_moe_probe(loaded, l1_C=1.0, seed=42, solver="auto")
    assert staged["solver_used"] == "newton-cd"
    names_one = [one.moe_["feature_names"][j] for j in one.moe_["selected"]]
    names_staged = [staged["feature_names"][j] for j in staged["selected"]]
    assert names_staged == names_one
    assert staged["llr"] == pytest.approx(one.moe_["llr"])


def test_open_ended_moe_capture_dual_span_and_fit(tmp_path):
    samples = _open_samples(4)
    model = _fake_moe._FakeMoEModel()
    tok = _ChatTokenizer()
    probe = HProbes(model, tok, l1_C=1.0, seed=42, readout="logits")
    artifact = probe.extract_moe_features_from_responses(
        samples, layers=[0], per_expert_top_n=2, top_k=8, min_active=1
    )
    assert artifact.capture_meta["mode"] == "open_ended"
    assert artifact.capture_meta["n_answer_rows"] == len(samples)
    assert len(artifact.feats) == 2 * len(samples)
    assert list(artifact.labels) == [0, 1, 0, 1, 0, 0, 0, 0]
    assert len(artifact.prompts) == len(artifact.feats)
    assert len(artifact.samples) == len(artifact.feats)
    assert len(artifact.row_to_sample) == len(artifact.feats)
    base = str(tmp_path / "open_rows")
    save_moe_rows(artifact, base)
    loaded = load_moe_rows(base)
    assert loaded.capture_meta["mode"] == "open_ended"
    metrics = fit_moe_probe(loaded, l1_C=1.0, seed=42, solver="auto")
    assert metrics["solver"] == "auto"
    assert metrics["solver_used"] == "newton-cd"


def test_moe_feature_name_parsing_and_intervention_maps():
    names = [
        "L0:E1:N5",
        "L0:E1:N7",
        "L2:S:N3",
        "L0:E0",  # routing-only column
    ]
    routed, shared, skipped = moe_intervention_maps(names)
    assert routed == {0: {1: [5, 7]}}
    assert shared == {2: [3]}
    assert skipped == ["L0:E0"]
    assert parse_moe_feature_name("L0:E1:N5") == (0, 1, 5)
    assert parse_moe_feature_name("L2:S:N3") == (2, "shared", 3)
    assert parse_moe_feature_name("L0:E0") is None


def test_moe_capture_multi_expert_interventions():
    torch.manual_seed(0)
    experts = _fake_moe._FakeMoEExperts(num_experts=4, d_model=8, d_ff=6)
    hidden = torch.randn(4, 8)
    top_k_index = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]])
    weights = torch.full((4, 2), 0.5)
    base = experts(hidden, top_k_index, weights)
    cap = MoECapture(num_experts=4, layer=0)
    handle = cap.attach(experts)
    cap.set_expert_interventions({0: [0], 2: [1, 2]}, alpha=0.0)
    out = experts(hidden, top_k_index, weights)
    handle.remove()
    assert not torch.allclose(out, base)
    # expert 1 and 3 untouched: token 3 has slots [0, 3]; expert 0 zeroed so changed
    # Check a row where only experts 1 and 3 are active is unchanged: construct separately.
    cap2 = MoECapture(num_experts=4, layer=0)
    h2 = cap2.attach(experts)
    cap2.set_expert_interventions({0: [0]}, alpha=0.0)
    idx = torch.tensor([[1, 3], [1, 2], [3, 1], [2, 3]])
    out2 = experts(hidden, idx, weights)
    base2_cap = MoECapture(num_experts=4, layer=0)
    hb = base2_cap.attach(experts)
    base2 = experts(hidden, idx, weights)
    hb.remove()
    h2.remove()
    assert torch.equal(out2, base2)


def test_moe_cli_parses_staged_commands(monkeypatch):
    import sys

    from hprobes import cli

    captured = {}
    monkeypatch.setattr(cli, "cmd_moe_extract", lambda args: captured.update(vars(args)))
    monkeypatch.setattr(
        sys, "argv", ["hprobes", "moe-extract", "--model", "m", "--data", "d", "--output", "o"]
    )
    cli.main()
    assert captured["mcq"] is False
    assert captured["output"] == "o"
    captured.clear()
    monkeypatch.setattr(cli, "cmd_moe_fit", lambda args: captured.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["hprobes", "moe-fit", "--features", "f", "--output", "o"])
    cli.main()
    assert captured["features"] == "f"
    captured.clear()
    monkeypatch.setattr(cli, "cmd_moe_fit", lambda args: captured.update(vars(args)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hprobes",
            "moe-fit",
            "--features",
            "f",
            "--output",
            "o",
            "--l2",
            "--correlation",
            "--cluster",
        ],
    )
    cli.main()
    assert captured["features"] == "f"
    assert captured["check_l2"] is True
    assert captured["correlation"] is True
    assert captured["cluster"] is True
    captured.clear()
    monkeypatch.setattr(cli, "cmd_moe_validate", lambda args: captured.update(vars(args)))
    monkeypatch.setattr(
        sys,
        "argv",
        ["hprobes", "moe-validate", "--probe", "p", "--model", "m", "--random-baseline"],
    )
    cli.main()
    assert captured["random_baseline"] is True


def test_moe_staged_cli_mcq_end_to_end(monkeypatch, tmp_path):
    import json
    import sys

    from hprobes import cli

    data = tmp_path / "medqa.jsonl"
    rows = [
        {
            "question": ("A" if i % 2 == 0 else "B") * 20,
            "options": {"A": "aa", "B": "bb", "C": "cc", "D": "dd"},
            "answer_idx": "A" if i % 2 == 0 else "B",
        }
        for i in range(20)
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    model = _SeqMoE()
    tok = _Tokenizer()
    monkeypatch.setattr(cli, "_load_model", lambda args: (tok, model))
    feats = str(tmp_path / "features" / "frozen")
    probe = str(tmp_path / "probe" / "moe_probe")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hprobes",
            "moe-extract",
            "--model",
            "m",
            "--data",
            str(data),
            "--mcq",
            "--format",
            "medqa",
            "--layers",
            "0",
            "--per-expert-top-n",
            "2",
            "--top-k",
            "8",
            "--min-active",
            "1",
            "--output",
            feats,
        ],
    )
    cli.main()
    assert (tmp_path / "features" / "frozen.npz").exists()
    assert (tmp_path / "features" / "frozen.json").exists()
    rows_json = json.loads((tmp_path / "features" / "frozen.json").read_text())
    assert rows_json["meta"]["provenance"]["role"] == "extract"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hprobes",
            "moe-fit",
            "--features",
            feats,
            "--output",
            probe,
            "--l1-c",
            "100.0",
            "--per-expert-top-n",
            "2",
            "--top-k",
            "8",
            "--min-active",
            "1",
            "--l2",
            "--correlation",
            "--cluster",
            "--no-routing-baseline",
        ],
    )
    cli.main()
    probe_doc = json.loads((tmp_path / "probe" / "moe_probe.json").read_text())
    assert probe_doc["config"]["solver_used"] == "newton-cd"
    assert probe_doc["config"]["l2"] is True
    assert probe_doc["config"]["correlation"] is True
    assert probe_doc["config"]["cluster"] is True
    assert probe_doc["provenance"]["role"] == "fit"
    assert probe_doc["provenance"]["config"]["l2"] is True
    assert probe_doc["provenance"]["config"]["correlation"] is True
    assert probe_doc["provenance"]["config"]["cluster"] is True
    assert probe_doc["selected_features"]
    assert "l2" in probe_doc and "correlation" in probe_doc and "cluster" in probe_doc

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hprobes",
            "moe-validate",
            "--probe",
            probe,
            "--model",
            "m",
            "--alphas",
            "0,1",
            "--causal-samples",
            "4",
            "--causal-seeds",
            "1",
            "--random-baseline",
        ],
    )
    cli.main()
    validated = json.loads((tmp_path / "probe" / "moe_probe.json").read_text())
    assert "0.0" in validated["causal_validation"]["h_neurons"]
    assert "1.0" in validated["causal_validation"]["h_neurons"]
    assert "random_baseline" in validated["causal_validation"]
    assert validated["validation_provenance"]["role"] == "validate"


def test_gemma4_style_block_layout_supported():
    """Gemma 4 MoE keeps experts on the decoder block + dense mlp branch."""

    from hprobes.moe import SharedExpertCapture, moe_experts_module, moe_shared_down_proj

    class _Gemma4Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Sequential()  # placeholder replaced below
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = torch.nn.Linear(6, 8, bias=False)
            self.experts = _fake_moe._FakeMoEExperts(num_experts=4, d_model=8, d_ff=6)

    block = _Gemma4Block()
    assert moe_experts_module(block) is block.experts
    assert moe_shared_down_proj(block) is block.mlp.down_proj
    cap = SharedExpertCapture(block.mlp, 0)
    assert cap.available
    cap.attach()
    x = torch.randn(3, 6)
    block.mlp.down_proj(x)
    cap.remove()
    assert cap.acts is not None and cap.acts.shape == (3, 6)


def test_gemma4_style_moe_extraction_with_fake_model(tmp_path):
    """Fake Gemma-4-like decoder block (block.experts + block.mlp) extracts rows."""

    class _Gemma4FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = torch.nn.Linear(8, 8, bias=False)
            self.experts = _fake_moe._FakeMoEExperts(num_experts=4, d_model=8, d_ff=6)

    class _Gemma4FakeModel(_fake_moe._FakeMoEModel):
        def __init__(self):
            super().__init__()
            layer = _Gemma4FakeLayer()
            self.model.layers = torch.nn.ModuleList([layer])

        def forward(self, input_ids=None, attention_mask=None, **kw):
            from types import SimpleNamespace

            ids = input_ids[0]
            hidden = self.embed(ids)
            e0 = ids % self.num_experts
            e1 = (ids + 1) % self.num_experts
            top_k_index = torch.stack([e0, e1], dim=-1)
            weights = torch.full(top_k_index.shape, 1.0 / self.k, dtype=torch.float)
            layer = self.model.layers[0]
            dense = layer.mlp.down_proj(hidden)
            out = layer.experts(hidden, top_k_index, weights)
            logits = self.head(hidden + dense + out)
            return SimpleNamespace(logits=logits.unsqueeze(0))

    model = _Gemma4FakeModel()
    tok = _Tokenizer()
    samples = _mcq_samples(6)
    probe = HProbes(model, tok, l1_C=1.0, seed=42, readout="logits")
    artifact = probe.extract_moe_features(
        samples, layers=[0], per_expert_top_n=2, top_k=8, min_active=1
    )
    assert len(artifact.feats) == 6
    assert artifact.capture_meta["num_experts"] == 4
    assert artifact.capture_meta["shared_layers"] == [0]
    # shared dense MLP branch captured as (layer, "shared")
    assert any((0, "shared") in f for f in artifact.feats)
    # mixed feature dimensions (routed 6 vs shared dense 8) survive save/load
    base = str(tmp_path / "gemma4_rows")
    save_moe_rows(artifact, base)
    loaded = load_moe_rows(base)
    for a, b in zip(loaded.feats, artifact.feats):
        for key in a:
            assert a[key][1].shape == b[key][1].shape
            assert torch.equal(a[key][1], b[key][1])


def test_dense_extract_oom_splits_batch_and_retries(monkeypatch):
    from test_probe import _Model

    import hprobes.probe as probe_mod

    model = _Model()
    tok = _Tokenizer()
    samples = [{"question": f"Q{i}?", "options": ["aa", "bb"], "answer": i % 2} for i in range(4)]
    real = probe_mod.forward_cett_batch

    def flaky_forward(model, enc, layers, col_norms, positions):
        if len(positions) > 1:
            raise torch.OutOfMemoryError("synthetic OOM")
        return real(model, enc, layers, col_norms, positions)

    monkeypatch.setattr(probe_mod, "forward_cett_batch", flaky_forward)
    probe = HProbes(model, tok, batch_size=4, readout="logits")
    artifact = probe.extract_features(samples, options_key="options", answer_key="answer")
    assert len(artifact.samples) == 4
    assert artifact.rows.shape[0] == 4


def test_dense_extract_oom_at_batch_one_raises(monkeypatch):
    from test_probe import _Model

    import hprobes.probe as probe_mod

    model = _Model()
    tok = _Tokenizer()
    samples = [{"question": "Q0?", "options": ["aa", "bb"], "answer": 0}]

    def always_oom(*args, **kwargs):
        raise torch.OutOfMemoryError("synthetic OOM")

    monkeypatch.setattr(probe_mod, "forward_cett_batch", always_oom)
    probe = HProbes(model, tok, batch_size=2, readout="logits")
    with pytest.raises(torch.OutOfMemoryError):
        probe.extract_features(samples, options_key="options", answer_key="answer")


def test_moe_fast_generation_switches_to_eager_before_capture(monkeypatch, tmp_path):
    import json
    import sys

    from hprobes import cli

    class _SwitchableMoE(_fake_moe._FakeMoEModel):
        def __init__(self):
            super().__init__()
            self.impl = "grouped_mm"
            self.switch_calls = []

        def get_experts_implementation(self):
            return {"": self.impl, "text_config": self.impl}

        def set_experts_implementation(self, impl):
            self.switch_calls.append(impl)
            self.impl = impl

    data = tmp_path / "bioasq.jsonl"
    rows = [{"question": f"Q{i}?", "answer": "alpha"} for i in range(2)]
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    model = _SwitchableMoE()
    tok = _ChatTokenizer()
    monkeypatch.setattr(cli, "_load_model", lambda args: (tok, model))
    seen = {}

    def fake_filter(samples, m, tokenizer, *args, **kwargs):
        seen["impl_during_generation"] = m.impl
        return _open_samples(2)

    monkeypatch.setattr(cli, "_filter_consistent", fake_filter)
    out = tmp_path / "features" / "fast_open"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hprobes",
            "moe-extract",
            "--model",
            "m",
            "--data",
            str(data),
            "--output",
            str(out),
            "--fast-generation",
            "--chat-template",
            "--layers",
            "0",
            "--per-expert-top-n",
            "2",
            "--top-k",
            "8",
            "--min-active",
            "1",
            "--batch-size",
            "2",
        ],
    )
    cli.main()
    assert seen["impl_during_generation"] == "grouped_mm"
    assert model.switch_calls == ["eager"]
    assert model.impl == "eager"
    meta = json.loads((tmp_path / "features" / "fast_open.json").read_text())["meta"]
    assert meta["generation_experts_implementation"] == "grouped_mm"
    assert meta["capture_experts_implementation"] == "eager"
    prov_cfg = meta["provenance"]["config"]
    assert prov_cfg["generation_experts_implementation"] == "grouped_mm"
    assert prov_cfg["capture_experts_implementation"] == "eager"


def test_moe_fast_generation_rejects_eager_flag(monkeypatch, tmp_path):
    import json
    import sys

    from hprobes import cli

    data = tmp_path / "bioasq.jsonl"
    data.write_text(json.dumps({"question": "Q?", "answer": "alpha"}) + "\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hprobes",
            "moe-extract",
            "--model",
            "m",
            "--data",
            str(data),
            "--output",
            str(tmp_path / "out"),
            "--fast-generation",
            "--experts-implementation",
            "eager",
        ],
    )
    with pytest.raises(SystemExit, match="--fast-generation"):
        cli.main()
