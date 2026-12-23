"""Tests for active-only per-expert MoE capture (issue #41, phase 0)."""

import numpy as np
import pytest
import torch
from torch import nn

from hprobes.moe import MoECapture, MoESketch


def _toy_experts(num_experts=4, d_in=8, d_inter=6):
    """Minimal module matching the family contract."""

    class ToyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = num_experts
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_inter, d_in) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(num_experts, d_in, d_inter) * 0.1)
            self.act_fn = nn.SiLU()

        def forward(self, hidden_states, top_k_index, top_k_weights):
            # Family-faithful ordering: mirrors Olmoe/Qwen2Moe/Qwen3.5MoE
            # experts modules (one_hot -> permute -> slot-major where), including
            # the extra sentinel class (num_experts + 1) that is skipped. Row
            # order inside each expert's batched matmul matters for bitwise
            # equality on some BLAS backends, so the toy must match the real
            # families -- and the MoECapture wrapper replays exactly this.
            final = torch.zeros_like(hidden_states)
            expert_mask = torch.nn.functional.one_hot(
                top_k_index, num_classes=self.num_experts + 1
            ).permute(2, 1, 0)
            for e in range(self.num_experts + 1):
                if e == self.num_experts:
                    continue
                if expert_mask[e].sum() == 0:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                x = hidden_states[token_idx]
                gate, up = torch.nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                out = torch.nn.functional.linear(act, self.down_proj[e])
                out = out * top_k_weights[token_idx, top_k_pos, None]
                final.index_add_(0, token_idx, out)
            return final

    return ToyExperts()


class TestMoESketch:
    def test_active_only_stats(self):
        sketch = MoESketch(num_experts=3)
        a1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        sketch.update(0, 1, a1, torch.tensor([0.5, 0.5]))
        stats = sketch.expert_stats(0, 1)
        assert stats["n_active"] == 2
        assert stats["mean_abs"] == (1 + 2 + 3 + 4) / 4
        assert stats["gate_mean"] == 0.5
        untouch = sketch.expert_stats(0, 0)
        assert untouch["n_active"] == 0 and untouch["mean_abs"] == 0.0

    def test_insertion_order_determinism(self):
        """Same rows in the same order produce bit-identical sketch state.

        This is the property the masked bootstrap path relies on: rows are
        appended in a fixed order, so resuming/replaying yields the same stats.
        """
        rng = np.random.default_rng(0)
        rows = rng.normal(size=(7, 5)).astype(np.float32)
        gates = rng.random(7).astype(np.float32)
        one_pass = MoESketch(num_experts=1)
        one_pass.update(0, 0, torch.from_numpy(rows), torch.from_numpy(gates))
        replay = MoESketch(num_experts=1)
        replay.update(0, 0, torch.from_numpy(rows[:4]), torch.from_numpy(gates[:4]))
        replay.update(0, 0, torch.from_numpy(rows[4:]), torch.from_numpy(gates[4:]))
        f, p = one_pass.per_layer[0][0], replay.per_layer[0][0]
        assert f["n"] == p["n"] == 7
        assert torch.equal(f["mean"], p["mean"])
        assert torch.equal(f["M2"], p["M2"])
        assert f["gate_sum"] == p["gate_sum"]

    def test_variance_matches_numpy(self):
        rng = np.random.default_rng(1)
        rows = torch.from_numpy(rng.normal(size=(20, 4)).astype(np.float32))
        sketch = MoESketch(num_experts=1)
        sketch.update(0, 0, rows, torch.ones(20))
        stats = sketch.expert_stats(0, 0)
        assert stats["var_mean"] == float(rows.var(dim=0, unbiased=True).mean())


class TestMoECapture:
    def setup_method(self):
        torch.manual_seed(0)
        self.d_in, self.num_experts = 8, 4
        self.experts = _toy_experts(self.num_experts, self.d_in)
        self.hidden = torch.randn(6, self.d_in)
        k = 2
        self.top_k_index = torch.stack([torch.randperm(self.num_experts)[:k] for _ in range(6)])
        w = torch.rand(6, k)
        self.top_k_weights = w / w.sum(dim=-1, keepdim=True)

    def test_wrapped_forward_bit_identical_and_removable(self):
        base = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        cap = MoECapture(num_experts=self.num_experts, layer=0)
        handle = cap.attach(self.experts)
        wrapped = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        assert torch.equal(wrapped, base)
        handle.remove()
        again = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        assert torch.equal(again, base)

    def test_records_match_routing_mask(self):
        cap = MoECapture(num_experts=self.num_experts, layer=3)
        handle = cap.attach(self.experts)
        self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        handle.remove()
        per_expert_tokens = {}
        for rec in cap.records:
            per_expert_tokens[rec["expert"]] = sorted(rec["tokens"].tolist())
        for e in range(self.num_experts):
            expected = sorted((self.top_k_index == e).nonzero(as_tuple=False)[:, 0].tolist())
            assert per_expert_tokens.get(e, []) == expected
        summary = cap.summary()
        total = sum(row["n_active"] for row in summary)
        assert total == self.top_k_index.numel()

    def test_records_pair_rows_with_family_loop_order(self):
        """Recorded metadata must pair 1:1 with the activation rows.

        Regression: metadata was re-derived token-major while the family loop
        replays the slot-major order of its ``(k, T)`` expert mask, permuting
        ``tokens``/``slots``/``gates`` relative to ``acts`` whenever an expert
        sat at crossing (token, slot) pairs.
        """
        hidden = self.hidden
        # expert 0 at (t0, s1) and (t1, s0): token-major is [t0s1, t1s0],
        # slot-major (loop order) is [t1s0, t0s1] -- the orders diverge.
        top_k_index = torch.tensor([[1, 0], [0, 1], [2, 3], [3, 2], [2, 0], [1, 3]])
        weights = torch.full((6, 2), 0.5)

        cap = MoECapture(num_experts=self.num_experts, layer=0)
        handle = cap.attach(self.experts)
        self.experts(hidden, top_k_index, weights)
        handle.remove()

        rows = 0
        for rec in cap.records:
            e = rec["expert"]
            toks = rec["tokens"]
            # Recompute in the same batched form the loop used: per-row 1-D
            # evaluation is not bit-comparable (BLAS uses different kernels
            # for single-row vs batched inputs). Comparing the full tensor
            # also pins the row ORDER, not just per-row content.
            gate, up = torch.nn.functional.linear(hidden[toks], self.experts.gate_up_proj[e]).chunk(
                2, dim=-1
            )
            expected = self.experts.act_fn(gate) * up
            assert torch.equal(rec["acts"], expected)
            for j in range(toks.shape[0]):
                t, s = int(toks[j]), int(rec["slots"][j])
                assert float(rec["gates"][j]) == float(weights[t, s])
                rows += 1
        assert rows == top_k_index.numel()

    def test_attach_rejects_non_eager_experts_implementation(self):
        """Dispatched `batched_mm`/`grouped_mm` paths void the eager replay."""

        class _Cfg:
            _experts_implementation = "grouped_mm"

        self.experts.config = _Cfg()
        cap = MoECapture(num_experts=self.num_experts, layer=0)
        with pytest.raises(ValueError, match="eager"):
            cap.attach(self.experts)
        _Cfg._experts_implementation = "eager"
        handle = cap.attach(self.experts)
        handle.remove()

    def test_attach_allow_eager_switch(self):
        """Explicit opt-in may switch a loaded model to eager in place."""

        class _Cfg:
            _experts_implementation = "grouped_mm"

        cfg = _Cfg()
        self.experts.config = cfg
        cap = MoECapture(num_experts=self.num_experts, layer=0)
        with pytest.warns(UserWarning, match="eager"):
            handle = cap.attach(self.experts, allow_eager_switch=True)
        assert cfg._experts_implementation == "eager"
        handle.remove()

    def test_sentinel_expert_class_skipped_like_family(self):
        """The extra one-hot class is a sentinel: skip it, never record it.

        transformers' expert modules build one_hot with ``num_experts + 1``
        classes and silently drop rows routed to the sentinel class; the
        capture replay must mirror that instead of crashing or recording it.
        """
        sentinel = self.num_experts
        top_k_index = torch.tensor([[0, sentinel], [1, 2], [sentinel, 3], [2, 0], [3, 1], [0, 2]])
        weights = torch.full((6, 2), 0.5)
        base = self.experts(self.hidden, top_k_index, weights)

        cap = MoECapture(num_experts=self.num_experts, layer=0)
        handle = cap.attach(self.experts)
        wrapped = self.experts(self.hidden, top_k_index, weights)
        handle.remove()

        assert torch.equal(wrapped, base)
        assert all(rec["expert"] != sentinel for rec in cap.records)

    def test_routing_override_casts_to_model_dtype(self):
        """Override tensors must be cast to the routing tensors' dtypes.

        Real models route in bf16; fp32 override weights previously hit an
        in-place index-put dtype error inside the capture wrapper.
        """
        top_k_index = torch.tensor([[0, 1], [2, 3], [0, 3], [1, 2], [0, 2], [1, 3]])
        top_k_weights = torch.full((6, 2), 0.5, dtype=torch.bfloat16)
        cap = MoECapture(num_experts=self.num_experts, layer=0)
        handle = cap.attach(self.experts)
        cap.set_routing_override(
            [3], torch.tensor([[2, 1]]), torch.tensor([[0.25, 0.75]], dtype=torch.float)
        )
        out = self.experts(self.hidden, top_k_index, top_k_weights)
        handle.remove()
        assert out.dtype == self.hidden.dtype
        assert cap._ctx["top_k_weights"].dtype == torch.bfloat16
        eff_w = cap.gate_table()
        assert [float(x) for x in eff_w[3]] == [0.25, 0.75]

    def test_routing_and_gate_tables(self):
        cap = MoECapture(num_experts=self.num_experts, layer=0)
        handle = cap.attach(self.experts)
        self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        handle.remove()
        assert torch.equal(cap.routing_table(), self.top_k_index)
        assert torch.allclose(cap.gate_table(), self.top_k_weights)

    def test_unknown_family_contract_raises(self):
        cap = MoECapture(num_experts=2, layer=0)

        def bad_forward(hidden_states):
            return hidden_states

        self.experts.forward = bad_forward
        cap.attach(self.experts)
        try:
            self.experts(self.hidden)
        except TypeError:
            return  # missing routing args: family contract not met
        raise AssertionError("expected TypeError for non-MoE contract")


class TestSharedExpertCapture:
    @staticmethod
    def _mlp(with_gate: bool = True):
        class _Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.down_proj = nn.Linear(4, 6, bias=False)

            def forward(self, x):
                return self.down_proj(x)

        class _MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared_expert = _Shared()
                if with_gate:
                    self.shared_expert_gate = nn.Linear(4, 1, bias=False)

            def forward(self, x):
                y = self.shared_expert(x)
                if with_gate:
                    y = torch.sigmoid(self.shared_expert_gate(x)) * y
                return y

        return _MLP()

    def test_captures_decision_row_and_sigmoid_gate(self):
        from hprobes.moe import SharedExpertCapture

        torch.manual_seed(0)
        mlp = self._mlp()
        cap = SharedExpertCapture(mlp, 0)
        assert cap.available
        cap.attach()
        x = torch.randn(3, 4)
        mlp(x)
        cap.remove()

        tokens, acts, gates = cap.decision_feature(1)
        assert tokens == [1]
        assert acts.shape == (1, 4)
        assert torch.allclose(acts[0], x[1])  # input to shared down_proj
        expected_gate = torch.sigmoid(mlp.shared_expert_gate(x)).reshape(-1)[1]
        assert torch.allclose(gates[0], expected_gate.detach())

    def test_unavailable_without_shared_expert(self):
        from hprobes.moe import SharedExpertCapture

        class _MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = nn.Linear(4, 4)

        cap = SharedExpertCapture(_MLP(), 0)
        assert not cap.available
        assert cap.decision_feature(0) is None


class _Recorder:
    """Lightweight capture double: no model, direct records."""

    def __init__(self, layer, num_experts, n_tokens):
        self.layer = layer
        self.num_experts = num_experts
        self.records = []
        self._n_tokens = n_tokens
        self._routing = None
        self._gates = None
        self.sketch = MoESketch(num_experts=num_experts)
        self._token_norm = None

    def routing_table(self):
        return self._routing

    def gate_table(self):
        return self._gates

    def set_routing(self, routing, gates):
        self._routing = routing
        self._gates = gates

    def add_record(self, expert, tokens, gates, acts):
        acts_t = torch.as_tensor(acts, dtype=torch.float)
        gates_t = torch.tensor(gates, dtype=torch.float) if not torch.is_tensor(gates) else gates
        self.sketch.update(self.layer, expert, acts_t, gates_t)
        self.records.append(
            {
                "layer": self.layer,
                "expert": expert,
                "tokens": torch.tensor(tokens),
                "slots": torch.zeros(len(tokens), dtype=torch.long),
                "gates": gates_t,
                "token_norm": torch.ones(len(tokens)),
                "acts": acts_t,
            }
        )

    def _ctx(self):
        return {}


class TestMoESparseDataset:
    def _setup(self, score="mean_abs"):
        cap = _Recorder(layer=0, num_experts=2, n_tokens=4)
        cap.set_routing(
            torch.tensor([[0, 1], [0, 1], [1, 0], [0, 1]]),
            torch.tensor([[0.6, 0.4], [0.6, 0.4], [0.7, 0.3], [0.5, 0.5]]),
        )
        # expert 0 active on tokens [0,1,3] (slot 0) and [2] (slot 1)
        cap.add_record(0, [0, 1, 3], [0.6, 0.6, 0.5], [[2.0, 0.0], [4.0, 1.0], [6.0, 2.0]])
        cap.add_record(1, [0, 1, 2], [0.4, 0.4, 0.3], [[1.0, 1.0], [3.0, 2.0], [5.0, 4.0]])
        return cap

    def test_selection_scores_and_budget(self):
        from hprobes.moe import MoESparseDataset

        cap = self._setup()
        ds = MoESparseDataset(captures=[cap], per_expert_top_n=2, top_k=4)
        feats = ds.resolve_features()
        assert len(feats) == 4
        # stage-1 keeps only top-2 neurons per expert
        assert sum(1 for f in feats if f["expert"] == 0) == 2

    def test_min_active_floor_drops_rare_experts(self):
        from hprobes.moe import MoESparseDataset

        cap = _Recorder(layer=0, num_experts=2, n_tokens=3)
        cap.set_routing(torch.tensor([[0], [0], [1]]), torch.ones(3, 1))
        cap.add_record(0, [0, 1], [1.0, 1.0], [[1.0], [2.0]])
        cap.add_record(1, [2], [1.0], [[9.0]])
        ds = MoESparseDataset(captures=[cap], per_expert_top_n=4, top_k=10, min_active=2)
        feats = ds.resolve_features()
        assert all(f["expert"] == 0 for f in feats)

    def test_gate_weighted_values_and_structural_zeros(self):
        from hprobes.moe import MoESparseDataset

        cap = self._setup()
        ds = MoESparseDataset(captures=[cap], per_expert_top_n=1, top_k=10, gate_weighted=True)
        ds.resolve_features()
        out = ds.assemble_rows()
        rows = out["rows"]
        assert rows.shape == (4, len(ds.features_))
        # expert-0 top neuron; token 0 value = gate 0.6 * activation of that neuron
        f0 = next(f for f in ds.features_ if f["expert"] == 0)
        expected = 0.6 * float(
            torch.as_tensor([[2.0, 0.0], [4.0, 1.0], [6.0, 2.0]])[0, f0["neuron"]]
        )
        fi = ds.features_.index(f0)
        assert abs(float(rows[0, fi]) - expected) < 1e-6
        # expert-1 features are zero on token 3 (expert 1 routed only to 0,1,2)
        f1s = [i for i, f in enumerate(ds.features_) if f["expert"] == 1]
        assert all(float(rows[3, i]) == 0.0 for i in f1s)

    def test_contribution_normalization_uses_total_write(self):
        from hprobes.moe import MoESparseDataset

        cap = _Recorder(layer=0, num_experts=1, n_tokens=2)
        cap.set_routing(torch.tensor([[0], [0]]), torch.ones(2, 1))
        cap.add_record(0, [0, 1], [1.0, 1.0], [[1.0], [3.0]])
        cap._token_norm = torch.tensor([2.0, 6.0])  # explicit override
        ds = MoESparseDataset(captures=[cap], per_expert_top_n=1, top_k=1)
        ds.resolve_features()
        out = ds.assemble_rows()
        norms = out["token_norms"]
        assert float(norms[0]) == 2.0
        assert float(norms[1]) == 6.0


class TestMoEProbeFit:
    """Fitting-level gates: signal recovery, null behavior, routing control."""

    @staticmethod
    def _artifact(n=60, seed=0):
        import numpy as np

        from hprobes.moe import _MoEFeatures

        rng = np.random.default_rng(seed)
        feats, routings, labels = [], [], []
        for i in range(n):
            y = i % 2
            labels.append(y)
            # planted: expert 0 neuron 0 fires MORE on incorrect samples (y=1),
            # matching the H-Neuron convention (positive coef = error signal)
            acts = rng.normal(size=(6, 2)).astype("float32")
            acts[0, 0] = (2.0 if y == 1 else -2.0) + rng.normal(scale=0.3)
            acts[1, 0] = rng.normal(size=2).astype("float32")[0]
            feats.append(
                {
                    (0, 0): ([0], torch.tensor([acts[0]], dtype=torch.float), torch.tensor([0.9])),
                    (0, 1): ([0], torch.tensor([acts[1]], dtype=torch.float), torch.tensor([0.5])),
                }
            )
            routings.append(torch.tensor([[0, 1] if y == 0 else [1, 0]]))
        return _MoEFeatures(
            feats=feats,
            routings=routings,
            labels=np.array(labels),
            prompts=[f"p{i}" for i in range(n)],
            per_sample=[{"is_correct": bool(i % 2 == 0)} for i in range(n)],
            capture_meta={
                "layers": [0],
                "num_experts": 2,
                "score": "mean_abs",
                "per_expert_top_n": 8,
                "top_k": 16,
                "min_active": 1,
            },
        )

    def test_design_is_sparse_and_shaped(self):
        from hprobes.moe import _design_from_features

        art = self._artifact()
        X, design = _design_from_features(
            art, top_k=16, per_expert_top_n=8, score="mean_abs", min_active=1
        )
        assert X.shape == (60, len(design["feature_index"]))
        # structural sparsity: features of an inactive expert are exactly zero,
        # so each sample fires at most its per-expert picks (2 experts x picks)
        picks = design["feature_index"]
        per_expert = {}
        for key, _ in picks:
            per_expert[key] = per_expert.get(key, 0) + 1
        max_fired = picks and (2 * max(per_expert.values()))
        assert ((X != 0).sum(axis=1) <= max_fired).all()

    def test_design_supports_shared_expert_keys(self):
        from hprobes.moe import _MoEFeatures, _design_from_features

        rng = np.random.default_rng(0)
        feats = []
        for i in range(8):
            routed = rng.normal(size=(1, 3)).astype("float32")
            shared = (rng.normal(size=(1, 4)) + 5.0).astype("float32")
            feats.append(
                {
                    (0, 0): ([0], torch.from_numpy(routed), torch.tensor([0.5])),
                    (0, "shared"): ([0], torch.from_numpy(shared), torch.tensor([0.7])),
                }
            )
        art = _MoEFeatures(
            feats=feats,
            routings=[torch.tensor([[0]]) for _ in range(8)],
            labels=np.array([0, 1] * 4),
            prompts=[f"p{i}" for i in range(8)],
            per_sample=[{} for _ in range(8)],
            capture_meta={
                "layers": [0],
                "num_experts": 1,
                "score": "mean_abs",
                "per_expert_top_n": 2,
                "top_k": 3,
                "min_active": 1,
            },
        )
        X, design = _design_from_features(
            art, top_k=3, per_expert_top_n=2, score="mean_abs", min_active=1
        )
        assert X.shape == (8, len(design["feature_index"]))
        keys = {k for k, _ in design["feature_index"]}
        assert (0, "shared") in keys

    def test_feature_name_shared_vs_routed(self):
        from hprobes.moe import _feature_name

        assert _feature_name(2, 5, 3) == "L2:E5:N3"
        assert _feature_name(2, "shared", 3) == "L2:S:N3"

    def test_conditional_differs_from_mean_abs_when_expert_is_rare(self):
        """`conditional` uses active rows; `mean_abs` counts structural zeros."""
        from hprobes.moe import _MoEFeatures, _design_from_features

        n = 10
        feats = []
        for i in range(n):
            d = {(0, 0): ([0], torch.tensor([[1.0]]), torch.tensor([1.0]))}
            if i == 0:
                # expert 1 is rare but has a larger active-row mean
                d[(0, 1)] = ([0], torch.tensor([[2.0]]), torch.tensor([1.0]))
            feats.append(d)
        art = _MoEFeatures(
            feats=feats,
            routings=[torch.tensor([[0, 1]]) for _ in range(n)],
            labels=np.array([0, 1] * 5),
            prompts=[f"p{i}" for i in range(n)],
            per_sample=[{} for _ in range(n)],
            capture_meta={
                "layers": [0],
                "num_experts": 2,
                "score": "mean_abs",
                "per_expert_top_n": 1,
                "top_k": 1,
                "min_active": 1,
            },
        )
        _, dm = _design_from_features(
            art, top_k=1, per_expert_top_n=1, score="mean_abs", min_active=1
        )
        _, dc = _design_from_features(
            art, top_k=1, per_expert_top_n=1, score="conditional", min_active=1
        )
        assert dm["feature_index"][0][0] == (0, 0)
        assert dc["feature_index"][0][0] == (0, 1)

    def test_expected_uses_gate_weights(self):
        """`expected` changes with gates; `mean_abs` is gate-insensitive."""
        from hprobes.moe import _MoEFeatures, _design_from_features

        def make_artifact(gate0: float, gate1: float):
            n = 2
            feats = [
                {
                    (0, 0): ([0], torch.tensor([[1.0]]), torch.tensor([gate0])),
                    (0, 1): ([0], torch.tensor([[1.0]]), torch.tensor([gate1])),
                }
                for _ in range(n)
            ]
            return _MoEFeatures(
                feats=feats,
                routings=[torch.tensor([[0, 1]]) for _ in range(n)],
                labels=np.array([0, 1]),
                prompts=[f"p{i}" for i in range(n)],
                per_sample=[{} for _ in range(n)],
                capture_meta={
                    "layers": [0],
                    "num_experts": 2,
                    "score": "expected",
                    "per_expert_top_n": 1,
                    "top_k": 1,
                    "min_active": 1,
                },
            )

        art_a = make_artifact(0.9, 0.1)
        art_b = make_artifact(0.1, 0.9)

        _, da = _design_from_features(
            art_a, top_k=1, per_expert_top_n=1, score="expected", min_active=1
        )
        _, db = _design_from_features(
            art_b, top_k=1, per_expert_top_n=1, score="expected", min_active=1
        )
        assert da["feature_index"][0][0] == (0, 0)
        assert db["feature_index"][0][0] == (0, 1)

        _, ma = _design_from_features(
            art_a, top_k=1, per_expert_top_n=1, score="mean_abs", min_active=1
        )
        _, mb = _design_from_features(
            art_b, top_k=1, per_expert_top_n=1, score="mean_abs", min_active=1
        )
        # identical active-row magnitudes: gates do not affect mean_abs
        assert ma["feature_index"][0][0] == mb["feature_index"][0][0] == (0, 0)

    def test_expected_downweights_rarely_routed_experts(self):
        """`expected` scales by active fraction and gate; here gates are equal."""
        from hprobes.moe import _MoEFeatures, _design_from_features

        # expert 0 active in all 10 samples, expert 1 active in 1 of 10;
        # both carry identical activation magnitudes -> expected prefers expert 0.
        feats = []
        for i in range(10):
            routed = torch.full((1, 2), 3.0)
            shared = torch.full((1, 2), 3.0)
            d = {(0, 0): ([0], routed, torch.tensor([0.5]))}
            if i == 0:
                d[(0, 1)] = ([0], shared, torch.tensor([0.5]))
            feats.append(d)
        art = _MoEFeatures(
            feats=feats,
            routings=[torch.tensor([[0]]) for _ in range(10)],
            labels=np.array([0, 1] * 5),
            prompts=[f"p{i}" for i in range(10)],
            per_sample=[{} for _ in range(10)],
            capture_meta={
                "layers": [0],
                "num_experts": 2,
                "score": "expected",
                "per_expert_top_n": 1,
                "top_k": 1,
                "min_active": 1,
            },
        )
        _, design = _design_from_features(
            art, top_k=1, per_expert_top_n=1, score="expected", min_active=1
        )
        assert design["feature_index"][0][0] == (0, 0)

    def test_stability_block_contains_named_feature_sets(self):
        from hprobes.moe import fit_moe_probe

        out = fit_moe_probe(
            self._artifact(),
            stability=True,
            stability_runs=3,
            stability_n_jobs=1,
        )
        stability = out["stability"]
        assert stability["n_runs"] == 3
        assert len(stability["per_run_feature_sets"]) == 3
        assert stability["neurons_per_run"] == [len(s) for s in stability["per_run_feature_sets"]]
        assert stability["n_features"] == len(out["feature_names"])
        assert all(
            name.startswith("L")
            for feature_set in stability["per_run_feature_sets"]
            for name in feature_set
        )

    def test_stability_is_deterministic_across_n_jobs(self):
        from hprobes.moe import _moe_design_matrix, _run_moe_stability_check

        art = self._artifact()
        _, names, _ = _moe_design_matrix(art, fusion="concat")
        one = _run_moe_stability_check(art, l1_C=1.0, n_features=len(names), n_runs=3, n_jobs=1)
        two = _run_moe_stability_check(art, l1_C=1.0, n_features=len(names), n_runs=3, n_jobs=2)
        for key in (
            "per_run_feature_sets",
            "neurons_per_run",
            "neurons_consistent_all_runs",
            "jaccard_min",
            "jaccard_max",
            "jaccard_mean",
        ):
            assert one[key] == two[key]

    def test_stability_single_class_guard(self):
        from dataclasses import replace

        from hprobes.moe import _run_moe_stability_check

        art = replace(self._artifact(), labels=np.zeros(60, dtype=int))
        with pytest.raises(ValueError, match="single class"):
            _run_moe_stability_check(art, l1_C=1.0, n_features=16, n_runs=1, n_jobs=1)

    def test_routing_only_stability_uses_routing_names(self):
        from hprobes.moe import fit_moe_probe

        out = fit_moe_probe(
            self._artifact(),
            routing_only=True,
            stability=True,
            stability_runs=2,
            stability_n_jobs=1,
        )
        stability = out["stability"]
        assert out["kind"] == "routing_only"
        assert stability["n_features"] == len(out["feature_names"])
        assert all(
            ":N" not in name
            for feature_set in stability["per_run_feature_sets"]
            for name in feature_set
        )

    def test_moe_diagnostics_l2_correlation_cluster(self):
        from hprobes.moe import _moe_design_matrix, fit_moe_probe

        art = self._artifact()
        _, base_names, _ = _moe_design_matrix(art, fusion="concat")
        out = fit_moe_probe(
            art,
            l1_C=1.0,
            seed=42,
            check_l2=True,
            correlation=True,
            cluster=True,
            stability=True,
            stability_runs=2,
            stability_n_jobs=1,
            solver="auto",
        )
        assert out["cluster"]["n_features_raw"] == len(base_names)
        assert out["cluster"]["n_features_clustered"] == len(base_names)
        assert sum(out["cluster"]["cluster_sizes"]) == len(base_names)
        assert len(out["feature_names"]) == out["cluster"]["n_clusters"]
        assert all(name in set(base_names) for name in out["feature_names"])
        assert out["selected"], "planted signal should select at least one feature"
        assert all(0 <= int(i) < len(out["feature_names"]) for i in out["selected"])
        l2 = out["l2"]
        assert l2["n_l1_neurons"] == len(out["selected"])
        assert 0.0 <= l2["l2_overlap_ratio"] <= 1.0
        assert len(l2["l2_top_indices"]) == len(out["selected"])
        assert len(l2["l2_top_feature_names"]) == len(out["selected"])
        assert all(name in set(base_names) for name in l2["l2_top_feature_names"])
        corr = out["correlation"]
        assert corr["n_neurons"] == len(out["selected"])
        assert len(corr["max_correlations"]) == len(out["selected"])
        assert all(np.isfinite(corr["max_correlations"]))
        stability = out["stability"]
        assert stability["n_features"] == len(out["feature_names"])
        assert len(stability["per_run_feature_sets"]) == 2

    def test_moe_diagnostics_off_by_default(self):
        from hprobes.moe import fit_moe_probe

        out = fit_moe_probe(self._artifact(), l1_C=1.0, seed=42)
        assert "l2" not in out
        assert "correlation" not in out
        assert "cluster" not in out

    def test_moe_cluster_handles_constant_routing_columns(self):
        from dataclasses import replace

        from hprobes.moe import _moe_design_matrix, fit_moe_probe

        art = self._artifact()
        cm = dict(art.capture_meta)
        cm["num_experts"] = 4  # experts 2 and 3 never routed -> constant zero columns
        art4 = replace(art, capture_meta=cm)
        _, base_names, _ = _moe_design_matrix(art4, fusion="concat")
        out = fit_moe_probe(art4, l1_C=1.0, seed=42, check_l2=True, correlation=True, cluster=True)
        assert out["cluster"]["n_features_raw"] == len(base_names)
        assert out["cluster"]["n_features_clustered"] == len(base_names)
        assert sum(out["cluster"]["cluster_sizes"]) == len(base_names)
        assert np.isfinite(out["cluster"]["n_clusters"])
        assert all(name in set(base_names) for name in out["feature_names"])
        assert "l2" in out and "correlation" in out

    def test_moe_cluster_uses_full_design_width(self):
        from hprobes.moe import _select_moe_cluster_representatives

        X = np.zeros((6, 5840), dtype=np.float32)
        reps, info = _select_moe_cluster_representatives(X)
        assert info["n_features_raw"] == 5840
        assert info["n_features_clustered"] == 5840
        assert len(reps) == 5840
        assert int(reps.min()) == 0
        assert int(reps.max()) == 5839
        assert sum(info["cluster_sizes"]) == 5840
        assert np.any(reps % 2 == 1)
        assert np.any(reps >= 4000)

    def test_moe_cluster_safety_cap_uses_uniform_full_range_sampling(self, monkeypatch):
        import hprobes.moe as moe
        from hprobes.moe import _moe_design_matrix, fit_moe_probe

        art = self._artifact()
        _, base_names, _ = _moe_design_matrix(art, fusion="concat")
        monkeypatch.setattr(moe, "_MOE_CLUSTER_MAX_FEATURES", 3)
        out = fit_moe_probe(art, l1_C=1.0, seed=42, cluster=True)
        cl = out["cluster"]
        assert cl["n_features_raw"] == len(base_names) == 6
        assert cl["n_features_clustered"] == 3
        assert sum(cl["cluster_sizes"]) == 3
        assert len(out["feature_names"]) == cl["n_clusters"] <= 3
        assert all(name in set(base_names) for name in out["feature_names"])

    def test_top_k_zero_keeps_all_candidates(self):
        from hprobes.moe import _design_from_features

        art = self._artifact()
        X, design = _design_from_features(
            art, top_k=0, per_expert_top_n=8, score="mean_abs", min_active=1
        )
        assert len(design["feature_index"]) == design["n_candidates"]
        assert X.shape == (60, design["n_candidates"])

    def test_unknown_score_rejected(self):
        from hprobes.moe import _design_from_features

        with pytest.raises(ValueError, match="score must be"):
            _design_from_features(
                self._artifact(), top_k=8, per_expert_top_n=4, score="nope", min_active=1
            )

    def test_write_normalization_divides_by_layer_norm(self):
        """#41.2: features can be normalised by the layer's total FFN write."""
        from hprobes.moe import _MoEFeatures, _design_from_features

        feats = []
        for _ in range(4):
            feats.append({(0, 0): ([0], torch.full((1, 2), 6.0), torch.tensor([1.0]))})
        art = _MoEFeatures(
            feats=feats,
            routings=[torch.tensor([[0]]) for _ in range(4)],
            labels=np.array([0, 1, 0, 1]),
            prompts=[f"p{i}" for i in range(4)],
            per_sample=[{} for _ in range(4)],
            write_norms=[{0: 3.0}, {0: 6.0}, {0: 3.0}, {0: 6.0}],
            capture_meta={
                "layers": [0],
                "num_experts": 1,
                "score": "mean_abs",
                "per_expert_top_n": 2,
                "top_k": 2,
                "min_active": 1,
            },
        )
        X_raw, _ = _design_from_features(
            art, top_k=2, per_expert_top_n=2, score="mean_abs", min_active=1
        )
        X_norm, _ = _design_from_features(
            art,
            top_k=2,
            per_expert_top_n=2,
            score="mean_abs",
            min_active=1,
            normalize_write=True,
        )
        # raw feature value is 6.0 * gate 1.0; normalised divides by the layer norm
        assert float(X_raw[0, 0]) == pytest.approx(6.0)
        assert float(X_norm[0, 0]) == pytest.approx(2.0)  # 6 / 3
        assert float(X_norm[1, 0]) == pytest.approx(1.0)  # 6 / 6

    def test_normalization_off_by_default(self):
        from hprobes.moe import _design_from_features

        art = self._artifact()
        X_default, _ = _design_from_features(
            art, top_k=8, per_expert_top_n=4, score="mean_abs", min_active=1
        )
        X_explicit, _ = _design_from_features(
            art,
            top_k=8,
            per_expert_top_n=4,
            score="mean_abs",
            min_active=1,
            normalize_write=False,
        )
        assert np.array_equal(X_default, X_explicit)

    def test_missing_write_norm_raises_when_normalizing(self):
        """normalize_write=True must fail loud if the hook never fired."""
        from hprobes.moe import _MoEFeatures, _design_from_features

        art = _MoEFeatures(
            feats=[{(0, 0): ([0], torch.ones(1, 2), torch.tensor([1.0]))}],
            routings=[torch.tensor([[0]])],
            labels=np.array([0]),
            prompts=["p0"],
            per_sample=[{}],
            write_norms=[{}],
            capture_meta={
                "layers": [0],
                "num_experts": 1,
                "score": "mean_abs",
                "per_expert_top_n": 2,
                "top_k": 2,
                "min_active": 1,
            },
        )
        # a missing norm is not an error when normalization is off
        _design_from_features(art, top_k=2, per_expert_top_n=2, score="mean_abs", min_active=1)
        # ... but is an error when it is on
        with pytest.raises(RuntimeError, match="no FFN write norm"):
            _design_from_features(
                art,
                top_k=2,
                per_expert_top_n=2,
                score="mean_abs",
                min_active=1,
                normalize_write=True,
            )

    def test_probe_recovers_planted_signal(self):
        from hprobes.moe import fit_moe_probe

        art = self._artifact()
        r = fit_moe_probe(art, l1_C=1.0, seed=0)
        assert r["n_selected"] > 0
        names = [r["feature_names"][j] for j in r["selected"]]
        assert any(n.startswith("L0:E0:") for n in names), names
        assert r["perm_p"] < 0.05

    def test_permutation_null_on_random_labels_is_not_significant(self):
        from hprobes.moe import fit_moe_probe

        art = self._artifact()
        art.labels = np.random.default_rng(1).permutation(art.labels)
        r = fit_moe_probe(art, l1_C=1.0, seed=0)
        assert r["perm_p"] > 0.05

    def test_routing_baseline_shape_and_columns(self):
        from hprobes.moe import fit_moe_probe

        art = self._artifact()
        r = fit_moe_probe(art, routing_only=True, seed=0)
        assert r["n_features"] == 2  # (layer0, expert0), (layer0, expert1)
        assert set(r["feature_names"]) == {"L0:E0", "L0:E1"}
        # routed indicator mirrors the planted routing
        assert r["kind"] == "routing_only"


class TestRoutingAwareIntervention:
    """#41 causal: interventions fire only at tokens where the expert is routed."""

    def setup_method(self):
        torch.manual_seed(0)
        self.experts = _toy_experts(4, 8)
        self.hidden = torch.randn(5, 8)
        # expert 2 routed only to tokens [1, 4]; actor expert 0 on [0, 2, 3]
        self.top_k_index = torch.tensor([[0, 1], [2, 3], [0, 1], [0, 3], [2, 1]])
        w = torch.rand(5, 2)
        self.top_k_weights = w / w.sum(dim=-1, keepdim=True)

    def test_ablation_only_touches_routed_tokens(self):
        base = self.experts(self.hidden, self.top_k_index, self.top_k_weights)

        cap = MoECapture(num_experts=4, layer=0)
        handle = cap.attach(self.experts)
        cap.set_intervention(expert=2, features=list(range(6)), ablate=True)
        ablated = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        handle.remove()

        routed = {1, 4}
        for t in range(5):
            row_close = torch.allclose(ablated[t], base[t], atol=1e-6)
            if t in routed:
                assert not row_close, f"token {t} should change (expert 2 active)"
            else:
                assert row_close, f"token {t} must be untouched (expert 2 inactive)"

    def test_alpha_scaling_direction(self):
        cap = MoECapture(num_experts=4, layer=0)
        handle = cap.attach(self.experts)
        cap.set_intervention(expert=2, features=[0, 1], alpha=0.0)
        scaled = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        handle.remove()
        # alpha=0 equals full ablation of the listed features
        cap2 = MoECapture(num_experts=4, layer=0)
        h2 = cap2.attach(self.experts)
        cap2.set_intervention(expert=2, features=[0, 1, 2, 3, 4, 5], ablate=True)
        ablated = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        h2.remove()
        assert not torch.allclose(scaled, ablated)

    def test_clear_intervention_restores_baseline(self):
        base = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        cap = MoECapture(num_experts=4, layer=0)
        handle = cap.attach(self.experts)
        cap.set_intervention(expert=2, features=[0], ablate=True)
        self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        cap.clear_intervention()
        restored = self.experts(self.hidden, self.top_k_index, self.top_k_weights)
        handle.remove()
        assert torch.equal(restored, base)

    def test_rejects_empty_features(self):
        cap = MoECapture(num_experts=4, layer=0)
        try:
            cap.set_intervention(expert=0, features=[], ablate=True)
        except ValueError as e:
            assert "features" in str(e)
            return
        raise AssertionError("expected ValueError")


class _FakeOffloadHook:
    """Minimal accelerate-style offload hook (contract mirrored from hooks.py)."""

    offload = True

    def __init__(self, weights_map, device):
        self.weights_map = weights_map
        self.execution_device = device
        self.pre_calls = 0
        self.post_calls = 0

    def pre_forward(self, module, *args, **kwargs):
        self.pre_calls += 1
        for name, param in module.named_parameters():
            if param.device.type == "meta":
                setattr(
                    module,
                    name,
                    nn.Parameter(self.weights_map[name].to(self.execution_device)),
                )
        return (
            tuple(a.to(self.execution_device) if torch.is_tensor(a) else a for a in args),
            kwargs,
        )

    def post_forward(self, module, output):
        self.post_calls += 1
        for name, param in list(module.named_parameters()):
            if param.device.type != "meta":
                setattr(
                    module,
                    name,
                    nn.Parameter(torch.empty_like(param, device="meta")),
                )
        return output


class TestOffloadedExperts:
    """#68: meta-device experts must never replay silently or produce NaN."""

    def _inputs(self):
        idx = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
        return torch.randn(5, 8), idx, torch.full(idx.shape, 0.5)

    def test_meta_experts_without_hook_raise(self):
        experts = _toy_experts()
        experts.down_proj = nn.Parameter(torch.empty_like(experts.down_proj, device="meta"))
        with pytest.raises(ValueError, match="offloaded experts"):
            MoECapture(num_experts=4, layer=0).attach(experts)

    def test_meta_experts_with_non_offload_hook_raise(self):
        experts = _toy_experts()

        class _NoOffload:
            offload = False
            weights_map = None
            execution_device = torch.device("cpu")

            def pre_forward(self, module, *args, **kwargs):
                return args, kwargs

            def post_forward(self, module, output):
                return output

        experts.gate_up_proj = nn.Parameter(torch.empty_like(experts.gate_up_proj, device="meta"))
        experts._hf_hook = _NoOffload()
        with pytest.raises(ValueError, match="offloaded experts"):
            MoECapture(num_experts=4, layer=0).attach(experts)

    def test_replay_materializes_and_restores(self):
        torch.manual_seed(0)
        experts = _toy_experts()
        hidden, idx, weights = self._inputs()
        with torch.no_grad():
            baseline = experts(hidden, idx, weights).clone()

        real = {name: param.detach().clone() for name, param in experts.named_parameters()}
        for name in real:
            setattr(experts, name, nn.Parameter(torch.empty_like(real[name], device="meta")))
        hook = _FakeOffloadHook(real, torch.device("cpu"))
        experts._hf_hook = hook

        cap = MoECapture(num_experts=4, layer=0)
        handle = cap.attach(experts)
        try:
            with torch.no_grad():
                out = experts(hidden, idx, weights)
        finally:
            handle.remove()

        assert torch.equal(out, baseline)
        assert hook.pre_calls == 1
        assert hook.post_calls == 1
        assert cap.records
        assert experts.gate_up_proj.device.type == "meta"
        assert experts.down_proj.device.type == "meta"
