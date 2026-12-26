"""Tests for hprobes.probe — HProbes class."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from hprobes import HProbes

# ---------------------------------------------------------------------------
# Minimal mock model + tokenizer
# ---------------------------------------------------------------------------

_H, _I, _V, _L = 8, 16, 128, 4


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(_H, _I, bias=False)
        self.down_proj = nn.Linear(_I, _H, bias=False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.gate(x)))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _MLP()

    def forward(self, x):
        return x + self.mlp(x)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1)

        class _Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([_Block() for _ in range(_L)])

        self.model = _Inner()
        self.lm_head = nn.Linear(_H, _V, bias=True)
        nn.init.normal_(self.lm_head.weight, std=0.2)
        nn.init.normal_(self.lm_head.bias, std=0.2)

    def forward(self, input_ids=None, attention_mask=None, **kw):
        # Use raw token ids as embedding values so different tokens produce different outputs
        x = input_ids.float().unsqueeze(-1).expand(-1, -1, _H)
        for block in self.model.layers:
            x = block(x)

        class _Out:
            pass

        out = _Out()
        out.logits = self.lm_head(x)
        return out

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=1, **kw):
        """Deterministic stub: append the letter 'B' (chr 66) once per row."""
        extra = torch.full((input_ids.shape[0], 1), ord("B"), dtype=torch.long)
        return torch.cat([input_ids, extra], dim=1)


class _SplitModel(_Model):
    """_Model with its blocks distributed across devices."""

    def __init__(self, devices):
        super().__init__()
        self._devices = list(devices)
        for block, device in zip(self.model.layers, self._devices):
            block.to(device)
        self.lm_head.to(self._devices[-1])

    def forward(self, input_ids=None, attention_mask=None, **kw):
        x = input_ids.float().unsqueeze(-1).expand(-1, -1, _H)
        for block, device in zip(self.model.layers, self._devices):
            x = block(x.to(device))
        x = x.to(self.lm_head.weight.device)

        class _Out:
            pass

        out = _Out()
        out.logits = self.lm_head(x)
        return out


class _TokenizerOutput(dict):
    """Dict subclass with .to() so detect_batch() can call tokenizer(...).to(device)."""

    def to(self, device):
        return {k: v.to(device) for k, v in self.items()}


class _Tokenizer:
    """ASCII character-level tokenizer. encode('A') == [65]."""

    chat_template = None
    padding_side = "right"
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None, padding=False):
        if isinstance(text, list):
            all_ids = [[ord(c) for c in t] for t in text]
            if max_length:
                all_ids = [ids[:max_length] for ids in all_ids]
            max_len = max(len(ids) for ids in all_ids)
            padded = [ids + [0] * (max_len - len(ids)) for ids in all_ids]
            masks = [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in all_ids]
            return _TokenizerOutput(
                input_ids=torch.tensor(padded, dtype=torch.long),
                attention_mask=torch.tensor(masks, dtype=torch.long),
            )
        ids = [ord(c) for c in text]
        if max_length:
            ids = ids[:max_length]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return _TokenizerOutput(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))


MODEL = _Model()
TOK = _Tokenizer()

# 20 samples: 10 answer A (index 0), 10 answer B (index 1)
SAMPLES = [
    {"question": f"Q{i}?", "options": ["alpha", "beta", "gamma", "delta"], "answer": i % 2}
    for i in range(20)
]

# Fitted probe shared across tests in this module
_PROBE = HProbes(MODEL, TOK, l1_C=10)
_PROBE.fit(SAMPLES, options_key="options", answer_key="answer")


# ---------------------------------------------------------------------------


class TestParseGroundTruth:
    def test_letter(self):
        assert _PROBE._parse_ground_truth({"a": "B"}, "a") == "B"

    def test_lowercase_normalised(self):
        assert _PROBE._parse_ground_truth({"a": "c"}, "a") == "C"

    def test_numeric_index(self):
        assert _PROBE._parse_ground_truth({"a": 0}, "a") == "A"
        assert _PROBE._parse_ground_truth({"a": 3}, "a") == "D"

    def test_missing_returns_none(self):
        assert _PROBE._parse_ground_truth({}, "answer") is None

    def test_invalid_returns_none(self):
        assert _PROBE._parse_ground_truth({"a": "xyz"}, "a") is None


class TestFindAnswerSpan:
    def _ids(self, text):
        return torch.tensor([ord(c) for c in text])

    def test_found(self):
        assert _PROBE._find_answer_span(self._ids("Hello"), ["l", "l"]) == (2, 4)

    def test_not_found(self):
        assert _PROBE._find_answer_span(self._ids("Hello"), ["X"]) is None

    def test_empty_returns_none(self):
        assert _PROBE._find_answer_span(self._ids("Hello"), []) is None


class TestPredictLetter:
    def test_picks_max_logit(self):
        logits = torch.zeros(_V)
        logits[ord("C")] = 10.0
        assert _PROBE._predict_letter(logits) == "C"

    def test_option_restricted_argmax(self):
        logits = torch.zeros(_V)
        logits[ord("C")] = 10.0
        logits[ord("B")] = 1.0
        assert _PROBE._predict_letter(logits, letters=["A", "B"]) == "B"
        assert _PROBE._predict_letter(logits, letters=["A", "B", "C"]) == "C"


class TestDenseReadoutOptionRestriction:
    class _SpacePrefixedTokenizer(_Tokenizer):
        def encode(self, text, add_special_tokens=False):
            if len(text) == 2 and text.startswith(" "):
                return [70 + ord(text[1]) - ord("A")]
            return [ord(c) for c in text]

    def test_predict_letter_ignores_out_of_option_high_logit(self):
        probe = HProbes(MODEL, self._SpacePrefixedTokenizer())
        probe._letter_ids = probe._get_letter_ids(space_prefixed=True)
        assert probe._letter_ids["A"] == 70
        assert probe._letter_ids["H"] == 77
        logits = torch.zeros(_V)
        logits[probe._letter_ids["H"]] = 100.0
        logits[probe._letter_ids["C"]] = 2.0
        assert probe._predict_letter(logits, letters=["A", "B", "C", "D"]) == "C"
        assert probe._predict_letter(logits) == "H"

    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_extraction_uses_space_prefixed_ids_and_option_letters(self, monkeypatch, batch_size):
        probe = HProbes(
            MODEL,
            self._SpacePrefixedTokenizer(),
            batch_size=batch_size,
            readout="logits",
        )
        calls = []
        original = probe._predict_letter

        def wrapped(logits, letters=None):
            calls.append(letters)
            return original(logits, letters=letters)

        monkeypatch.setattr(probe, "_predict_letter", wrapped)
        art = probe.extract_features(SAMPLES, options_key="options", answer_key="answer")
        assert calls and all(letters == ["A", "B", "C", "D"] for letters in calls)
        assert probe._letter_ids == probe._get_letter_ids(space_prefixed=True)
        assert all(p["predicted"] in "ABCD" for p in art.per_sample)
        for p in art.per_sample:
            assert p["logits_letter"] in "ABCD"
            assert set(p["letter_logits"]) == set("ABCD")
            best = max(p["letter_logits"], key=p["letter_logits"].get)
            assert p["logits_letter"] == best


class TestMoeFullEncoding:
    def test_uses_answer_cue_and_last_token(self, monkeypatch):
        seen = {}

        def fake_tokenize(text):
            seen["text"] = text
            return {"input_ids": torch.zeros(1, 7, dtype=torch.long)}

        monkeypatch.setattr(_PROBE, "_tokenize", fake_tokenize)
        monkeypatch.setattr(_PROBE, "_answer_cue", "\n\nAnswer:", raising=False)
        _, pos = _PROBE._moe_full_encoding("Q?\nA. x")
        assert seen["text"].endswith("\n\nAnswer:")
        assert pos == 6


class TestMoeLetterIds:
    def test_space_prefixed_letters_use_leading_space(self):
        calls = []

        class _Enc:
            def encode(self, text, add_special_tokens=False):
                calls.append(text)
                return [32, ord(text[-1])]

        probe = HProbes(_PROBE.model, _Enc())
        ids = probe._get_letter_ids(space_prefixed=True)
        assert calls and all(t.startswith(" ") for t in calls)
        assert ids["A"] == ord("A")
        assert ids["D"] == ord("D")

    def test_bare_ids_unchanged_by_default(self):
        ids = _PROBE._get_letter_ids()
        assert ids["A"] == ord("A")
        assert ids["D"] == ord("D")


class TestOptionLetters:
    def test_dict_options(self):
        assert HProbes._option_letters({"options": {"A": "x", "B": "y"}}, "options") == ["A", "B"]

    def test_list_options(self):
        assert HProbes._option_letters({"options": ["x", "y", "z"]}, "options") == ["A", "B", "C"]

    def test_missing_options(self):
        assert HProbes._option_letters({}, "options") is None


class TestWelfordUpdate:
    def test_mean_converges(self):
        p = HProbes(MODEL, TOK)
        p._welford_n = 0
        p._welford_mean = np.zeros(8, dtype=np.float64)
        p._welford_M2 = np.zeros(8, dtype=np.float64)
        rng = np.random.RandomState(0)
        data = [rng.randn(8).astype(np.float32) for _ in range(100)]
        for v in data:
            p._welford_update(v)
        assert np.allclose(p._welford_mean, np.stack(data).mean(0), atol=1e-4)


class TestNotFittedErrors:
    def test_score_raises(self):
        with pytest.raises(RuntimeError):
            HProbes(MODEL, TOK).score()

    def test_causal_validate_raises(self):
        with pytest.raises(RuntimeError):
            HProbes(MODEL, TOK).causal_validate()


class TestFitAndScore:
    def test_fitted_attributes(self):
        assert _PROBE.is_fitted_
        assert 0.0 <= _PROBE.accuracy_ <= 1.0
        assert _PROBE.n_neurons_ == len(_PROBE.h_neurons_)
        assert all(isinstance(t, tuple) and len(t) == 2 for t in _PROBE.h_neurons_)

    def test_score_keys_and_range(self):
        result = _PROBE.score()
        assert "auroc" in result and "balanced_accuracy" in result and "auroc_gap" in result
        assert 0.0 <= result["balanced_accuracy"] <= 1.0

    def test_causal_validate_range(self):
        result = _PROBE.causal_validate(alphas=[0.0, 1.0])
        # Empty dict is valid when no H-Neurons were found
        assert all(0.0 <= v <= 1.0 for v in result.values())

    def test_contrastive_mode(self):
        p = HProbes(MODEL, TOK, l1_C=0.5)
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert p.is_fitted_

    def test_mmlu_list_options(self):
        samples = [
            {"question": f"Q{i}?", "choices": ["a", "b", "c", "d"], "answer": i % 2}
            for i in range(20)
        ]
        p = HProbes(MODEL, TOK, l1_C=0.5)
        p.fit(samples, options_key="choices", answer_key="answer")
        assert p.is_fitted_

    def test_fit_from_responses(self):
        samples = [
            {
                "question": f"Describe {i}.",
                "response": f"The answer is X{i}.",
                "answer_tokens": ["X"],
                "judge": i % 2 == 0,
            }
            for i in range(20)
        ]
        p = HProbes(MODEL, TOK, l1_C=0.5)
        p.fit_from_responses(samples)
        assert p.is_fitted_


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires a CPU/MPS split")
class TestMultiDeviceFit:
    def test_fit_with_split_model(self):
        model = _SplitModel(["cpu", "mps", "mps", "mps"])
        probe = HProbes(model, TOK, l1_C=10, readout="logits")
        probe.fit(SAMPLES, options_key="options", answer_key="answer")
        assert probe.is_fitted_
        assert 0.0 <= probe.accuracy_ <= 1.0


class TestSaveLoadTransfer:
    def test_save_creates_json_and_pkl(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.score()
            saved = _PROBE.save(base)
            assert Path(base).with_suffix(".json").exists()
            assert Path(base).with_suffix(".safetensors").exists()
            assert saved == Path(base).with_suffix(".json")

    def test_load_restores_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.save(base)
            loaded = HProbes.load(base, MODEL, TOK)
            assert loaded.is_fitted_
            assert loaded.n_neurons_ == _PROBE.n_neurons_
            assert loaded.h_neurons_ == _PROBE.h_neurons_

    def test_legacy_clustered_probe_loads_and_scores(self, tmp_path):
        p = HProbes(MODEL, TOK, l1_C=10)
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        p.score()
        base = str(tmp_path / "legacy_clustered_probe")
        p.save(base)
        json_path = Path(base + ".json")
        data = json.loads(json_path.read_text())
        data["config"]["cluster"] = True
        data["cluster"] = {
            "n_features_raw": p._n_features,
            "n_features_clustered": min(2000, p._n_features),
            "n_clusters": p._n_features,
            "cluster_sizes": [1] * p._n_features,
            "correlation_threshold": 0.3,
            "method": "cluster",
        }
        json_path.write_text(json.dumps(data))

        loaded = HProbes.load(base, MODEL, TOK)
        assert loaded.is_fitted_
        assert loaded.h_neurons_ == p.h_neurons_
        assert not hasattr(loaded, "cluster")
        result = loaded.score_on(SAMPLES, options_key="options", answer_key="answer")
        assert "auroc" in result
        assert "balanced_accuracy" in result

    def test_load_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            HProbes.load("/nonexistent/probe", MODEL, TOK)

    def test_score_on_returns_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.save(base)
            loaded = HProbes.load(base, MODEL, TOK)
            result = loaded.score_on(SAMPLES, options_key="options", answer_key="answer")
            assert "auroc" in result
            assert "balanced_accuracy" in result

    def test_save_handles_non_contiguous_cached_arrays(self):
        from copy import copy

        probe = copy(_PROBE)
        probe._X_train_cache = np.asfortranarray(_PROBE._X_train_cache)
        probe._X_val = np.asfortranarray(_PROBE._X_val)
        assert not probe._X_train_cache.flags["C_CONTIGUOUS"]
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            probe.save(base)
            assert Path(base).with_suffix(".safetensors").exists()
            loaded = HProbes.load(base, MODEL, TOK)
            np.testing.assert_array_equal(loaded._X_train_cache, probe._X_train_cache)
            np.testing.assert_array_equal(loaded._X_val, probe._X_val)


class TestThreshold:
    def test_default_before_score(self):
        p = HProbes(MODEL, TOK, l1_C=0.5)
        assert p.threshold_ == 0.5

    def test_set_after_score(self):
        # _PROBE already had score() called during save/load tests above; call again to be sure
        _PROBE.score()
        assert 0.0 <= _PROBE.threshold_ <= 1.0

    def test_threshold_in_score_results(self):
        result = _PROBE.score()
        assert "threshold" in result
        assert result["threshold"] == _PROBE.threshold_

    def test_threshold_persisted_in_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.score()
            expected = _PROBE.threshold_
            _PROBE.save(base)
            loaded = HProbes.load(base, MODEL, TOK)
            assert loaded.threshold_ == expected


class TestDetect:
    def test_returns_float_in_range(self):
        prompt = "Q0? Options: A) alpha B) beta C) gamma D) delta\n\nAnswer:"
        score = _PROBE.detect(prompt)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_raises_if_not_fitted(self):
        with pytest.raises(RuntimeError):
            HProbes(MODEL, TOK).detect("some prompt")

    def test_with_answer_letter_provided(self):
        prompt = "Q0? Options: A) alpha B) beta\n\nAnswer:"
        score = _PROBE.detect(prompt, answer_letter="A")
        assert 0.0 <= score <= 1.0

    def test_answer_letter_case_normalised(self):
        prompt = "Q0? Options: A) alpha B) beta\n\nAnswer:"
        score_lower = _PROBE.detect(prompt, answer_letter="a")
        score_upper = _PROBE.detect(prompt, answer_letter="A")
        assert abs(score_lower - score_upper) < 1e-6

    def test_invalid_answer_letter_raises(self):
        probe = HProbes(MODEL, TOK, l1_C=0.5)
        probe.fit(SAMPLES, options_key="options", answer_key="answer")
        with pytest.raises(ValueError):
            probe.detect("some prompt", answer_letter="Z")

    def test_non_contrastive_detect(self):
        p = HProbes(MODEL, TOK, l1_C=0.5)
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        score = p.detect("Q0? Options: A) alpha B) beta\n\nAnswer:")
        assert 0.0 <= score <= 1.0


class TestDetectBatch:
    _PROMPT = "Q{i}? Options: A) alpha B) beta C) gamma D) delta\n\nAnswer:"

    def _prompts(self, n=4):
        return [self._PROMPT.format(i=i) for i in range(n)]

    def test_returns_list_of_correct_length(self):
        prompts = self._prompts(4)
        scores = _PROBE.detect_batch(prompts, batch_size=2)
        assert len(scores) == 4

    def test_scores_in_range(self):
        scores = _PROBE.detect_batch(self._prompts(4))
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_raises_if_not_fitted(self):
        with pytest.raises(RuntimeError):
            HProbes(MODEL, TOK).detect_batch(["prompt"])

    def test_with_answer_letters_provided(self):
        prompts = self._prompts(4)
        letters = ["A", "B", "C", "D"]
        scores = _PROBE.detect_batch(prompts, answer_letters=letters, batch_size=2)
        assert len(scores) == 4
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_single_prompt_matches_detect(self):
        prompt = self._prompts(1)[0]
        batch_score = _PROBE.detect_batch([prompt], batch_size=1)[0]
        single_score = _PROBE.detect(prompt)
        # Same forward pass logic — scores should be identical
        assert abs(batch_score - single_score) < 1e-5

    def test_non_contrastive_batch(self):
        p = HProbes(MODEL, TOK, l1_C=0.5)
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        scores = p.detect_batch(self._prompts(4), batch_size=2)
        assert len(scores) == 4
        assert all(0.0 <= s <= 1.0 for s in scores)


class TestConsistencyFilter:
    def test_default_n_consistency_is_1(self):
        assert HProbes(MODEL, TOK).n_consistency == 1

    def test_fit_with_n_consistency(self):
        p = HProbes(MODEL, TOK, l1_C=0.5, n_consistency=3)
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert p.is_fitted_

    def test_n_consistency_persisted_in_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            p = HProbes(MODEL, TOK, l1_C=0.5, n_consistency=5)
            p.fit(SAMPLES, options_key="options", answer_key="answer")
            p.save(base)
            loaded = HProbes.load(base, MODEL, TOK)
            assert loaded.n_consistency == 5


class TestCompareWith:
    def test_compare_with_returns_dict(self):
        p1 = HProbes(MODEL, TOK, l1_C=0.5)
        p1.fit(SAMPLES, options_key="options", answer_key="answer")
        p2 = HProbes(MODEL, TOK, l1_C=1.0)
        p2.fit(SAMPLES, options_key="options", answer_key="answer")

        result = p1.compare_with(p2)
        assert isinstance(result, dict)
        assert "jaccard_similarity" in result
        assert "n_shared" in result
        assert "n_union" in result
        assert "n_only_self" in result
        assert "n_only_other" in result
        assert "shared_neurons" in result

    def test_jaccard_similarity_in_range(self):
        p1 = HProbes(MODEL, TOK, l1_C=0.5)
        p1.fit(SAMPLES, options_key="options", answer_key="answer")
        p2 = HProbes(MODEL, TOK, l1_C=1.0)
        p2.fit(SAMPLES, options_key="options", answer_key="answer")

        result = p1.compare_with(p2)
        assert 0.0 <= result["jaccard_similarity"] <= 1.0

    def test_identical_probes_have_jaccard_one(self):
        p1 = HProbes(MODEL, TOK, l1_C=0.5)
        p1.fit(SAMPLES, options_key="options", answer_key="answer")

        result = p1.compare_with(p1)
        # If no neurons found, jaccard is 0/0 = 0.0 by convention
        # If neurons found, comparing with self should give 1.0
        if p1.n_neurons_ > 0:
            assert result["jaccard_similarity"] == 1.0
            assert result["n_shared"] == p1.n_neurons_
            assert result["n_only_self"] == 0
            assert result["n_only_other"] == 0
        else:
            assert result["jaccard_similarity"] == 0.0

    def test_compare_with_unfitted_raises(self):
        p1 = HProbes(MODEL, TOK, l1_C=0.5)
        p1.fit(SAMPLES, options_key="options", answer_key="answer")
        p2 = HProbes(MODEL, TOK, l1_C=1.0)

        with pytest.raises(RuntimeError, match="must be fitted"):
            p1.compare_with(p2)

    def test_shared_neurons_are_tuples(self):
        p1 = HProbes(MODEL, TOK, l1_C=0.5)
        p1.fit(SAMPLES, options_key="options", answer_key="answer")
        p2 = HProbes(MODEL, TOK, l1_C=1.0)
        p2.fit(SAMPLES, options_key="options", answer_key="answer")

        result = p1.compare_with(p2)
        if result["shared_neurons"]:
            assert all(isinstance(n, list) and len(n) == 2 for n in result["shared_neurons"])


class TestHeterogeneousDims:
    def _probe_with_dims(self, dims):
        probe = HProbes.__new__(HProbes)
        probe._layers = list(dims)
        probe._col_norms = {layer: torch.zeros(dim) for layer, dim in dims.items()}
        probe._set_feature_layout()
        return probe

    def test_set_feature_layout_heterogeneous(self):
        probe = self._probe_with_dims({0: 64, 1: 64, 2: 128, 3: 128})

        assert probe._layer_dims == {0: 64, 1: 64, 2: 128, 3: 128}
        assert probe._n_features == 384
        assert probe._intermediate_dim == 64
        assert probe._layer_offsets == {0: 0, 1: 64, 2: 128, 3: 256}

    def test_flat_to_layer_neuron_heterogeneous(self):
        probe = self._probe_with_dims({0: 64, 1: 64, 2: 128, 3: 128})

        assert probe._flat_to_layer_neuron(0) == (0, 0)
        assert probe._flat_to_layer_neuron(63) == (0, 63)
        assert probe._flat_to_layer_neuron(64) == (1, 0)
        assert probe._flat_to_layer_neuron(128) == (2, 0)
        assert probe._flat_to_layer_neuron(200) == (2, 72)
        assert probe._flat_to_layer_neuron(383) == (3, 127)
        assert probe._flat_to_layer_neuron(384) is None

    def test_flat_to_layer_neuron_uniform_matches_division(self):
        probe = self._probe_with_dims({0: 64, 1: 64, 2: 64, 3: 64})

        for flat in range(256):
            assert probe._flat_to_layer_neuron(flat) == (flat // 64, flat % 64)


class TestBatchedFit:
    def test_batched_fit_populates_val_samples(self):
        probe = HProbes(MODEL, TOK, l1_C=10, batch_size=2, readout="logits")
        probe.fit(SAMPLES, options_key="options", answer_key="answer")

        assert probe.is_fitted_
        assert len(probe._val_samples) == len(probe._val_prompts)
        assert len(probe._val_samples) > 0


class TestSaveMetadata:
    def test_save_includes_metadata_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.save(base)

            json_path = Path(base).with_suffix(".json")
            data = json.loads(json_path.read_text())

            assert "metadata" in data
            assert "model_name" in data["metadata"]
            assert "n_layers" in data["metadata"]
            assert "intermediate_dim" in data["metadata"]
            assert "total_features" in data["metadata"]

    def test_metadata_values_are_correct(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.save(base)

            json_path = Path(base).with_suffix(".json")
            data = json.loads(json_path.read_text())

            assert data["metadata"]["n_layers"] == len(_PROBE._layers)
            assert data["metadata"]["intermediate_dim"] == _PROBE._intermediate_dim
            assert data["metadata"]["total_features"] == _PROBE._n_features

    def test_save_includes_layer_dims(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.save(base)

            json_path = Path(base).with_suffix(".json")
            data = json.loads(json_path.read_text())

            expected = {str(k): v for k, v in _PROBE._layer_dims.items()}
            assert data["metadata"]["layer_dims"] == expected
            assert data["config"]["layer_dims"] == expected

    def test_model_name_extracted_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.save(base)

            json_path = Path(base).with_suffix(".json")
            data = json.loads(json_path.read_text())

            # Metadata field should exist (model_name can be None for mock models)
            assert "model_name" in data["metadata"]


class TestLabelFn:
    """Test custom label_fn for control probes."""

    def test_answer_letter_control(self):
        """Test control probe that predicts answer letter A vs not-A."""
        probe = HProbes(MODEL, TOK, batch_size=1, l1_C=0.5)

        # Label function: 1 if predicted answer is "A", 0 otherwise
        # Note: This test verifies the label_fn parameter works, even if
        # the mock model happens to predict all the same letter
        try:
            probe.fit(
                SAMPLES,
                options_key="options",
                answer_key="answer",
                label_fn=lambda pred, gt, sample: 1 if pred == "A" else 0,
            )
            assert probe.is_fitted_
            assert probe.n_neurons_ >= 0
        except ValueError as e:
            # If all predictions are the same letter, sklearn will raise ValueError
            # Python 3.10: "only one class"
            # Python 3.11+: "multiclass classification"
            error_msg = str(e).lower()
            if "only one class" in error_msg or "multiclass" in error_msg:
                pytest.skip(
                    "Mock model produces uniform predictions, cannot train binary classifier"
                )
            raise

    def test_domain_control(self):
        """Test control probe that predicts domain/subject."""
        # Add subject field to samples
        samples_with_subject = [
            {**s, "subject": "Anatomy" if i % 2 == 0 else "Physiology"}
            for i, s in enumerate(SAMPLES)
        ]

        probe = HProbes(MODEL, TOK, batch_size=1, l1_C=0.5)

        # Label function: 1 if subject is Anatomy, 0 otherwise
        probe.fit(
            samples_with_subject,
            options_key="options",
            answer_key="answer",
            label_fn=lambda pred, gt, sample: 1 if sample.get("subject") == "Anatomy" else 0,
        )

        assert probe.is_fitted_
        assert probe.n_neurons_ >= 0

    def test_default_behavior_unchanged(self):
        """Test that default behavior (no label_fn) still works as hallucination probe."""
        probe_default = HProbes(MODEL, TOK, batch_size=1, l1_C=0.5)
        probe_default.fit(SAMPLES, options_key="options", answer_key="answer")

        probe_explicit = HProbes(MODEL, TOK, batch_size=1, l1_C=0.5)
        probe_explicit.fit(
            SAMPLES,
            options_key="options",
            answer_key="answer",
            label_fn=lambda pred, gt, sample: 1 if pred != gt else 0,
        )

        # Both should identify the same neurons (hallucination labeling)
        assert probe_default.n_neurons_ == probe_explicit.n_neurons_
        assert probe_default.h_neurons_ == probe_explicit.h_neurons_

    def test_inverted_labeling(self):
        """Test inverted labeling: correct=1, incorrect=0."""
        probe = HProbes(MODEL, TOK, batch_size=1, l1_C=0.5)

        # Inverted: 1 if correct, 0 if incorrect
        probe.fit(
            SAMPLES,
            options_key="options",
            answer_key="answer",
            label_fn=lambda pred, gt, sample: 1 if pred == gt else 0,
        )

        assert probe.is_fitted_
        # Should still find neurons, but they encode correctness instead of hallucination
        assert probe.n_neurons_ >= 0


class TestMemoryGuard:
    def test_estimate_scales_with_rows(self):
        from hprobes.probe import _estimate_peak_fit_bytes

        base = _estimate_peak_fit_bytes(100, 1000, 1)
        assert _estimate_peak_fit_bytes(200, 1000, 1) == 2 * base

    def test_estimate_increases_with_fits(self):
        from hprobes.probe import _estimate_peak_fit_bytes

        assert _estimate_peak_fit_bytes(100, 1000, 5) > _estimate_peak_fit_bytes(100, 1000, 1)

    def test_stability_raises_estimate(self, monkeypatch):
        from hprobes import probe

        monkeypatch.setattr(probe, "_available_ram_bytes", lambda: 10**18)  # never warn
        assert probe._warn_if_memory_heavy(
            1000, 1000, stability=True
        ) > probe._warn_if_memory_heavy(1000, 1000, stability=False)

    def test_warns_when_peak_exceeds_available(self, monkeypatch):
        from hprobes import probe

        monkeypatch.setattr(probe, "_available_ram_bytes", lambda: 1_000_000)  # 1 MB
        with pytest.warns(UserWarning):
            probe._warn_if_memory_heavy(1000, 348160, stability=True)

    def test_no_warn_when_ram_is_plentiful(self, monkeypatch):
        import warnings as _w

        from hprobes import probe

        monkeypatch.setattr(probe, "_available_ram_bytes", lambda: 10**15)
        with _w.catch_warnings():
            _w.simplefilter("error")
            probe._warn_if_memory_heavy(1000, 348160, stability=True)

    def test_strict_raises(self, monkeypatch):
        from hprobes import probe

        monkeypatch.setattr(probe, "_available_ram_bytes", lambda: 1_000_000)
        with pytest.raises(MemoryError):
            probe._warn_if_memory_heavy(1000, 348160, stability=True, strict=True)

    def test_default_top_k_is_all_features(self):
        assert HProbes(MODEL, TOK).top_k == 0


# ---------------------------------------------------------------------------
# Auto top-k resolution
# ---------------------------------------------------------------------------


class TestAutoTopK:
    _F = 348_160
    _NV = 978
    _NR = int(0.8 * 978)
    _CETT = 4 * 978 * 348_160

    def _resolve(self, avail, n_fits=1, **kw):
        from hprobes.probe import _resolve_auto_top_k

        return _resolve_auto_top_k(
            n_valid=self._NV,
            n_rows=self._NR,
            n_features=self._F,
            n_fits=n_fits,
            cett_bytes=self._CETT,
            available_bytes=avail,
            **kw,
        )

    def test_high_ram_resolves_to_all_features(self):
        k, reason = self._resolve(40e9)
        assert k == 0  # 0 == all features
        assert reason["capped_all_features"] is True
        assert reason["top_k_resolved"] == 0

    def test_mid_ram_resolves_partial(self):
        from hprobes.probe import (
            _DEFAULT_AUTO_OVERHEAD_BYTES,
            _DEFAULT_AUTO_SAFETY,
            _FIT_PEAK_CALIBRATION,
        )

        k, reason = self._resolve(4.22e9)
        expected = int(
            (_DEFAULT_AUTO_SAFETY * 4.22e9 - self._CETT - _DEFAULT_AUTO_OVERHEAD_BYTES)
            // (_FIT_PEAK_CALIBRATION * 8 * self._NR * 2)
        )
        assert k == expected
        assert 0 < k < self._F
        assert reason["capped_all_features"] is False
        assert reason["top_k_resolved"] == k

    def test_n_fits_shrinks_k(self):
        k1, _ = self._resolve(4.22e9, n_fits=1)
        k6, _ = self._resolve(4.22e9, n_fits=6)
        assert k6 < k1
        # per-feature cost scales as (1 + n_fits): 2 -> 7
        assert abs(k1 / k6 - 7 / 2) < 0.01

    def test_calibration_factor_reduces_k(self):
        """The measured liblinear correction must make k more conservative."""
        from hprobes.probe import _FIT_PEAK_CALIBRATION

        k, _ = self._resolve(4.22e9)
        uncorrected = int(k * _FIT_PEAK_CALIBRATION)
        assert _FIT_PEAK_CALIBRATION > 1.5  # documented as ~2.18x measured
        assert k < uncorrected / 1.5

    def test_insufficient_ram_raises_with_hint(self):
        with pytest.raises(MemoryError, match="top_k cannot help"):
            self._resolve(2e9)

    def test_max_sample_hint_is_plausible(self):
        """The remediation hint must divide by per-sample CETT bytes (bytes/element x F)."""
        from hprobes.probe import _DEFAULT_AUTO_OVERHEAD_BYTES, _resolve_auto_top_k

        n_features = 400_000
        n_valid = 200
        expected = int((0.6 * 1.1e9 - _DEFAULT_AUTO_OVERHEAD_BYTES) // (4 * n_features))
        with pytest.raises(MemoryError) as exc:
            _resolve_auto_top_k(
                n_valid=n_valid,
                n_rows=160,
                n_features=n_features,
                n_fits=1,
                cett_bytes=4 * n_valid * n_features,
                cett_bytes_per_sample=4 * n_features,
                safety=0.6,
                available_bytes=1.1e9,
            )
        assert f"<= {expected:,}" in str(exc.value)
        assert 0 < expected < 1_000_000  # sanity: a plausible sample count

    def test_tiny_safety_suggests_increasing_safety(self):
        with pytest.raises(MemoryError, match="increase --auto-safety"):
            self._resolve(3e9, safety=0.01)

    def test_unmeasurable_ram_raises(self, monkeypatch):
        from hprobes import probe

        monkeypatch.setattr(probe, "_available_ram_bytes", lambda: None)
        with pytest.raises(MemoryError, match="cannot measure"):
            probe._resolve_auto_top_k(n_valid=10, n_rows=8, n_features=100, n_fits=1, cett_bytes=0)

    def test_ram_probe_returns_positive_or_none(self):
        from hprobes.probe import _available_ram_bytes

        value = _available_ram_bytes()
        assert value is None or value > 0

    def test_auto_top_k_accepted_by_init(self):
        probe = HProbes(MODEL, TOK, top_k="auto")
        assert probe._top_k_auto is True
        assert probe.top_k == 0

    def test_explicit_top_k_unchanged(self):
        probe = HProbes(MODEL, TOK, top_k=5000)
        assert probe._top_k_auto is False
        assert probe.top_k == 5000


# ---------------------------------------------------------------------------
# Predictions sidecar
# ---------------------------------------------------------------------------


class TestPredictionsSidecar:
    def test_sidecar_written_with_expected_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            _PROBE.save(base)
            sidecar = Path(base).with_suffix(".predictions.jsonl")
            assert sidecar.exists()
            rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
            assert len(rows) == len(_PROBE._predictions_)
            for row in rows[:5]:
                assert {
                    "index",
                    "prompt",
                    "predicted",
                    "ground_truth",
                    "is_correct",
                    "letter_logits",
                } <= set(row)
                assert row["predicted"] in "ABCD"
                assert set(row["letter_logits"]) <= set("ABCD")
            doc = json.loads(Path(base).with_suffix(".json").read_text())
            assert doc["predictions_file"] == sidecar.name

    def test_list_options_get_letter_logits(self):
        samples = [
            {"question": f"Q{i}?", "choices": ["a", "b", "c", "d"], "answer": i % 2}
            for i in range(20)
        ]
        probe = HProbes(MODEL, TOK, l1_C=0.5)
        probe.fit(samples, options_key="choices", answer_key="answer")
        assert probe._predictions_
        assert all(set(r["letter_logits"]) == set("ABCD") for r in probe._predictions_)

    def test_opt_out_writes_no_sidecar(self):
        probe = HProbes(MODEL, TOK, l1_C=0.5, save_predictions=False)
        probe.fit(SAMPLES, options_key="options", answer_key="answer")
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            probe.save(base)
            assert not Path(base).with_suffix(".predictions.jsonl").exists()
            doc = json.loads(Path(base).with_suffix(".json").read_text())
            assert "predictions_file" not in doc

    def test_open_ended_sidecar_format(self):
        samples = [
            {
                "question": f"Describe {i}.",
                "response": f"The answer is X{i}.",
                "answer_tokens": ["X"],
                "judge": i % 2 == 0,
            }
            for i in range(20)
        ]
        probe = HProbes(MODEL, TOK, l1_C=0.5)
        probe.fit_from_responses(samples)
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            probe.save(base)
            sidecar = Path(base).with_suffix(".predictions.jsonl")
            rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
            assert rows
            assert all(set(r) == {"index", "prompt", "is_correct"} for r in rows)


# ---------------------------------------------------------------------------
# Readout modes
# ---------------------------------------------------------------------------


class TestLetterExtraction:
    def test_leading_letter(self):
        from hprobes.probe import _extract_letter_from_text

        assert _extract_letter_from_text("B", ["A", "B", "C", "D"]) == "B"
        assert _extract_letter_from_text("B. proteins.", ["A", "B", "C", "D"]) == "B"
        assert _extract_letter_from_text("(C)", ["A", "B", "C", "D"]) == "C"

    def test_answer_patterns(self):
        from hprobes.probe import _extract_letter_from_text

        assert _extract_letter_from_text("The answer is D.", ["A", "B", "C", "D"]) == "D"
        assert _extract_letter_from_text("answer: C", ["A", "B", "C", "D"]) == "C"

    def test_option_text_match(self):
        from hprobes.probe import _extract_letter_from_text

        texts = {"A": "alpha", "B": "proteins", "C": "gamma", "D": "delta"}
        assert (
            _extract_letter_from_text("The answer is proteins.", ["A", "B", "C", "D"], texts) == "B"
        )

    def test_none_when_no_valid_letter(self):
        from hprobes.probe import _extract_letter_from_text

        assert _extract_letter_from_text("I don't know", ["A", "B", "C", "D"]) is None
        assert _extract_letter_from_text("The answer is E", ["A", "B", "C", "D"]) is None
        assert _extract_letter_from_text("", ["A", "B"]) is None
        assert _extract_letter_from_text("B", []) is None

    def test_last_standalone_letter_fallback(self):
        from hprobes.probe import _extract_letter_from_text

        assert (
            _extract_letter_from_text("I think B is wrong; probably C", ["A", "B", "C", "D"]) == "C"
        )


class TestReadoutModes:
    def _fit(self, readout):
        probe = HProbes(MODEL, TOK, l1_C=0.5, readout=readout)
        probe.fit(SAMPLES, options_key="options", answer_key="answer")
        return probe

    def test_invalid_readout_raises(self):
        with pytest.raises(ValueError, match="readout"):
            HProbes(MODEL, TOK, readout="bogus")

    def test_logits_mode_records_no_generated(self):
        probe = self._fit("logits")
        assert probe._predictions_
        for row in probe._predictions_:
            assert "generated" not in row
            assert row["predicted"] == row["logits_letter"]
            assert row["is_correct"] == (row["predicted"] == row["ground_truth"])

    def test_generate_mode_primary_is_generated(self):
        probe = self._fit("generate")
        assert probe._predictions_
        for row in probe._predictions_:
            assert row["predicted"] == row["generated_letter"]
            assert row["generated"] is not None
            assert "letter_logits" in row

    def test_both_mode_records_both_readouts(self):
        probe = self._fit("both")
        assert probe._predictions_
        for row in probe._predictions_:
            assert row["predicted"] == row["generated_letter"]
            assert row["logits_letter"] in "ABCD"
            assert row["generated_is_correct"] == (row["generated_letter"] == row["ground_truth"])
            assert row["logits_is_correct"] == (row["logits_letter"] == row["ground_truth"])

    def test_causal_validation_uses_generation_in_both(self):
        probe = self._fit("both")
        probe.h_neurons_ = [(0, 0)]
        probe.n_neurons_ = 1
        cv = probe.causal_validate(alphas=[0.0, 1.0])
        assert set(cv) == {0.0, 1.0}
        assert all(0.0 <= v <= 1.0 for v in cv.values())

    def test_causal_unparseable_generation_counts_incorrect(self):
        probe = self._fit("both")
        probe.h_neurons_ = [(0, 0)]
        probe.n_neurons_ = 1
        probe._extract_generated_letter = lambda text, sample, options_key: None
        cv = probe.causal_validate(alphas=[0.0, 1.0])
        assert all(v == 0.0 for v in cv.values())

    def test_sidecar_includes_generated_in_both(self):
        probe = self._fit("both")
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            probe.save(base)
            sidecar = Path(base).with_suffix(".predictions.jsonl")
            rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
            assert rows
            assert all("generated" in row for row in rows)


class TestExtractRefitEquivalence:
    """Issue #26: split path (extract + refit) reproduces inline fit exactly."""

    def _pair(self):
        a = HProbes(MODEL, TOK, l1_C=10)
        a.fit(SAMPLES, options_key="options", answer_key="answer")
        b = HProbes(MODEL, TOK, l1_C=10)
        art = b.extract_features(SAMPLES, options_key="options", answer_key="answer")
        b.fit_on_features(art, options_key="options")
        return a, b, art

    def test_split_matches_inline_outcomes(self):
        a, b, _ = self._pair()
        assert a.h_neurons_ == b.h_neurons_
        assert a.accuracy_ == pytest.approx(b.accuracy_)
        assert a.n_neurons_ == b.n_neurons_
        np.testing.assert_array_equal(a._top_k_idx, b._top_k_idx)
        np.testing.assert_allclose(a._clf.coef_, b._clf.coef_)
        assert a._predictions_ == b._predictions_

    def test_extraction_records_provenance(self):
        _, _, art = self._pair()
        prov = art.meta["provenance"]
        assert prov["role"] == "extract"
        assert prov["config"]["mode"] == "live"
        assert prov["config"]["layers"] == list(range(_L))
        assert prov["config"]["seed"] == 42
        assert prov["data"]["n_samples"] == len(SAMPLES)
        assert "scikit-learn" in prov["environment"]["packages"]

    def test_top_k_override_only_reselects(self):
        _, b, art = self._pair()
        c = HProbes(MODEL, TOK, l1_C=10)
        c.extract_features(SAMPLES, options_key="options", answer_key="answer")
        c.fit_on_features(art, options_key="options", top_k=50)
        assert len(c._top_k_idx) == 50
        assert c.is_fitted_

    def test_artifact_key_stable_across_extractions(self):
        from hprobes.rows import rows_key

        _, _, art = self._pair()
        b = HProbes(MODEL, TOK, l1_C=10)
        art2 = b.extract_features(SAMPLES, options_key="options", answer_key="answer")
        cfg = dict(art.meta["config"])
        assert rows_key(art.meta["model_fp"], art.samples, cfg) == rows_key(
            art2.meta["model_fp"], art2.samples, cfg
        )

    def test_fit_grid_matches_inline_single_c(self):
        a = HProbes(MODEL, TOK, l1_C=10)
        a.fit(SAMPLES, options_key="options", answer_key="answer")
        result = HProbes(MODEL, TOK).fit_grid(
            SAMPLES,
            [10],
            n_jobs=1,
            options_key="options",
            answer_key="answer",
        )
        assert len(result) == 1
        b = result[0]
        assert b.h_neurons_ == a.h_neurons_
        assert b.accuracy_ == pytest.approx(a.accuracy_)
        assert b.score_results_["auroc"] == pytest.approx(a.score()["auroc"])
        assert result.summary["selected_C"] == 10.0


class TestResponseRefitEquivalence:
    """Issue #26: responses split path reproduces fit_from_responses exactly."""

    SAMPLES = [
        {
            "question": f"Describe {i}.",
            "response": f"The answer is X{i}.",
            "answer_tokens": ["X"],
            "judge": i % 2 == 0,
        }
        for i in range(10)
    ]

    def _pair(self):
        a = HProbes(MODEL, TOK, l1_C=10)
        a.fit_from_responses(self.SAMPLES)
        b = HProbes(MODEL, TOK, l1_C=10)
        art = b.extract_features_from_responses(self.SAMPLES)
        b.fit_on_response_features(art)
        return a, b, art

    def test_split_matches_inline_outcomes(self):
        a, b, art = self._pair()
        assert art.meta["mode"] == "dual-span"
        assert art.meta["n_answer_rows"] == len(art.rows) // 2
        assert art.samples[0]["question"] == "Describe 0."
        assert art.samples[0]["answer_tokens"] == ["X"]
        assert a.h_neurons_ == b.h_neurons_
        assert a.accuracy_ == pytest.approx(b.accuracy_)
        np.testing.assert_array_equal(a._top_k_idx, b._top_k_idx)
        if a._clf is not None:
            np.testing.assert_allclose(a._clf.coef_, b._clf.coef_)
        assert a._predictions_ == b._predictions_

    def test_response_extraction_records_provenance(self):
        _, _, art = self._pair()
        prov = art.meta["provenance"]
        assert prov["role"] == "extract"
        assert prov["config"]["mode"] == "dual-span"
        assert prov["config"]["aggregation"] == "mean"
        assert prov["data"]["n_samples"] == len(self.SAMPLES)
        assert prov["data"]["n_rows"] == len(art.rows)
        assert prov["data"]["n_positive_labels"] == sum(
            0 if s["judge"] else 1 for s in self.SAMPLES
        )
        assert "scikit-learn" in prov["environment"]["packages"]

    def test_cross_mode_refit_rejected(self):
        _, b_live, art_live = TestExtractRefitEquivalence()._pair()
        _, _, art_resp = self._pair()
        with pytest.raises(ValueError, match="dual-span"):
            b_live.fit_on_response_features(art_live)
        c = HProbes(MODEL, TOK, l1_C=10)
        with pytest.raises(ValueError, match="live-path"):
            c.fit_on_features(art_resp)

    def test_fresh_probe_refit_matches(self):
        a, _, art = TestExtractRefitEquivalence()._pair()
        c = HProbes(MODEL, TOK, l1_C=10)
        assert c._n_features == 0
        c.fit_on_features(art, options_key="options")
        assert c.h_neurons_ == a.h_neurons_
        assert c.accuracy_ == pytest.approx(a.accuracy_)
        np.testing.assert_allclose(c._clf.coef_, a._clf.coef_)

    def test_fresh_probe_response_refit_matches(self):
        a, _, art = self._pair()
        c = HProbes(None, None, l1_C=10)
        c.fit_on_response_features(art)
        assert c.h_neurons_ == a.h_neurons_
        assert c.accuracy_ == pytest.approx(a.accuracy_)
        if a._clf is not None:
            np.testing.assert_allclose(c._clf.coef_, a._clf.coef_)
        assert c._predictions_ == a._predictions_

    def test_fit_from_responses_grid_matches_single_c(self):
        a, _, _ = self._pair()
        result = HProbes(MODEL, TOK).fit_from_responses_grid(self.SAMPLES, [10], n_jobs=1)
        b = result[0]
        assert b.h_neurons_ == a.h_neurons_
        assert b.accuracy_ == pytest.approx(a.accuracy_)
        if a._clf is not None:
            np.testing.assert_allclose(b._clf.coef_, a._clf.coef_)
        assert b.score_results_["auroc"] == pytest.approx(a.score()["auroc"])

    def test_save_load_preserves_response_validation_context(self, tmp_path):
        a, _, _ = self._pair()
        a._open_answer = "answer"
        a._answer_key = "answer"
        a._use_chat_template = True
        a.readout_max_new_tokens = 32
        a._causal_max_new_tokens = 40
        base = str(tmp_path / "probe")
        a.save(base)
        loaded = HProbes.load(base, MODEL, TOK)
        assert loaded._val_response_samples
        assert len(loaded._val_response_samples) == len(a._val_response_samples) == 10
        assert loaded._val_prompts == a._val_prompts
        assert len(loaded._val_samples) == len(loaded._val_prompts)
        assert loaded._open_answer == "answer"
        assert loaded._answer_key == "answer"
        assert loaded._use_chat_template is True
        assert loaded.readout_max_new_tokens == 32
        assert loaded._causal_max_new_tokens == 40
        assert loaded._val_response_samples[0]["question"] == "Describe 0."


class TestFitMoERecordIsolation:
    """Regression: fit_moe must not leak capture records across samples (#42).

    Captures are attached once for all samples; without clearing, sample k's
    decision-feature dict inherits stale (layer, expert) rows from samples
    j<k whenever their decision positions coincide (same prompt length).
    """

    def test_records_cleared_between_samples(self, monkeypatch):
        import _fake_moe

        from hprobes.probe import HProbes

        model = _fake_moe._FakeMoEModel()
        tok = TOK
        # Equal-length prompts -> identical decision position index; different
        # token ids -> different routing (routing = f(token id) in the fake).
        samples = [
            {"question": "Q0?", "options": ["aa", "bb"], "answer": 0},
            {"question": "Q1?", "options": ["cc", "dd"], "answer": 1},
        ]

        probe = HProbes(model, tok, readout="logits")
        seen = []
        original = HProbes._moe_decision_features

        def spy(captures, decision_pos):
            snapshot = {cap.layer: len(cap.records) for cap in captures}
            seen.append(snapshot)
            return original(captures, decision_pos)

        monkeypatch.setattr(HProbes, "_moe_decision_features", staticmethod(spy))
        probe.fit_moe(samples, layers=[0], per_expert_top_n=4, top_k=16, min_active=1)

        assert len(seen) == 2
        # Each snapshot must count exactly one forward's records. Without the
        # per-sample clear, snapshot 2 would include forward 1's records too.
        assert seen[0] == seen[1], seen
        assert seen[1][0] <= model.num_experts, seen


# ---------------------------------------------------------------------------
# solver defaults/fallback (#47/#96): auto->newton-cd, liblinear->newton-cd fallback
# ---------------------------------------------------------------------------


class TestSolverFallback:
    def test_units_dense_small_is_size_bound(self):
        from hprobes.probe import _liblinear_units

        X = np.zeros((3, 5), dtype=np.float32)
        assert _liblinear_units(X) == 15  # size bound, no scan needed

    def test_units_sparse_is_nnz(self):
        from scipy import sparse

        from hprobes.probe import _liblinear_units

        X = sparse.csr_matrix(np.eye(4, dtype=np.float32))
        assert _liblinear_units(X) == 4

    def test_resolve_solver_defaults(self):
        from hprobes.probe import _LIBLINEAR_INT32_CEILING, _resolve_solver

        ceil = _LIBLINEAR_INT32_CEILING
        assert _resolve_solver("auto") == "newton-cd"
        assert _resolve_solver("auto", ceil) == "newton-cd"
        assert _resolve_solver("auto", ceil + 1) == "newton-cd"
        assert _resolve_solver("liblinear", ceil + 1) == "liblinear"  # explicit wins
        assert _resolve_solver("saga", 1) == "saga"
        assert _resolve_solver("newton-cd", 1) == "newton-cd"

    def test_fit_logistic_falls_back_on_overflow(self, monkeypatch):
        import hprobes.probe as probe_mod
        from hprobes.probe import _fit_logistic

        calls = []

        class FlakyLR:
            def __init__(self, solver=None, **kw):
                self.solver = solver

            def fit(self, X, y):
                calls.append(self.solver)
                if self.solver == "liblinear":
                    raise OverflowError("value too large to convert to int")

        monkeypatch.setattr(probe_mod, "LogisticRegression", FlakyLR)
        clf, used = _fit_logistic(np.zeros((2, 2)), np.array([0, 1]), "liblinear")
        assert calls == ["liblinear", "newton-cd"]
        assert used == "newton-cd"

    @pytest.mark.parametrize("solver", ["saga", "newton-cd"])
    def test_fit_logistic_propagates_explicit_solver_overflow(self, monkeypatch, solver):
        import hprobes.probe as probe_mod
        from hprobes.probe import _fit_logistic

        class AlwaysOverflow:
            def __init__(self, solver=None, **kw):
                pass

            def fit(self, X, y):
                raise OverflowError("boom")

        monkeypatch.setattr(probe_mod, "LogisticRegression", AlwaysOverflow)
        with pytest.raises(OverflowError):
            _fit_logistic(np.zeros((2, 2)), np.array([0, 1]), solver)

    def test_constructor_validates_solver(self):
        with pytest.raises(ValueError, match="solver must be"):
            HProbes(MODEL, TOK, solver="bogus")

    def test_constructor_accepts_newton_cd(self):
        p = HProbes(MODEL, TOK, solver="newton-cd")
        assert p.solver == "newton-cd"
        assert p.solver_ is None

    def test_default_fit_records_newton_cd(self):
        # existing fixture probe was fit with default settings -> auto uses newton-cd
        assert _PROBE.solver_ == "newton-cd"

    def test_fit_with_saga_forced_works_tiny(self):
        p = HProbes(MODEL, TOK, l1_C=10, solver="saga")
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert p.is_fitted_
        assert p.solver_ == "saga"

    def test_fit_with_newton_cd_forced_works_tiny(self):
        p = HProbes(MODEL, TOK, l1_C=10, solver="newton-cd")
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert p.is_fitted_
        assert p.solver_ == "newton-cd"

    def test_stability_uses_effective_saga_solver(self):
        from test_grid import _artifact

        p = HProbes(
            None,
            None,
            l1_C=1.0,
            solver="saga",
            stability=True,
            stability_n_jobs=1,
        )
        p.fit_on_features(_artifact("live"), options_key="options")
        assert p.solver_ == "saga"
        assert p.n_neurons_ > 0
        stab = p._stability_results_
        assert stab["solver"] == "saga"
        assert stab["solver_used"] == "saga"
        assert stab["solvers_used_per_run"] == ["saga"] * 5

    def test_stability_uses_effective_newton_cd_solver(self):
        from test_grid import _artifact

        p = HProbes(
            None,
            None,
            l1_C=1.0,
            solver="newton-cd",
            stability=True,
            stability_n_jobs=1,
        )
        p.fit_on_features(_artifact("live"), options_key="options")
        assert p.solver_ == "newton-cd"
        assert p.n_neurons_ > 0
        stab = p._stability_results_
        assert stab["solver"] == "newton-cd"
        assert stab["solver_used"] == "newton-cd"
        assert stab["solvers_used_per_run"] == ["newton-cd"] * 5

    def test_stability_propagates_requested_solver(self, monkeypatch):
        import hprobes.probe as probe_mod
        from hprobes.probe import _run_stability_check

        seen = []

        class FakeLR:
            def __init__(self, solver=None, **kw):
                self.solver = solver

            def fit(self, X, y):
                seen.append(self.solver)
                self.coef_ = np.array([[1.0, -0.5, 0.0, 0.25]])

        monkeypatch.setattr(probe_mod, "LogisticRegression", FakeLR)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 4)).astype(np.float32)
        y = (np.arange(20) % 2).astype(int)
        out = _run_stability_check(X, y, 1.0, n_runs=2, base_seed=0, solver="saga", n_jobs=1)
        assert seen == ["saga", "saga"]
        assert out["solver"] == "saga"
        assert out["solver_used"] == "saga"
        assert out["solvers_used_per_run"] == ["saga", "saga"]

    def test_stability_falls_back_on_liblinear_overflow(self, monkeypatch):
        import hprobes.probe as probe_mod
        from hprobes.probe import _run_stability_check

        calls = []

        class FlakyLR:
            def __init__(self, solver=None, **kw):
                self.solver = solver

            def fit(self, X, y):
                calls.append(self.solver)
                if self.solver == "liblinear":
                    raise OverflowError("value too large to convert to int")
                self.coef_ = np.array([[0.5, -0.2, 0.0, 0.0]])

        monkeypatch.setattr(probe_mod, "LogisticRegression", FlakyLR)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 4)).astype(np.float32)
        y = (np.arange(20) % 2).astype(int)
        out = _run_stability_check(X, y, 1.0, n_runs=2, base_seed=0, solver="liblinear", n_jobs=1)
        assert calls == ["liblinear", "newton-cd", "liblinear", "newton-cd"]
        assert out["solver"] == "liblinear"
        assert out["solver_used"] == "newton-cd"
        assert out["solvers_used_per_run"] == ["newton-cd", "newton-cd"]

    def test_auto_resolves_to_newton_cd(self):
        p = HProbes(MODEL, TOK, l1_C=10)  # solver auto
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert p.solver == "auto"
        assert p.solver_ == "newton-cd"

    def test_save_records_solver(self, tmp_path):
        p = HProbes(MODEL, TOK, l1_C=10, solver="saga")
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        json_path = p.save(str(tmp_path / "probe"))
        data = json.loads(Path(json_path).read_text())
        assert data["config"]["solver"] == "saga"
        assert data["config"]["solver_used"] == "saga"

    def test_save_records_fit_provenance(self, tmp_path):
        p = HProbes(MODEL, TOK, l1_C=10, solver="newton-cd")
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        p.model_id = "toy/model"
        p.dataset_name = "toy.parquet"
        p.n_samples_used = len(SAMPLES)
        json_path = p.save(str(tmp_path / "probe"))
        data = json.loads(Path(json_path).read_text())
        prov = data["provenance"]
        assert prov["role"] == "fit"
        assert prov["config"]["solver"] == "newton-cd"
        assert prov["config"]["solver_used"] == "newton-cd"
        assert prov["config"]["l1_C"] == 10
        assert prov["config"]["alpha"] == pytest.approx(0.1)
        assert prov["config"]["l1_ratio"] == 1.0
        assert prov["config"]["max_iter"] == 1000
        assert prov["config"]["tol"] == 1e-4
        assert prov["config"]["seed"] == 42
        assert prov["config"]["validation_split"] == pytest.approx(0.2)
        assert prov["config"]["n_h_neurons"] == p.n_neurons_
        assert prov["config"]["n_iter"]
        assert prov["data"]["model_name"] == "toy/model"
        assert prov["data"]["dataset"] == "toy.parquet"
        assert prov["data"]["n_samples"] == len(SAMPLES)
        assert prov["parent"]["mode"] == "live"
        assert prov["parent"]["n_samples"] == len(SAMPLES)
        assert prov["parent"]["extract_provenance_sha256"]
        assert "scikit-learn" in prov["environment"]["packages"]

    def test_legacy_liblinear_probe_loads_and_scores_when_solver_unavailable(
        self, tmp_path, monkeypatch
    ):
        import hprobes.probe as probe_mod

        p = HProbes(MODEL, TOK, l1_C=10)  # auto -> newton-cd
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert p.solver_ == "newton-cd"
        p.score()
        # Simulate a saved legacy artifact without fitting with the deprecated solver.
        p.solver = "liblinear"
        p.solver_ = "liblinear"
        base = str(tmp_path / "legacy_probe")
        p.save(base)
        monkeypatch.setattr(probe_mod, "_is_solver_available", lambda solver: solver != "liblinear")
        loaded = HProbes.load(base, MODEL, TOK)
        assert loaded.solver_ == "liblinear"
        assert loaded.h_neurons_ == p.h_neurons_
        np.testing.assert_allclose(loaded._clf.coef_, p._clf.coef_)
        result = loaded.score_on(SAMPLES, options_key="options", answer_key="answer")
        assert "auroc" in result
        assert "balanced_accuracy" in result
        assert result["random_baseline_auroc"] is None

    def test_explicit_liblinear_fit_raises_clear_error_when_unavailable(self, monkeypatch):
        import hprobes.probe as probe_mod
        from hprobes.probe import LEGACY_LIBLINEAR_ERROR

        monkeypatch.setattr(probe_mod, "_is_solver_available", lambda solver: solver != "liblinear")
        p = HProbes(MODEL, TOK, l1_C=10, solver="liblinear")
        with pytest.raises(RuntimeError) as exc_info:
            p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert str(exc_info.value) == LEGACY_LIBLINEAR_ERROR
        assert "scikit-learn<1.12" in str(exc_info.value)

    def test_auto_fit_uses_newton_cd_when_liblinear_unavailable(self, monkeypatch):
        import hprobes.probe as probe_mod

        monkeypatch.setattr(probe_mod, "_is_solver_available", lambda solver: solver != "liblinear")
        p = HProbes(MODEL, TOK, l1_C=10)  # auto
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        assert p.solver_ == "newton-cd"

    def test_save_load_newton_cd_probe(self, tmp_path):
        p = HProbes(MODEL, TOK, l1_C=10, solver="newton-cd")
        p.fit(SAMPLES, options_key="options", answer_key="answer")
        base = str(tmp_path / "probe")
        json_path = p.save(base)
        data = json.loads(Path(json_path).read_text())
        assert data["config"]["solver"] == "newton-cd"
        assert data["config"]["solver_used"] == "newton-cd"
        loaded = HProbes.load(base, MODEL, TOK)
        assert loaded.solver == "newton-cd"
        assert loaded.solver_ == "newton-cd"
        assert loaded.h_neurons_ == p.h_neurons_
        np.testing.assert_allclose(loaded._clf.coef_, p._clf.coef_)
        result = loaded.score_on(SAMPLES, options_key="options", answer_key="answer")
        assert "auroc" in result
        assert "balanced_accuracy" in result


class TestMoeWriteNorms:
    """#70: write-norm hooks must index tokens, not the batch dimension."""

    def test_3d_output_flattens_over_batch(self):
        from hprobes.probe import _mlp_write_norms

        x = torch.randn(1, 6, 8)
        norms = _mlp_write_norms(x)
        assert norms.shape == (6,)
        assert torch.allclose(norms, x[0].norm(dim=-1).cpu())
        # regression: decision positions > 0 must index tokens
        assert float(norms[5]) == pytest.approx(float(x[0, 5].norm().cpu()))

    def test_2d_and_tuple_outputs(self):
        from hprobes.probe import _mlp_write_norms

        x = torch.randn(6, 8)
        assert _mlp_write_norms(x).shape == (6,)
        assert _mlp_write_norms((x, None)).shape == (6,)
        assert torch.equal(_mlp_write_norms(x), _mlp_write_norms((x, None)))


class TestStabilityNJobs:
    """Issue #48: bootstrap concurrency is scheduling-only (identical outcomes)."""

    def test_resolver_preserves_legacy_heuristic(self):
        from hprobes.probe import _resolve_stability_jobs

        assert _resolve_stability_jobs(None, 100, 1000, 5) == -1
        # boundary: exactly at cutoff stays parallel, one byte over goes sequential
        n, p = 1024, 262144  # 1024*262144*8 == 2GiB exactly
        assert _resolve_stability_jobs(None, n, p, 5) == -1
        assert _resolve_stability_jobs(None, n + 1, p, 5) == 1

    def test_resolver_int_passthrough_and_auto_budget(self, monkeypatch):
        import hprobes.probe as probe_mod
        from hprobes.probe import _resolve_stability_jobs

        monkeypatch.setattr(probe_mod.os, "cpu_count", lambda: 8)
        assert _resolve_stability_jobs(3, 100, 1000, 5) == 3
        assert _resolve_stability_jobs(-1, 100, 1000, 5) == -1
        # auto: tiny budget -> 1; huge budget -> capped at n_runs
        assert _resolve_stability_jobs("auto", 100, 1000, 5, available_bytes=10**6) == 1
        assert _resolve_stability_jobs("auto", 100, 1000, 5, available_bytes=10**15) == 5
        # None falls back to real available RAM: always within [1, n_runs]
        real = _resolve_stability_jobs("auto", 100, 1000, 5, available_bytes=None)
        assert 1 <= real <= 5
        with pytest.raises(ValueError, match="stability_n_jobs"):
            _resolve_stability_jobs("bogus", 100, 1000, 5)

    def test_auto_applies_calibration_and_cpu_cap(self, monkeypatch):
        import hprobes.probe as probe_mod
        from hprobes.probe import _resolve_stability_jobs

        # 240 x 276480: analytic ~1.06 GB/fit, calibrated (x2.5) ~2.65 GB.
        # 13 GiB * 0.5 safety -> floor(6.98 / 2.65) = 2 jobs.
        monkeypatch.setattr(probe_mod.os, "cpu_count", lambda: 8)
        assert _resolve_stability_jobs("auto", 240, 276480, 5, available_bytes=13 * 1024**3) == 2
        # CPU cap: huge RAM must never exceed available cores.
        monkeypatch.setattr(probe_mod.os, "cpu_count", lambda: 2)
        assert _resolve_stability_jobs("auto", 100, 1000, 5, available_bytes=10**15) == 2

    def test_constructor_validates(self):
        with pytest.raises(ValueError, match="stability_n_jobs"):
            HProbes(MODEL, TOK, stability_n_jobs="bogus")
        assert HProbes(MODEL, TOK).stability_n_jobs is None
        assert HProbes(MODEL, TOK, stability_n_jobs=2).stability_n_jobs == 2
        assert HProbes(MODEL, TOK, stability_n_jobs="auto").stability_n_jobs == "auto"

    def test_determinism_across_job_counts(self):
        from hprobes.probe import _run_stability_check

        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 200))
        y = (rng.random(60) < 0.5).astype(int)
        if y.sum() in (0, 60):
            y[:30] = 1
        one = _run_stability_check(X, y, 1.0, n_runs=3, base_seed=0, n_jobs=1)
        two = _run_stability_check(X, y, 1.0, n_runs=3, base_seed=0, n_jobs=2)
        assert one == two
        assert one["solver"] == "newton-cd"


class TestStabilityThreadingEngine:
    """Issue #48: concurrency must stay deterministic at real fit sizes too.

    The tiny-matrix tests cannot expose BLAS-level reordering (fits finish in
    microseconds); this gate uses a matrix big enough that each fit takes real
    milliseconds-seconds, which is where a bad engine would show drift.
    """

    @pytest.mark.slow
    def test_determinism_at_demo_scale(self):
        from hprobes.probe import _run_stability_check

        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 20000)).astype(np.float32)
        y = (rng.random(300) < 0.5).astype(int)
        one = _run_stability_check(X, y, 1.0, n_runs=3, base_seed=0, n_jobs=1)
        two = _run_stability_check(X, y, 1.0, n_runs=3, base_seed=0, n_jobs=2)
        assert one == two

    def test_determinism_five_jobs(self):
        from hprobes.probe import _run_stability_check

        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 200))
        y = (rng.random(60) < 0.5).astype(int)
        if y.sum() in (0, 60):
            y[:30] = 1
        one = _run_stability_check(X, y, 1.0, n_runs=3, base_seed=0, n_jobs=1)
        five = _run_stability_check(X, y, 1.0, n_runs=3, base_seed=0, n_jobs=5)
        assert one == five
