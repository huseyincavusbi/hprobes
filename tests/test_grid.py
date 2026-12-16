"""Tests for parallel L1 C-grid fitting (issue #84)."""

import numpy as np
import pytest

from hprobes import HProbes
from hprobes.rows import CETTRows


def _artifact(mode="live", n=40, n_features=8, seed=0):
    rng = np.random.default_rng(seed)
    layers = [0, 2]
    layer_dims = {"0": n_features // 2, "2": n_features - n_features // 2}
    labels = np.array([i % 2 for i in range(n)])
    if mode == "live":
        rows = rng.normal(size=(n, n_features)).astype(np.float32)
        rows[:, 5] += labels * 2.5
        rows = np.nan_to_num(rows)
        per_sample = [{"is_correct": bool(label == 0)} for label in labels]
        samples = [
            {"question": f"Q{i}", "options": {"A": "a", "B": "b"}, "answer": "A"} for i in range(n)
        ]
        prompts = [f"p{i}" for i in range(n)]
        row_to_sample = list(range(n))
        row_labels = labels
        meta = {
            "mode": "live",
            "layers": layers,
            "layer_dims": layer_dims,
            "n_features": n_features,
            "config": {"max_tokens": 64},
        }
    else:
        answer_rows = rng.normal(size=(n, n_features)).astype(np.float32)
        answer_rows[:, 5] += labels * 2.5
        other_rows = rng.normal(size=(n, n_features)).astype(np.float32)
        rows = np.concatenate([answer_rows, other_rows], axis=0)
        rows = np.nan_to_num(rows)
        per_sample = [{"is_correct": bool(label == 0)} for label in labels]
        samples = [
            {"question": f"Q{i}", "answer": "A", "response": f"R{i}", "judge": bool(i % 2)}
            for i in range(n)
        ]
        prompts = [f"p{i}" for i in range(n)]
        row_to_sample = list(range(n)) + list(range(n))
        row_labels = np.concatenate([labels, np.zeros(n, dtype=int)])
        meta = {
            "mode": "dual-span",
            "n_answer_rows": n,
            "layers": layers,
            "layer_dims": layer_dims,
            "n_features": n_features,
            "config": {"max_tokens": 64},
        }
    return CETTRows(
        rows=rows,
        labels=row_labels,
        row_to_sample=row_to_sample,
        prompts=prompts,
        ground_truth=["A"] * n,
        per_sample=per_sample,
        samples=samples,
        welford_n=rows.shape[0],
        welford_mean=rows.mean(axis=0),
        welford_M2=rows.var(axis=0, ddof=1) * (rows.shape[0] - 1),
        meta=meta,
    )


class TestLiveGridEquivalence:
    def test_matches_sequential_single_c(self):
        art = _artifact("live")
        seq = HProbes(None, None, l1_C=0.5).fit_on_features(art, options_key="options")
        seq_score = seq.score()
        result = HProbes(None, None).fit_on_features_grid(art, [0.5], n_jobs=1)
        assert len(result) == 1
        probe = result[0]
        assert probe.l1_C == 0.5
        assert probe.h_neurons_ == seq.h_neurons_
        np.testing.assert_allclose(probe._clf.coef_, seq._clf.coef_)
        assert probe.score_results_["auroc"] == pytest.approx(seq_score["auroc"])
        assert probe.score_results_["balanced_accuracy"] == pytest.approx(
            seq_score["balanced_accuracy"]
        )
        summary = result.summary
        assert summary["selected_C"] == 0.5
        assert summary["results"][0]["C"] == 0.5
        assert summary["results"][0]["selected"] is True
        assert result.selected_probe is probe

    def test_n_jobs_one_and_four_identical(self):
        art = _artifact("live")
        one = HProbes(None, None).fit_on_features_grid(art, [0.1, 0.5, 1.0], n_jobs=1)
        four = HProbes(None, None).fit_on_features_grid(art, [0.1, 0.5, 1.0], n_jobs=4)
        assert one.summary["selected_C"] == four.summary["selected_C"]
        for a, b in zip(one, four):
            assert a.l1_C == b.l1_C
            assert a.h_neurons_ == b.h_neurons_
            np.testing.assert_allclose(a._clf.coef_, b._clf.coef_)
            np.testing.assert_allclose(a._clf.intercept_, b._clf.intercept_)
            assert a.score_results_["auroc"] == pytest.approx(b.score_results_["auroc"])
            assert a.score_results_["balanced_accuracy"] == pytest.approx(
                b.score_results_["balanced_accuracy"]
            )
        assert (
            one.summary["peak_memory_estimate_bytes"] < four.summary["peak_memory_estimate_bytes"]
        )

    def test_grid_summary_and_records(self):
        art = _artifact("live")
        result = HProbes(None, None).fit_on_features_grid(art, [0.25, 1.0], n_jobs=1)
        summary = result.summary
        for key in (
            "l1_c_values",
            "selected_C",
            "selected_label",
            "peak_memory_estimate_bytes",
            "results",
        ):
            assert key in summary
        assert [r["C"] for r in summary["results"]] == [0.25, 1.0]
        assert [r["label"] for r in summary["results"]] == ["C0.25", "C1.0"]
        assert sum(r["selected"] for r in summary["results"]) == 1
        for record in summary["results"]:
            for key in (
                "C",
                "auroc",
                "balanced_accuracy",
                "n_h_neurons",
                "layer_distribution",
                "h_neurons",
                "fit_time_s",
                "peak_memory_estimate_bytes",
            ):
                assert key in record

    def test_features_are_not_mutated(self):
        art = _artifact("live")
        before = art.rows.copy()
        art.rows.setflags(write=False)
        result = HProbes(None, None).fit_on_features_grid(art, [0.5, 1.0], n_jobs=2)
        np.testing.assert_array_equal(art.rows, before)
        cache_before = result[0]._X_train_cache.copy()
        result2 = HProbes(None, None).fit_on_features_grid(art, [0.5, 1.0], n_jobs=2)
        np.testing.assert_array_equal(result2[0]._X_train_cache, cache_before)
        np.testing.assert_array_equal(art.rows, before)

    def test_newton_cd_grid_records_solver(self):
        art = _artifact("live")
        result = HProbes(None, None, solver="newton-cd").fit_on_features_grid(art, [0.5], n_jobs=1)
        assert result[0].solver_ == "newton-cd"
        assert result.summary["results"][0]["solver_used"] == "newton-cd"


class TestResponseGridEquivalence:
    def test_matches_sequential_single_c(self):
        art = _artifact("dual-span")
        seq = HProbes(None, None, l1_C=0.5).fit_on_response_features(art)
        seq_score = seq.score()
        result = HProbes(None, None).fit_on_response_features_grid(art, [0.5], n_jobs=1)
        probe = result[0]
        assert probe.h_neurons_ == seq.h_neurons_
        np.testing.assert_allclose(probe._clf.coef_, seq._clf.coef_)
        assert probe.score_results_["auroc"] == pytest.approx(seq_score["auroc"])
        assert len(probe._val_response_samples) == len(art.samples)

    def test_n_jobs_one_and_two_identical(self):
        art = _artifact("dual-span")
        one = HProbes(None, None).fit_on_response_features_grid(art, [0.5, 1.0], n_jobs=1)
        two = HProbes(None, None).fit_on_response_features_grid(art, [0.5, 1.0], n_jobs=2)
        for a, b in zip(one, two):
            assert a.h_neurons_ == b.h_neurons_
            np.testing.assert_allclose(a._clf.coef_, b._clf.coef_)
            assert a.score_results_["auroc"] == pytest.approx(b.score_results_["auroc"])


class TestGridValidation:
    @pytest.mark.parametrize(
        "values",
        [[], [0.0], [-0.5], [float("nan")], [float("inf")], ["bad"], [0.5, 0.5]],
    )
    def test_rejects_invalid_c_values(self, values):
        art = _artifact("live")
        with pytest.raises(ValueError):
            HProbes(None, None).fit_on_features_grid(art, values, n_jobs=1)

    @pytest.mark.parametrize("n_jobs", [0, -2, 1.5, True])
    def test_rejects_invalid_n_jobs(self, n_jobs):
        art = _artifact("live")
        with pytest.raises(ValueError):
            HProbes(None, None).fit_on_features_grid(art, [0.5], n_jobs=n_jobs)

    def test_rejects_wrong_artifact_mode(self):
        art = _artifact("dual-span")
        with pytest.raises(ValueError, match="live-path"):
            HProbes(None, None).fit_on_features_grid(art, [0.5])
        with pytest.raises(ValueError, match="dual-span"):
            HProbes(None, None).fit_on_response_features_grid(_artifact("live"), [0.5])
