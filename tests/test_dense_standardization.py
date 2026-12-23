"""Tests for dense feature standardization before L1 fitting."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from hprobes import HProbes
from hprobes.rows import CETTRows


def _artifact(mode="live", n=80, n_features=6, scale=0.005, seed=0, constant_col=False):
    rng = np.random.default_rng(seed)
    labels = np.array([i % 2 for i in range(n)])
    layers = [0, 1]
    layer_dims = {"0": 3, "1": 3}
    if mode == "live":
        rows = rng.normal(size=(n, n_features)).astype(np.float32)
        rows[:, 5] += labels * 3.0
        rows *= scale
        if constant_col:
            rows[:, 0] = 0.0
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
        answer_rows[:, 5] += labels * 3.0
        other_rows = rng.normal(size=(n, n_features)).astype(np.float32)
        rows = np.concatenate([answer_rows, other_rows], axis=0)
        rows *= scale
        if constant_col:
            rows[:, 0] = 0.0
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


class TestDenseStandardization:
    def test_tiny_scale_live_fit_standardizes_and_selects_signal(self):
        art = _artifact("live", n=80, n_features=6, scale=0.005)
        probe = HProbes(None, None, l1_C=1.0, top_k=0, validation_split=0.2, seed=42)
        probe.fit_on_features(art, options_key="options")

        assert probe.n_neurons_ >= 1
        assert (1, 2) in probe.h_neurons_
        assert probe._col_mean is not None and probe._col_std is not None
        assert probe._col_mean.shape == probe._col_std.shape == (probe._X_train_cache.shape[1],)
        assert np.all(probe._col_std > 0)
        np.testing.assert_allclose(probe._X_train_cache.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(probe._X_train_cache.std(axis=0), 1.0, atol=1e-3)

        # Without standardization the same tiny-scale matrix is fully regularized away.
        clf = LogisticRegression(
            solver="newton-cd",
            l1_ratio=1,
            alpha=1.0,
            max_iter=1000,
            random_state=42,
        )
        X_raw = art.rows[:, probe._top_k_idx]
        y_raw = np.asarray(art.labels)
        clf.fit(X_raw, y_raw)
        assert int((clf.coef_[0] > 0).sum()) == 0

    def test_constant_column_is_safe(self):
        art = _artifact("live", n=80, n_features=6, scale=0.005, constant_col=True)
        probe = HProbes(None, None, l1_C=1.0, top_k=0, validation_split=0.2, seed=42)
        probe.fit_on_features(art, options_key="options")

        assert np.all(np.isfinite(probe._col_mean))
        assert np.all(np.isfinite(probe._col_std))
        assert np.all(probe._col_std > 0)
        assert np.all(np.isfinite(probe._X_train_cache))
        assert probe._col_mean[0] == pytest.approx(0.0, abs=1e-8)
        assert probe._col_std[0] == pytest.approx(1.0)
        np.testing.assert_allclose(probe._X_train_cache[:, 0], 0.0, atol=1e-7)

    def test_dual_span_fit_standardizes(self):
        art = _artifact("dual-span", n=80, n_features=6, scale=0.005)
        probe = HProbes(None, None, l1_C=1.0, top_k=0, validation_split=0.2, seed=42)
        probe.fit_on_response_features(art)

        assert probe._col_mean is not None and probe._col_std is not None
        assert probe._col_mean.shape == (probe._X_train_cache.shape[1],)
        assert np.all(probe._col_std > 0)
        assert np.all(np.isfinite(probe._X_train_cache))
        assert np.all(np.isfinite(probe._X_val))
        np.testing.assert_allclose(probe._X_train_cache.mean(axis=0), 0.0, atol=1e-5)

    def test_grid_standardization_matches_sequential(self):
        art = _artifact("live", n=80, n_features=6, scale=0.005)
        seq = HProbes(None, None, l1_C=1.0, top_k=0, validation_split=0.2, seed=42)
        seq.fit_on_features(art, options_key="options")
        grid = HProbes(None, None, top_k=0, validation_split=0.2, seed=42)
        result = grid.fit_on_features_grid(art, [1.0], n_jobs=1, options_key="options")
        probe = result[0]

        np.testing.assert_allclose(probe._col_mean, seq._col_mean)
        np.testing.assert_allclose(probe._col_std, seq._col_std)
        np.testing.assert_allclose(probe._X_train_cache, seq._X_train_cache)
        np.testing.assert_allclose(probe._clf.coef_, seq._clf.coef_)
        assert probe.h_neurons_ == seq.h_neurons_

    def test_cluster_standardization_shapes_match(self):
        art = _artifact("live", n=80, n_features=6, scale=0.005)
        probe = HProbes(None, None, l1_C=1.0, top_k=0, validation_split=0.2, seed=42, cluster=True)
        probe.fit_on_features(art, options_key="options")
        n_cols = probe._X_train_cache.shape[1]
        assert probe._col_mean.shape == (n_cols,)
        assert probe._col_std.shape == (n_cols,)
        assert len(probe._top_k_idx) == n_cols
        assert np.all(probe._col_std > 0)
        assert np.all(np.isfinite(probe._X_train_cache))
        np.testing.assert_allclose(probe._X_train_cache.mean(axis=0), 0.0, atol=1e-5)
        assert probe._cluster_info_ is not None
        assert probe._cluster_info_["n_features_clustered"] == 6

    def test_standardization_persists_through_save_load(self):
        from test_probe import MODEL, TOK

        art = _artifact("live", n=80, n_features=6, scale=0.005)
        probe = HProbes(None, None, l1_C=1.0, top_k=0, validation_split=0.2, seed=42)
        probe.fit_on_features(art, options_key="options")
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "probe")
            probe.save(base)
            loaded = HProbes.load(base, MODEL, TOK)
            np.testing.assert_allclose(loaded._col_mean, probe._col_mean)
            np.testing.assert_allclose(loaded._col_std, probe._col_std)
            np.testing.assert_allclose(loaded._X_train_cache, probe._X_train_cache)
            np.testing.assert_allclose(loaded._X_val, probe._X_val)
            assert loaded.h_neurons_ == probe.h_neurons_
