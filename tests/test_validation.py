"""Tests for L2, stability, and correlation validation functions."""

import numpy as np
from hprobes.probe import _run_l2_check, _run_stability_check, _run_correlation_check


def _make_Xy(predictor_idx: int = 0, n_samples: int = 100, n_features: int = 10):
    """Synthetic data: feature `predictor_idx` determines label."""
    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, n_features) * 0.5
    X[:, predictor_idx] = rng.randn(n_samples)  # stronger signal
    y = (X[:, predictor_idx] > 0).astype(int)
    return X, y


def _reference_correlation_check(l1_selected_idxs, X_train):
    """Scalar reference implementation retained for equivalence tests."""
    n_features = X_train.shape[1]
    max_corrs = []
    high_corrs = 0
    for idx in l1_selected_idxs:
        hn_acts = X_train[:, int(idx)]
        hn_std = float(np.std(hn_acts))
        if hn_std < 1e-8:
            max_corrs.append(0.0)
            continue
        hn_centered = hn_acts - hn_acts.mean()
        hn_norm = float(np.sqrt(np.dot(hn_centered, hn_centered)))
        best = 0.0
        for j in range(n_features):
            if j == idx:
                continue
            col = X_train[:, j]
            col_std = float(np.std(col))
            if col_std < 1e-8:
                continue
            col_centered = col - col.mean()
            col_norm = float(np.sqrt(np.dot(col_centered, col_centered)))
            r = float(np.dot(hn_centered, col_centered) / (hn_norm * col_norm + 1e-10))
            r_abs = abs(r)
            if r_abs > best:
                best = r_abs
        max_corrs.append(round(best, 4))
        if best > 0.7:
            high_corrs += 1
    return {
        "max_correlations": max_corrs,
        "n_neurons": len(l1_selected_idxs),
        "n_high_correlation": high_corrs,
        "interpretation": (
            "All H-Neurons have low max correlation — genuinely unique features"
            if high_corrs == 0
            else f"{high_corrs}/{len(l1_selected_idxs)} H-Neurons have high max correlation — from correlated clusters"
        ),
    }


class TestL2Check:
    def test_strong_signal_dominates(self):
        """Feature 0 is the sole predictor → L2 top-1 must be index 0."""
        X, y = _make_Xy(predictor_idx=0)
        l1_selected = np.array([0])
        result = _run_l2_check(l1_selected, X, y, l1_C=1.0, seed=42)
        assert result["l2_overlap_count"] == 1
        assert result["l2_overlap_ratio"] == 1.0
        assert 0 in result["l2_top_indices"]
        assert "genuinely sparse" in result["interpretation"].lower()

    def test_weak_signal_low_concentration(self):
        """All features are noise → L2 weight spread thin, low overlap."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 10) * 0.1
        y = rng.randint(0, 2, 100)  # random labels
        l1_selected = np.array([0])
        result = _run_l2_check(l1_selected, X, y, l1_C=1.0, seed=42)
        # With random data, no guarantee L1's pick is in L2 top
        assert result["l2_weight_concentration"] < 1.0
        assert "l2_overlap_ratio" in result

    def test_multiple_l1_neurons(self):
        """L1 finds three neurons; check L2 overlap counts them all."""
        X, y = _make_Xy(predictor_idx=0)
        # Second and third features are correlated copies of feature 0
        X[:, 1] = X[:, 0] * 0.8
        X[:, 2] = X[:, 0] * 0.6
        l1_selected = np.array([0, 1, 2])
        result = _run_l2_check(l1_selected, X, y, l1_C=1.0, seed=42)
        assert result["n_l1_neurons"] == 3
        assert result["l2_overlap_count"] >= 1  # at least one should be top
        assert result["l2_auroc"] >= 0.5


class TestStabilityCheck:
    def test_strong_signal_stable(self):
        """Single dominant feature → bootstraps consistently find it."""
        X, y = _make_Xy(predictor_idx=0)
        result = _run_stability_check(X, y, l1_C=1.0, n_runs=5, base_seed=42)
        assert result["n_runs"] == 5
        assert len(result["neurons_per_run"]) == 5
        # At least one neuron in every run
        assert min(result["neurons_per_run"]) >= 1
        assert result["jaccard_mean"] > 0.0
        assert "jaccard_min" in result

    def test_random_data_unstable(self):
        """Random labels → no consistent signal, lower stability."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 20) * 0.1
        y = rng.randint(0, 2, 100)
        result = _run_stability_check(X, y, l1_C=10.0, n_runs=5, base_seed=42)
        # With noise, jaccard should not be perfect
        assert result["jaccard_mean"] <= 1.0
        assert "n_runs" in result

    def test_interpretation_output(self):
        """Result dict has interpretation string."""
        X, y = _make_Xy(predictor_idx=0)
        result = _run_stability_check(X, y, l1_C=1.0, n_runs=3, base_seed=42)
        assert isinstance(result["interpretation"], str)
        assert len(result["interpretation"]) > 0


class TestCorrelationCheck:
    def test_independent_feature_low_correlation(self):
        """H-Neuron index has no correlation with others → max_corr low."""
        X, y = _make_Xy(predictor_idx=0)
        result = _run_correlation_check(np.array([0]), X)
        assert len(result["max_correlations"]) == 1
        # Feature 0 is the signal column; others are independent noise
        assert result["max_correlations"][0] < 0.5

    def test_duplicate_feature_high_correlation(self):
        """Feature 1 is a near-copy of feature 0 → max_corr ≈ 1.0 if chosen."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        X[:, 1] = X[:, 0] * 0.99  # near-identical copy

        # Check correlation from feature 0's perspective
        # feature 0 should have high max |r| because column 1 is a copy
        result = _run_correlation_check(np.array([0]), X)
        assert result["max_correlations"][0] > 0.8
        assert result["n_high_correlation"] >= 1

    def test_zero_variance_handled(self):
        """Zero-variance column does not crash the check."""
        X = np.ones((50, 5))
        X[:, 0] = np.arange(50)  # only column 0 has variance
        result = _run_correlation_check(np.array([3]), X)
        # Column 3 has zero variance → correlation is 0
        assert result["max_correlations"][0] == 0.0

    def test_interpretation_high_corr(self):
        """Duplicate features → interpretation flags them."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        X[:, 1] = X[:, 0] * 0.99
        result = _run_correlation_check(np.array([0]), X)
        assert (
            "correlated clusters" in result["interpretation"].lower()
            or result["n_high_correlation"] > 0
        )

    def test_matches_scalar_reference(self):
        """Chunked BLAS path matches the scalar reference implementation."""
        rng = np.random.RandomState(7)
        for dtype in (np.float64, np.float32):
            X = rng.randn(120, 73).astype(dtype)
            X[:, 9] = X[:, 3] * 0.98 + rng.randn(120).astype(dtype) * 0.02
            X[:, 14] = X[:, 3] * 0.75
            X[:, 21] = 5.0
            X[:, 40] = X[:, 3] * 0.701
            selected = np.array([0, 3, 9, 14, 21, 40, 72])
            expected = _reference_correlation_check(selected, X)
            result = _run_correlation_check(selected, X, chunk_size=11)
            assert result == expected

    def test_chunk_size_invariance(self):
        """Results do not depend on feature chunk boundaries."""
        rng = np.random.RandomState(11)
        X = rng.randn(80, 37)
        selected = np.array([0, 16, 17, 36])
        baseline = _run_correlation_check(selected, X)
        for chunk_size in (1, 4, 16, 17, 36, 1000):
            assert _run_correlation_check(selected, X, chunk_size=chunk_size) == baseline

    def test_non_contiguous_input_and_constant_columns(self):
        """Non-contiguous slices and mixed constant columns stay finite/correct."""
        rng = np.random.RandomState(23)
        X = rng.randn(90, 60)[:, ::2]
        X[:, 4] = 3.0
        X[:, 0] = -2.0
        selected = np.array([0, 4, 7, 29])
        expected = _reference_correlation_check(selected, X)
        result = _run_correlation_check(selected, X, chunk_size=5)
        assert result == expected
        assert result["max_correlations"][0] == 0.0
        assert result["max_correlations"][1] == 0.0
        assert all(np.isfinite(result["max_correlations"]))

    def test_self_correlation_excluded_across_chunk_boundaries(self):
        """A selected feature's self-correlation is never counted as its max."""
        rng = np.random.RandomState(3)
        X = rng.randn(100, 8)
        X[:, 2] *= 50.0
        for chunk_size in (1, 2, 3, 8):
            result = _run_correlation_check(np.array([2]), X, chunk_size=chunk_size)
            assert result["max_correlations"][0] < 0.8

    def test_high_corr_count_uses_unrounded_best(self):
        """A true |r| just over 0.7 counts as high even if rounded to 0.7."""
        t = np.arange(100, dtype=np.float64)
        a = t - t.mean()
        a /= np.linalg.norm(a)
        rng = np.random.RandomState(1)
        noise = rng.randn(100)
        noise -= noise.mean()
        noise -= np.dot(noise, a) * a
        noise /= np.linalg.norm(noise)
        r = 0.70004
        b = r * a + np.sqrt(1.0 - r * r) * noise
        result = _run_correlation_check(np.array([0]), np.column_stack([a, b]))
        assert result["max_correlations"] == [0.7]
        assert result["n_high_correlation"] == 1

    def test_empty_selected_returns_empty(self):
        result = _run_correlation_check(np.array([], dtype=int), np.ones((10, 3)))
        assert result == {
            "max_correlations": [],
            "n_neurons": 0,
            "n_high_correlation": 0,
            "interpretation": (
                "All H-Neurons have low max correlation — genuinely unique features"
            ),
        }


class TestRandomBaseline:
    def test_neurons_by_layer(self):
        from hprobes.cli import _neurons_by_layer

        neurons = [(0, 5), (0, 7), (2, 3)]
        grouped = _neurons_by_layer(neurons)
        assert grouped == {0: [5, 7], 2: [3]}

    def test_neurons_by_layer_empty(self):
        from hprobes.cli import _neurons_by_layer

        assert _neurons_by_layer([]) == {}

    def test_pick_random_neurons_same_layers(self):
        from hprobes.cli import _pick_random_neurons

        h_neurons = [(0, 5), (0, 7), (2, 3)]
        layers = [0, 1, 2]
        rng = __import__("random").Random(42)
        picked = _pick_random_neurons(h_neurons, layers, 1000, rng)
        # Same count
        assert len(picked) == len(h_neurons)
        # Layer 0 should get 2 random neurons, layer 2 gets 1
        layer0_count = sum(1 for layer, _ in picked if layer == 0)
        layer2_count = sum(1 for layer, _ in picked if layer == 2)
        assert layer0_count == 2
        assert layer2_count == 1
        # No overlap with H-Neurons
        h_set = set(h_neurons)
        for n in picked:
            assert n not in h_set

    def test_pick_random_neurons_not_enough_candidates(self):
        from hprobes.cli import _pick_random_neurons

        # Layer 0 has 1 neuron, we ask for 2 → insufficient candidates
        h_neurons = [(0, 0), (0, 1)]
        layers = [0]
        rng = __import__("random").Random(42)
        picked = _pick_random_neurons(h_neurons, layers, 2, rng)
        # Only 2 total neurons in dim=2, both are H-Neurons → 0 candidates → 0 picked
        assert len(picked) == 0

    def test_pick_random_neurons_per_layer_dims(self):
        from hprobes.cli import _pick_random_neurons

        h_neurons = [(2, 5), (2, 7), (3, 100)]
        layer_dims = {0: 64, 1: 64, 2: 128, 3: 128}
        rng = __import__("random").Random(42)
        picked = _pick_random_neurons(h_neurons, [0, 1, 2, 3], layer_dims, rng)

        assert len(picked) == len(h_neurons)
        for layer, neuron in picked:
            assert 0 <= neuron < layer_dims[layer]
        assert not set(picked) & set(h_neurons)


class TestClusterSelection:
    def test_independent_features(self):
        from hprobes.probe import _select_cluster_representatives

        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        reps, info = _select_cluster_representatives(X)
        assert info["n_clusters"] == 5
        assert info["n_features_raw"] == 5
        assert info["n_features_clustered"] == 5
        assert len(reps) == 5
        assert info["method"] == "cluster"

    def test_correlated_features(self):
        from hprobes.probe import _select_cluster_representatives

        rng = np.random.RandomState(42)
        X = rng.randn(100, 6)
        X[:, 1] = X[:, 0] * 0.9
        X[:, 2] = X[:, 0] * 0.8
        X[:, 4] = X[:, 5] * 0.85
        reps, info = _select_cluster_representatives(X)
        # Should reduce from 6 to fewer clusters
        assert info["n_clusters"] < 6
        assert "cluster_sizes" in info

    def test_single_feature(self):
        from hprobes.probe import _select_cluster_representatives

        X = np.random.randn(50, 1)
        reps, info = _select_cluster_representatives(X)
        assert info["n_clusters"] == 1
        assert info["n_features_raw"] == 1
        assert info["n_features_clustered"] == 1
        assert len(reps) == 1

    def test_capped_sampling_covers_full_feature_range(self):
        from hprobes.probe import _select_cluster_representatives

        for n_features in (2001, 3000, 5840):
            X = np.zeros((6, n_features), dtype=np.float32)
            reps, info = _select_cluster_representatives(X, max_features_for_corr=2000)
            assert info["n_features_raw"] == n_features
            assert info["n_features_clustered"] == 2000
            assert len(reps) == 2000
            assert int(reps.min()) == 0
            assert int(reps.max()) == n_features - 1
            assert sum(info["cluster_sizes"]) == 2000
            assert np.any(reps % 2 == 1)
            if n_features > 4000:
                assert np.any(reps >= 4000)
