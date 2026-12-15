"""Tests for the CETT rows artifact (issue #26)."""

import numpy as np
import pytest
import torch
from torch import nn

from hprobes.rows import CETTRows, fingerprint_model, rows_key


def _toy_rows(n_rows=8, n_feat=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = rng.normal(size=(n_rows, n_feat))
    return CETTRows(
        rows=rows,
        labels=np.arange(n_rows) % 2,
        row_to_sample=list(range(n_rows)),
        prompts=[f"p{i}" for i in range(n_rows)],
        ground_truth=["A"] * n_rows,
        per_sample=[{"is_correct": bool(i % 2)} for i in range(n_rows)],
        samples=[{"question": f"q{i}", "answer": "A"} for i in range(n_rows)],
        welford_n=n_rows,
        welford_mean=rows.mean(axis=0),
        welford_M2=rows.var(axis=0, ddof=1) * (n_rows - 1),
        meta={"layers": [0]},
    )


def test_validate_accepts_consistent_artifact():
    _toy_rows().validate()


def test_validate_rejects_mismatched_labels():
    art = _toy_rows()
    art.labels = art.labels[:-1]
    with pytest.raises(ValueError, match="labels"):
        art.validate()


def test_validate_rejects_mismatched_welford():
    art = _toy_rows()
    art.welford_M2 = art.welford_M2[:-1]
    with pytest.raises(ValueError, match="welford"):
        art.validate()


def test_variance_matches_numpy_sample_variance():
    art = _toy_rows()
    np.testing.assert_allclose(art.variance(), art.rows.var(axis=0, ddof=1), rtol=1e-9)


def test_fingerprint_catches_weight_change():
    m = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    before = fingerprint_model(m, [0, 1])
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    assert fingerprint_model(m, [0, 1]) != before


def test_fingerprint_stable_and_layer_sensitive():
    m = nn.Linear(4, 4)
    assert fingerprint_model(m, [0]) == fingerprint_model(m, [0])
    assert fingerprint_model(m, [0]) != fingerprint_model(m, [1])


def test_fingerprint_handles_bf16_params():
    """Low-precision params (real models) must fingerprint without fp32 copies."""
    m = nn.Linear(8, 4).to(torch.bfloat16)
    a = fingerprint_model(m, [0])
    assert a == fingerprint_model(m, [0])
    with torch.no_grad():
        next(m.parameters()).add_(1.0)
    assert fingerprint_model(m, [0]) != a


def test_fingerprint_skips_meta_parameters():
    """Offloaded (meta) parameters carry no data and must be skipped."""

    class _WithMeta(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.zeros(2, 2))
            self.b = nn.Parameter(torch.empty(2, 2, device="meta"))

        def forward(self, x):
            return x

    m = _WithMeta()
    fp = fingerprint_model(m, [0])
    assert isinstance(fp, str)
    assert fp == fingerprint_model(m, [0])


def test_fingerprint_covers_structure_of_meta_parameters():
    """Offloaded params have no values, but their structure must still hash."""

    class _Model(nn.Module):
        def __init__(self, meta_shape):
            super().__init__()
            self.a = nn.Parameter(torch.zeros(2, 2))
            self.b = nn.Parameter(torch.empty(*meta_shape, device="meta"))

        def forward(self, x):
            return x

    assert fingerprint_model(_Model((3, 3)), [0]) != fingerprint_model(_Model((4, 4)), [0])


def test_rows_key_stable_and_sensitive():
    samples = [{"question": "q", "answer": "A"}]
    cfg = {"layers": [0], "batch_size": 1}
    k = rows_key("fp", samples, cfg)
    assert rows_key("fp", samples, cfg) == k
    assert rows_key("fp2", samples, cfg) != k
    assert rows_key("fp", [{"question": "q2", "answer": "A"}], cfg) != k
    assert rows_key("fp", samples, {"layers": [1], "batch_size": 1}) != k


def test_save_load_round_trip(tmp_path):
    from hprobes.rows import load_rows, save_rows

    art = _toy_rows()
    paths = save_rows(art, str(tmp_path / "rows"))
    assert len(paths) == 2
    back = load_rows(str(tmp_path / "rows"))
    np.testing.assert_array_equal(back.rows, art.rows)
    np.testing.assert_array_equal(back.labels, art.labels)
    assert back.row_to_sample == art.row_to_sample
    assert back.prompts == art.prompts
    assert back.samples == art.samples
    assert back.meta == art.meta
    np.testing.assert_allclose(back.variance(), art.variance(), rtol=1e-9)


def _fit_meta_artifact(meta_overrides=None):
    n = 4
    art = _toy_rows(n_rows=2 * n, n_feat=8)
    art.meta = {
        "mode": "dual-span",
        "layers": [0, 1],
        "layer_dims": {"0": 4, "1": 4},
        "n_features": 8,
        "n_answer_rows": n,
        "config": {},
    }
    if meta_overrides:
        for key, value in meta_overrides.items():
            if value is None:
                art.meta.pop(key, None)
            else:
                art.meta[key] = value
    return art


def test_validate_fit_metadata_accepts_consistent_artifact():
    from hprobes.rows import validate_fit_metadata

    validate_fit_metadata(_fit_meta_artifact())


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"layers": None}, "missing layers"),
        ({"mode": "weird"}, "unsupported artifact mode"),
        ({"n_features": 7}, "n_features"),
        ({"layer_dims": {"0": 4}}, "layer_dims|disagree|n_features"),
        ({"n_answer_rows": 3}, "two rows per sample"),
        ({"n_answer_rows": None}, "n_answer_rows"),
    ],
)
def test_validate_fit_metadata_rejects_incompatible(overrides, match):
    from hprobes.rows import validate_fit_metadata

    with pytest.raises(ValueError, match=match):
        validate_fit_metadata(_fit_meta_artifact(overrides))


def test_load_rows_rejects_missing_files(tmp_path):
    from hprobes.rows import load_rows, save_rows

    save_rows(_toy_rows(), str(tmp_path / "rows"))
    (tmp_path / "rows.npz").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        load_rows(str(tmp_path / "rows"))


def test_load_rows_rejects_corrupt_json(tmp_path):
    from hprobes.rows import load_rows, save_rows

    save_rows(_toy_rows(), str(tmp_path / "rows"))
    (tmp_path / "rows.json").write_text("{not json")
    with pytest.raises(ValueError, match="corrupt"):
        load_rows(str(tmp_path / "rows"))


def test_load_rows_rejects_corrupt_npz(tmp_path):
    from hprobes.rows import load_rows, save_rows

    save_rows(_toy_rows(), str(tmp_path / "rows"))
    (tmp_path / "rows.npz").write_bytes(b"not an npz")
    with pytest.raises(ValueError, match="corrupt"):
        load_rows(str(tmp_path / "rows"))
