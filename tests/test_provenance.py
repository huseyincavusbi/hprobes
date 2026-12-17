"""Tests for hprobes.provenance."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hprobes.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    collect_provenance,
    file_sha256,
    merge_provenance,
)


class _Model:
    config = SimpleNamespace(
        _name_or_path="org/model",
        _commit_hash="abc123",
        _attn_implementation="eager",
    )
    _hprobes_quantization = {"method": "nf4", "compute_dtype": "bfloat16"}

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.bfloat16)])


class _Tokenizer:
    _commit_hash = "tok456"


def test_collect_provenance_is_json_serializable_and_has_expected_sections():
    prov = collect_provenance(
        "extract",
        config={"batch_size": 4, "path": Path("/tmp/features")},
        data={"samples": 12, "path": Path("/tmp/data.parquet")},
        parent={"path": "rows.json"},
        command=["hprobes", "--token", "supersecret", "run"],
        include_all_packages=False,
    )

    assert prov["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert prov["role"] == "extract"
    assert prov["created_at"]
    assert prov["command"] == ["hprobes", "--token", "<redacted>", "run"]
    assert set(prov["hprobes"]) == {"version", "git_commit", "git_branch", "git_dirty"}
    assert prov["config"] == {"batch_size": 4, "path": "/tmp/features"}
    assert prov["data"]["samples"] == 12
    assert prov["parent"] == {"path": "rows.json"}
    assert "scikit-learn" in prov["environment"]["packages"]
    assert "numpy" in prov["environment"]["packages"]
    encoded = json.dumps(prov)
    assert "supersecret" not in encoded


def test_file_sha256_hashes_file_and_missing_returns_none(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("hello")
    assert file_sha256(path) == ("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")
    assert file_sha256(tmp_path / "missing.txt") is None


def test_include_all_packages_adds_installed_distributions():
    prov = collect_provenance("fit", include_all_packages=True)
    packages = prov["environment"]["packages"]
    assert "scikit-learn" in packages
    assert "pytest" in packages or "torch" in packages


def test_model_and_tokenizer_metadata_are_resolved():
    prov = collect_provenance(
        "fit",
        model=_Model(),
        tokenizer=_Tokenizer(),
        device="mps",
        include_all_packages=False,
    )
    model = prov["model"]
    assert model["id"] == "org/model"
    assert model["hf_revision"] == "abc123"
    assert model["tokenizer_revision"] == "tok456"
    assert model["dtype"] == "torch.bfloat16"
    assert model["attention_implementation"] == "eager"
    assert model["quantization"] == {"method": "nf4", "compute_dtype": "bfloat16"}
    assert prov["environment"]["device"] == "mps"


def test_explicit_model_overrides_win():
    prov = collect_provenance(
        "fit",
        model=_Model(),
        tokenizer=_Tokenizer(),
        model_id="override/model",
        model_revision="rev2",
        tokenizer_revision="tokrev2",
        dtype="float16",
        attention_implementation="sdpa",
        quantization={"method": "nf4"},
        fingerprint="fp123",
        include_all_packages=False,
    )
    assert prov["model"]["id"] == "override/model"
    assert prov["model"]["hf_revision"] == "rev2"
    assert prov["model"]["tokenizer_revision"] == "tokrev2"
    assert prov["model"]["dtype"] == "float16"
    assert prov["model"]["attention_implementation"] == "sdpa"
    assert prov["model"]["quantization"] == {"method": "nf4"}
    assert prov["model"]["fingerprint"] == "fp123"


@pytest.mark.parametrize(
    ("command", "secret"),
    [
        (["hprobes", "--token=abc"], "abc"),
        (["hprobes", "--password", "hunter2"], "hunter2"),
        (["hprobes", "--api-key", "key123"], "key123"),
        (["hprobes", "--secret=xyz"], "xyz"),
    ],
)
def test_command_secrets_are_redacted(command, secret):
    prov = collect_provenance("run", command=command, include_all_packages=False)
    assert secret not in json.dumps(prov)


def test_merge_provenance_updates_sections_without_mutating_base():
    base = collect_provenance(
        "extract",
        config={"batch_size": 4, "seed": 42},
        data={"samples": 100},
        include_all_packages=False,
    )
    merged = merge_provenance(
        base,
        config={"seed": 7, "max_tokens": 1024},
        data={"dataset": "bioasq"},
        parent={"path": "rows.json"},
        command=["hprobes", "--api-key=secret", "fit"],
        model={"fingerprint": "fp"},
    )
    assert base["config"] == {"batch_size": 4, "seed": 42}
    assert merged["config"] == {"batch_size": 4, "seed": 7, "max_tokens": 1024}
    assert merged["data"] == {"samples": 100, "dataset": "bioasq"}
    assert merged["parent"] == {"path": "rows.json"}
    assert merged["model"]["fingerprint"] == "fp"
    assert "secret" not in json.dumps(merged)
