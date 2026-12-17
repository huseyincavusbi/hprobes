"""Experiment provenance capture for hprobes artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

PROVENANCE_SCHEMA_VERSION = 1

# Core and optional ML dependencies worth recording even when a full package
# snapshot is disabled.
_CORE_PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "accelerate",
    "datasets",
    "pyarrow",
    "bitsandbytes",
    "huggingface-hub",
)

_SECRET_FLAG_PARTS = ("token", "secret", "password", "api_key", "api-key", "apikey")


def _jsonable(value: Any) -> Any:
    """Convert common Python/NumPy-like values into JSON-serializable objects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(v) for v in value)
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _hprobes_version() -> Optional[str]:
    try:
        from . import __version__

        return __version__
    except Exception:
        return _package_version("hprobes")


def file_sha256(path: Any, *, chunk_size: int = 1 << 20) -> Optional[str]:
    """Return the SHA-256 hex digest of a local file, or None if it cannot be read."""
    try:
        digest = hashlib.sha256()
        with open(Path(path), "rb") as fh:
            for chunk in iter(lambda: fh.read(chunk_size), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None


def _installed_packages() -> Dict[str, str]:
    packages: Dict[str, str] = {}
    try:
        for dist in importlib.metadata.distributions():
            name = dist.metadata.get("Name") if dist.metadata else None
            if name:
                packages[str(name)] = str(dist.version)
    except Exception:
        pass
    return dict(sorted(packages.items()))


def _git_info() -> Dict[str, Any]:
    root = None
    for candidate in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents):
        if (candidate / ".git").exists():
            root = candidate
            break
    if root is None:
        return {"git_commit": None, "git_branch": None, "git_dirty": None}

    def _run(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception:
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    commit = _run("rev-parse", "HEAD")
    branch = _run("rev-parse", "--abbrev-ref", "HEAD")
    status = _run("status", "--porcelain")
    return {
        "git_commit": commit or None,
        "git_branch": branch or None,
        "git_dirty": None if status is None else bool(status),
    }


def _redact_command(command: Optional[Sequence[str]]) -> list[str]:
    args = list(sys.argv if command is None else command)
    redacted: list[str] = []
    redact_next = False
    for arg in args:
        arg = str(arg)
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        lower = arg.lower()
        if any(part in lower for part in _SECRET_FLAG_PARTS):
            if "=" in arg:
                key, _value = arg.split("=", 1)
                redacted.append(f"{key}=<redacted>")
            else:
                redacted.append(arg)
                redact_next = True
        else:
            redacted.append(arg)
    return redacted


def _environment_info(*, device: Optional[str], include_all_packages: bool) -> Dict[str, Any]:
    if include_all_packages:
        packages = _installed_packages()
    else:
        packages = {}
    for name in _CORE_PACKAGES:
        if name not in packages:
            version = _package_version(name)
            if version is not None:
                packages[name] = version

    cuda_available = None
    mps_available = None
    cuda_version = None
    gpus: list[str] = []
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        if cuda_available:
            gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass

    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": device,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "mps_available": mps_available,
        "gpus": gpus,
        "packages": packages,
    }


def _model_info(
    model: Any,
    tokenizer: Any,
    *,
    model_id: Optional[str],
    model_revision: Optional[str],
    tokenizer_revision: Optional[str],
    dtype: Optional[str],
    attention_implementation: Optional[str],
    quantization: Optional[Mapping[str, Any]],
    fingerprint: Optional[str],
) -> Dict[str, Any]:
    config = getattr(model, "config", None) if model is not None else None
    resolved_id = model_id
    if resolved_id is None and config is not None:
        resolved_id = getattr(config, "_name_or_path", None) or getattr(config, "model_type", None)
    resolved_revision = model_revision
    if resolved_revision is None and config is not None:
        resolved_revision = getattr(config, "_commit_hash", None)
    resolved_tok_revision = tokenizer_revision
    if resolved_tok_revision is None and tokenizer is not None:
        resolved_tok_revision = getattr(tokenizer, "_commit_hash", None)
        if resolved_tok_revision is None:
            init_kwargs = getattr(tokenizer, "init_kwargs", None)
            if isinstance(init_kwargs, Mapping):
                resolved_tok_revision = init_kwargs.get("_commit_hash")
    resolved_dtype = dtype
    if resolved_dtype is None and model is not None:
        try:
            first_param = next(model.parameters(), None)
            if first_param is not None:
                resolved_dtype = str(first_param.dtype)
        except Exception:
            pass
    resolved_attn = attention_implementation
    if resolved_attn is None and config is not None:
        resolved_attn = getattr(config, "_attn_implementation", None) or getattr(
            config, "attn_implementation", None
        )
    resolved_quant = quantization
    if resolved_quant is None and model is not None:
        resolved_quant = getattr(model, "_hprobes_quantization", None)
    return {
        "id": resolved_id,
        "hf_revision": resolved_revision,
        "tokenizer_revision": resolved_tok_revision,
        "fingerprint": fingerprint,
        "dtype": resolved_dtype,
        "attention_implementation": resolved_attn,
        "quantization": _jsonable(resolved_quant) if resolved_quant is not None else None,
    }


def collect_provenance(
    role: str,
    *,
    config: Optional[Mapping[str, Any]] = None,
    data: Optional[Mapping[str, Any]] = None,
    parent: Optional[Mapping[str, Any]] = None,
    model: Any = None,
    tokenizer: Any = None,
    model_id: Optional[str] = None,
    model_revision: Optional[str] = None,
    tokenizer_revision: Optional[str] = None,
    fingerprint: Optional[str] = None,
    device: Optional[str] = None,
    dtype: Optional[str] = None,
    attention_implementation: Optional[str] = None,
    quantization: Optional[Mapping[str, Any]] = None,
    command: Optional[Sequence[str]] = None,
    include_all_packages: bool = True,
) -> Dict[str, Any]:
    """Collect a JSON-serializable provenance record for one experiment stage."""
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "role": role,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": _redact_command(command),
        "hprobes": {
            "version": _hprobes_version(),
            **_git_info(),
        },
        "environment": _environment_info(device=device, include_all_packages=include_all_packages),
        "model": _model_info(
            model,
            tokenizer,
            model_id=model_id,
            model_revision=model_revision,
            tokenizer_revision=tokenizer_revision,
            dtype=dtype,
            attention_implementation=attention_implementation,
            quantization=quantization,
            fingerprint=fingerprint,
        ),
        "parent": _jsonable(parent or {}),
        "data": _jsonable(data or {}),
        "config": _jsonable(config or {}),
    }


def merge_provenance(
    provenance: Optional[Mapping[str, Any]],
    *,
    config: Optional[Mapping[str, Any]] = None,
    data: Optional[Mapping[str, Any]] = None,
    parent: Optional[Mapping[str, Any]] = None,
    command: Optional[Sequence[str]] = None,
    model: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a copy of ``provenance`` with selected sections merged/updated."""
    result = dict(provenance or {})
    if command is not None:
        result["command"] = _redact_command(command)
    for key, value in (("config", config), ("data", data), ("parent", parent)):
        if value is not None:
            existing = dict(result.get(key) or {})
            existing.update(_jsonable(value))
            result[key] = existing
    if model is not None:
        existing = dict(result.get("model") or {})
        existing.update(_jsonable(model))
        result["model"] = existing
    return result
