"""
Checkpoints that carry their own metadata.

A file written here is `{"format": 1, "state_dict": ..., "meta": {...}}`. `meta` holds the role (base / mixed / contrast),
the data and model settings the weights were made with, the git commit and a timestamp, and whatever the caller adds
(epoch, validation score, ...). It is plain Python values only, so the file still loads with `weights_only=True`.

    checkpoints.set_run_meta(target="SVHN", ...)            # once per run: settings every checkpoint of the run carries
    checkpoints.save(model, path, epoch=3, val_acc=0.9)     # role is taken from the active runlog scope
    checkpoints.load(model, path, expect={"target": "SVHN"})  # warns (or raises) when the file was made with other settings
    checkpoints.read_state_dict(path)                       # just the weights, for any code that does not care about meta

Files written before this existed are bare state dicts: they still load, with a warning that nothing could be verified.
"""
import datetime
import json
import logging
import os

import torch

import runlog

logger = logging.getLogger(__name__)

FORMAT = 1

_run_meta: dict = {}


def _plain(obj):
    """Round-trips through json so the meta only holds types `weights_only=True` accepts."""
    return json.loads(json.dumps(obj, default=str))


def set_run_meta(**fields):
    """Replaces the settings that every checkpoint saved from now on carries."""
    _run_meta.clear()
    _run_meta.update(_plain(fields))


def get_run_meta() -> dict:
    return dict(_run_meta)


_git_cache: list = []


def _commit():
    # asking git on every save would be slow, and the commit does not change during a run
    if not _git_cache:
        _git_cache.append(runlog.git_info()["commit"])
    return _git_cache[0]


def build_meta(**extra) -> dict:
    scope = runlog.current_scope()
    meta = {
        **_run_meta,
        "role": scope.get("role"),
        "phase": scope.get("phase"),
        "span": scope.get("span"),
        "saved": datetime.datetime.now().isoformat(timespec="seconds"),
        "run_id": runlog.run_id(),
        "git_commit": _commit(),
        "torch": torch.__version__,
        **extra,
    }
    return _plain(meta)


def save(module_or_state, path: str, **extra):
    """Writes the weights plus metadata. `module_or_state` is an nn.Module or an already extracted state dict."""
    state = module_or_state.state_dict() if hasattr(module_or_state, "state_dict") else module_or_state
    torch.save({"format": FORMAT, "state_dict": state, "meta": build_meta(**extra)}, path)


def read(path: str):
    """Returns (state_dict, meta). `meta` is None for a file written before checkpoints carried metadata."""
    obj = torch.load(path, weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj and "meta" in obj:
        return obj["state_dict"], obj["meta"]
    return obj, None


def read_state_dict(path: str):
    return read(path)[0]


def compare(expect: dict, meta: dict) -> list[str]:
    """One line per expected field that the file's metadata does not match."""
    problems = []
    for key, wanted in _plain(expect).items():
        if key not in meta:
            problems.append(f"{key}: not recorded in the file (expected {wanted!r})")
        elif meta[key] != wanted:
            problems.append(f"{key}: file has {meta[key]!r}, this run has {wanted!r}")
    return problems


def load(module, path: str, expect: dict | None = None, strict: bool = False, what: str | None = None) -> dict | None:
    """
    Loads weights into `module` and returns the file's metadata (None for legacy files).

    With `expect`, every field is compared with what the file recorded. A difference is a warning, or a
    RuntimeError when `strict`. The check and its outcome are written to the event stream.
    """
    state, meta = read(path)
    label = what or os.path.basename(path)
    problems = []

    if meta is None:
        if expect:
            logger.warning(f"{label}: {path} has no metadata (saved before checkpoints recorded it), so its settings cannot be verified")
    elif expect:
        problems = compare(expect, meta)
        if problems:
            message = f"{label}: {path} was made with different settings:\n  " + "\n  ".join(problems)
            if strict:
                raise RuntimeError(message)
            logger.warning(message)

    module.load_state_dict(state)
    if expect is not None or meta is None:
        runlog.event(
            "checkpoint_load", path=path, sha256=runlog.file_sha256(path), legacy=meta is None,
            checked=bool(expect), mismatches=problems,
            saved=None if meta is None else meta.get("saved"), saved_git_commit=None if meta is None else meta.get("git_commit"),
        )
    return meta
