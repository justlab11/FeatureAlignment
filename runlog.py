"""
Run logging: a human-readable log plus a machine-readable event stream.

    runlog.start(run_dir, config=..., level=...)      # once, at the top of a run
    with runlog.scope(role="mixed", span=3):          # context attached to every event inside
        runlog.event("epoch", epoch=4, val_acc=0.91)
    with runlog.timed("align", span=3):               # logs an event with the elapsed seconds
        ...
    runlog.finish()

Files written to `run_dir`:
    events.jsonl   one JSON object per line, appended and flushed as things happen (survives a crash)
    run_meta.json  config, git commit / dirty flag, seeds, library versions, device, argv (one entry per start)
    run.log        the same messages the code sends to `logging`, plus warnings and tracebacks

Every event looks like {"t", "elapsed", "run_id", "kind", <scope fields>, <event fields>}, so it loads straight into
pandas (`runlog.load_events(path)`). All functions are no-ops until `start` is called, so the trainers can call them
from a notebook or a test without any setup.
"""
import contextlib
import datetime
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter

logger = logging.getLogger(__name__)

_state = {
    "events_file": None,
    "run_id": None,
    "start_time": None,
    "scopes": [],
    "finished": False,
    "previous_excepthook": None,
}


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(obj):
    """Best-effort conversion to something json can write (numpy / torch scalars and arrays, paths, nan)."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return None if obj != obj else obj  # nan -> null
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):  # numpy and torch tensors / scalars
        return _jsonable(obj.tolist())
    if hasattr(obj, "item"):
        return _jsonable(obj.item())
    return str(obj)


def file_sha256(path: str, length: int = 16) -> str | None:
    """Short sha256 of a file's bytes (None if it does not exist)."""
    if not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def paths_fingerprint(paths) -> str:
    """Short hash of a set of file paths, order-independent. Identifies a data split."""
    digest = hashlib.sha256("\n".join(sorted(str(p).replace("\\", "/") for p in paths)).encode())
    return digest.hexdigest()[:16]


def class_counts(paths) -> dict:
    """Images per class, taking the class from the parent folder name like the dataset classes do."""
    return dict(sorted(Counter(os.path.basename(os.path.dirname(p)) for p in paths).items()))


def _git(*args) -> str | None:
    try:
        # ask about the repo this code lives in, whatever directory the run was started from
        out = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), *args], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def git_info() -> dict:
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
        "dirty_files": None if status is None else status.splitlines()[:30],
    }


def environment_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "argv": sys.argv}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_total_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
    except Exception:
        pass
    return info


def cuda_memory() -> dict:
    """Current / peak allocated GPU memory in GiB (empty on CPU)."""
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "gpu_alloc_gib": round(torch.cuda.memory_allocated() / 1024 ** 3, 3),
                "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
            }
    except Exception:
        pass
    return {}


def reset_cuda_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------------------------------------------------
def active() -> bool:
    return _state["events_file"] is not None


def run_id() -> str | None:
    return _state["run_id"]


def new_run_id() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def start(run_dir: str, config: dict | None = None, level: int = logging.INFO, seeds: dict | None = None,
          console: bool = True, extra_meta: dict | None = None, run_id: str | None = None) -> str:
    """
    Sets up the text log (file + console), opens the event stream and writes this run's metadata. Returns the run id.
    Starting again in the same `run_dir` appends: events and metadata from every start stay in the files.
    """
    if active():
        finish("restarted")

    os.makedirs(run_dir, exist_ok=True)
    _state["run_id"] = run_id or new_run_id()
    _state["start_time"] = time.time()
    _state["scopes"] = []
    _state["finished"] = False

    # text log: same format as before, now appended to (a rerun used to overwrite it) and mirrored to the console
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_runlog", False):
            root.removeHandler(handler)
    formatter = logging.Formatter(f"%(asctime)s - %(name)s - %(levelname)s - [{_state['run_id']}] %(message)s")
    handlers = [logging.FileHandler(os.path.join(run_dir, "run.log"), mode="a", encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(formatter)
        handler._runlog = True
        root.addHandler(handler)
    root.setLevel(level)

    _state["events_file"] = open(os.path.join(run_dir, "events.jsonl"), "a", encoding="utf-8")

    meta = {
        "run_id": _state["run_id"],
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "git": git_info(),
        "environment": environment_info(),
        "seeds": seeds,
        "config": config,
        **(extra_meta or {}),
    }
    meta_path = os.path.join(run_dir, "run_meta.json")
    history = []
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(_jsonable(meta))
    with open(meta_path, "w") as f:
        json.dump(history, f, indent=2)

    if meta["git"]["dirty"]:
        logger.warning(f"Working tree has uncommitted changes: {meta['git']['dirty_files']}")
    event("run_start", git_commit=meta["git"]["commit"], git_dirty=meta["git"]["dirty"], seeds=seeds)

    # an uncaught exception is written to the log and the event stream before the interpreter prints it
    _state["previous_excepthook"] = sys.excepthook

    def _hook(exc_type, exc, tb):
        if active() and not _state["finished"]:
            text = "".join(traceback.format_exception(exc_type, exc, tb))
            logger.error(f"Run failed:\n{text}")
            finish("failed", error=f"{exc_type.__name__}: {exc}")
        previous = _state["previous_excepthook"] or sys.__excepthook__
        previous(exc_type, exc, tb)

    sys.excepthook = _hook
    return _state["run_id"]


def finish(status: str = "completed", **fields):
    """Writes the closing event with the total run time and closes the event stream."""
    if not active() or _state["finished"]:
        return
    event("run_end", status=status, **fields)
    _state["finished"] = True
    _state["events_file"].close()
    _state["events_file"] = None
    if _state["previous_excepthook"] is not None:
        sys.excepthook = _state["previous_excepthook"]
        _state["previous_excepthook"] = None


# ---------------------------------------------------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------------------------------------------------
def current_scope() -> dict:
    merged = {}
    for scope in _state["scopes"]:
        merged.update(scope)
    return merged


def event(kind: str, **fields):
    """Appends one event (with the current scope's fields) to the stream. No-op before `start`."""
    if not active():
        return
    record = {
        "t": datetime.datetime.now().isoformat(timespec="milliseconds"),
        "elapsed": round(time.time() - _state["start_time"], 3),
        "run_id": _state["run_id"],
        "kind": kind,
        **current_scope(),
        **fields,
    }
    _state["events_file"].write(json.dumps(_jsonable(record)) + "\n")
    _state["events_file"].flush()


@contextlib.contextmanager
def scope(**fields):
    """Fields (role, phase, span, inner_iter, ...) added to every event written inside the block."""
    _state["scopes"].append(fields)
    try:
        yield
    finally:
        _state["scopes"].pop()


def update_scope(**fields):
    """Sets (or, for a None value, removes) fields on the innermost open scope, e.g. the inner iteration counter of a loop."""
    if not _state["scopes"]:
        return
    for key, value in fields.items():
        if value is None:
            _state["scopes"][-1].pop(key, None)
        else:
            _state["scopes"][-1][key] = value


@contextlib.contextmanager
def timed(name: str, **fields):
    """Writes a `timing` event with the block's wall time, and the GPU peak if there is a GPU. Exceptions pass through."""
    reset_cuda_peak()
    started = time.time()
    try:
        yield
    finally:
        event("timing", name=name, seconds=round(time.time() - started, 3), **cuda_memory(), **fields)


def load_events(path: str):
    """Reads an events.jsonl into a list of dicts (a half-written last line from a crash is skipped)."""
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events
