"""
Prints a readable summary of a run from its event stream, and compares two spans on the same validation images.

    python src/show_run.py <experiment>                     summary of the experiment's latest run
    python src/show_run.py <experiment>/runs/<run_id>       a specific run (its logs/ folder or events.jsonl also work)
    python src/show_run.py <run>/logs --run-id 2026...      a specific run (a folder can hold several)
    python src/show_run.py <run>/logs --curves mixed 3      epoch-by-epoch alignment and head-fit curves for one span
    python src/show_run.py <run>/logs --compare mixed pre 3        paired comparison of the unaligned model and span 3
    python src/show_run.py <run>/logs --compare mixed 3 8 --split test

`--compare` needs the per-example predictions the cascade saves next to the other result files
(`<run>/files/<role>-predictions.npz`); an exact McNemar test says whether the two spans really differ on the images
they were both scored on.
"""
import json
import os
from collections import defaultdict
from math import comb

import click
import numpy as np

import runlog


def _pct(x):
    return "   -  " if x is None else f"{x * 100:6.2f}"


def _select_run(events, run_id):
    if run_id is None:
        starts = [e for e in events if e["kind"] == "run_start"]
        if not starts:
            raise click.ClickException("no run_start event found")
        run_id = starts[-1]["run_id"]
    return run_id, [e for e in events if e["run_id"] == run_id]


def _events_path(path):
    """Accepts an experiment folder (latest run), a run folder, a run's logs folder or an events.jsonl."""
    if path.endswith(".jsonl"):
        return path
    if os.path.isfile(os.path.join(path, "latest_run.txt")):
        with open(os.path.join(path, "latest_run.txt")) as f:
            path = os.path.join(path, "runs", f.read().strip())
    if os.path.isdir(os.path.join(path, "logs")):
        path = os.path.join(path, "logs")
    return os.path.join(path, "events.jsonl")


def _meta_for(path, run_id):
    meta_path = os.path.join(os.path.dirname(_events_path(path)), "run_meta.json")
    try:
        with open(meta_path) as f:
            return next((m for m in json.load(f) if m["run_id"] == run_id), {})
    except Exception:
        return {}


def summary(events, meta):
    start = next(e for e in events if e["kind"] == "run_start")
    end = next((e for e in reversed(events) if e["kind"] == "run_end"), None)
    print(f"run {start['run_id']}   {start['t']}")
    status = "STILL RUNNING or crashed (no run_end)" if end is None else end["status"] + (f" - {end['error']}" if end.get("error") else "")
    print(f"  status: {status}   elapsed: {events[-1]['elapsed'] / 60:.1f} min")
    git = meta.get("git", {})
    print(f"  git: {str(git.get('commit'))[:8]} on {git.get('branch')}" + ("  (UNCOMMITTED CHANGES)" if git.get("dirty") else ""))
    if meta.get("classifier_id"):
        print(f"  id: {meta['classifier_id']}   config: {meta.get('config_fname')}")

    for e in events:
        if e["kind"] == "data_summary":
            print(f"\ndata   target={e['target']} source={e['source']} image={e['image_size']} batch={e['batch_size']} augment={e['augment']}")
            for split, domains in e["splits"].items():
                print(f"  {split:5s} target {domains['target']['n']:>6}   source {domains['source']['n']:>6}")

    print("\nmodels")
    for e in events:
        if e["kind"] == "model_source":
            print(f"  {e['role']:9s} {e['source']:7s} {e['sha256']}  {e['path']}")
        elif e["kind"] == "checkpoint_load" and e["mismatches"]:
            print(f"  !! {e['path']} differs from this run:")
            for line in e["mismatches"]:
                print(f"       {line}")
        elif e["kind"] == "checkpoint_load" and e["legacy"]:
            print(f"  !! {e['path']} has no metadata (legacy file)")

    for e in events:
        if e["kind"] == "test_accuracy":
            values = "  ".join(f"{k}={v * 100:.2f}" for k, v in e.items() if k in ("base", "mixed", "contrast"))
            print(f"\ntest accuracy {e['stage']}: {values}")

    for role in dict.fromkeys(e.get("role") for e in events if e["kind"] == "span_end"):
        cascade_table(events, role)

    problems = [e for e in events if e["kind"] == "alignment_nan"]
    if problems:
        print(f"\n!! alignment hit NaN/Inf gradients {len(problems)} time(s): " + ", ".join(f"{p.get('role')} span {p.get('span')} epoch {p['epoch']}" for p in problems))


def cascade_table(events, role):
    spans = [e for e in events if e["kind"] == "span_end" and e.get("role") == role]
    start = next((e for e in events if e["kind"] == "cascade_start" and e.get("role") == role), None)
    seconds = defaultdict(float)
    last_inner = {}
    iters = defaultdict(list)
    for e in events:
        if e.get("role") != role:
            continue
        if e["kind"] == "timing" and e.get("span") is not None:
            seconds[(e["span"], e["name"])] += e["seconds"]
        if e["kind"] == "inner_iteration":
            last_inner[e["span"]] = e
            iters[e["span"]].append(e["val_acc"])

    print(f"\ncascade: {role}" + (f"   (val before alignment {_pct(start['pre_alignment_val_acc']).strip()}%, "
                                  f"test {_pct(start['pre_alignment_test_acc']).strip()}%, {start['n_val']} val images)" if start else ""))
    if start and start.get("objective"):
        print(f"  objective {start['objective']}   body_lr_scale {start.get('body_lr_scale')}   head_fit_blocks {start.get('head_fit_blocks')}")
    print("  span  iters  align-val-loss  head-val-acc   span-val  span-test   d-val   align-s  head-s")
    for e in spans:
        span = e["span"]
        inner = last_inner.get(span, {})
        loss = inner.get("alignment_best_val_loss")
        delta = e["val_acc"] - e["pre_alignment_val_acc"]
        print(f"  {span:>4}  {e['inner_iterations_run']:>5}  {loss if loss is None else format(loss, '14.5f')}  "
              f"{_pct(inner.get('head_best_val_acc')):>12}  {_pct(e['val_acc']):>9}  {_pct(e['test_acc']):>9}  {delta * 100:+6.2f}  "
              f"{seconds[(span, 'alignment_fit')]:>7.0f}  {seconds[(span, 'head_fit')]:>6.0f}" + ("   <- best so far" if e["new_best_span"] else ""))
    end = next((e for e in events if e["kind"] == "cascade_end" and e.get("role") == role), None)
    if end:
        print(f"  chosen: span {end['best_start_layer']}  val {_pct(end['best_val_acc']).strip()}%  test {_pct(end['best_test_acc']).strip()}%")
    if start:
        gap = np.array(start["target_source_mean"]) - np.array(start["target_target_mean"])
        print("  unaligned divergence gap per layer (target/source - target/target): " + " ".join(f"{g:.3g}" for g in gap))


def curves(events, role, span):
    rows = [e for e in events if e.get("role") == role and e.get("span") == span]
    print(f"\n{role} span {span}")
    for e in rows:
        if e["kind"] == "alignment_epoch":
            print(f"  iter {e['inner_iter']} align  epoch {e['epoch']:>3}  train {e['train_loss']:.5f}  val {e['val_loss']:.5f}"
                  f"  lr {e['lr']:.1e}  grad {e['grad_norm_mean']:.2f}/{e['grad_norm_max']:.2f}" + ("  <- best" if e["new_best"] else ""))
        elif e["kind"] == "classifier_epoch":
            print(f"  iter {e['inner_iter']} head   epoch {e['epoch']:>3}  train {_pct(e['train_acc'])} (target {_pct(e['train_target_acc'])} "
                  f"source {_pct(e['train_source_acc'])})  val {_pct(e['val_acc'])}" + ("  <- best" if e["new_best"] else ""))


def mcnemar_exact(correct_a, correct_b):
    """Counts of images only A / only B got right, and the two-sided exact p-value that they are equally likely."""
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)


def compare(path, role, a, b, split, predictions_path):
    if predictions_path is None:
        run_dir = os.path.dirname(os.path.abspath(_events_path(path)))
        predictions_path = os.path.join(os.path.dirname(run_dir), "files", f"{role}-predictions.npz")
    data = np.load(predictions_path, allow_pickle=False)

    def key(x):
        return f"{split}_pre" if x == "pre" else f"{split}_span{x}"

    for x in (a, b):
        if key(x) not in data:
            raise click.ClickException(f"{key(x)} not in {predictions_path}; has: {', '.join(k for k in data.files if k.startswith(split + '_'))}")
    labels = data[f"label_{split}"]
    correct_a, correct_b = data[key(a)] == labels, data[key(b)] == labels
    only_a, only_b, p = mcnemar_exact(correct_a, correct_b)
    print(f"{role}, {split} set ({len(labels)} images): {a} = {correct_a.mean() * 100:.2f}%   {b} = {correct_b.mean() * 100:.2f}%")
    print(f"  only {a} correct: {only_a}   only {b} correct: {only_b}   exact McNemar p = {p:.4f}")
    print("  (a small p means the difference is unlikely to be image-to-image noise)" if p < 0.05 else
          "  (not distinguishable from noise on these images)")


@click.command()
@click.argument("path")
@click.option("--run-id", default=None, help="Run to show (default: the latest in the file)")
@click.option("--curves", "curve_args", nargs=2, default=None, help="ROLE SPAN: epoch-level curves for one span")
@click.option("--compare", "compare_args", nargs=3, default=None, help="ROLE A B: paired comparison; A and B are span numbers or 'pre'")
@click.option("--split", default="val", type=click.Choice(["val", "test"]), show_default=True)
@click.option("--predictions", default=None, help="predictions .npz (default: next to the run's other result files)")
def main(path, run_id, curve_args, compare_args, split, predictions):
    events = runlog.load_events(_events_path(path))
    run_id, events = _select_run(events, run_id)
    if compare_args:
        compare(path, compare_args[0], compare_args[1], compare_args[2], split, predictions)
    elif curve_args:
        curves(events, curve_args[0], int(curve_args[1]))
    else:
        summary(events, _meta_for(path, run_id))


if __name__ == "__main__":
    main()
