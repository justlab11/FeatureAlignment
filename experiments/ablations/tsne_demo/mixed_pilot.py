"""
Pilot: does simply adding the source already help? Target-only vs the mixed model (target + source, no alignment) at small target label
counts and small source sizes, tested on the real target. The mixed model is the usual one of this demo: an epoch is one pass over
the target images, each paired with a random same-class source image. Epochs are scaled so the number of updates matches the
100-label models (as in suite.cfg_for_labels).

    python experiments/ablations/tsne_demo/mixed_pilot.py run [--seeds 72,73,74]   # trains what is missing (cached by file)
    python experiments/ablations/tsne_demo/mixed_pilot.py table                     # prints the table, writes results/tsne_demo/mixed_pilot/table.md

Target-only numbers come from the label pilot (results/tsne_demo/labels_N/), trained on the same target splits.
"""
import json
import os

import click

from common import Data, accuracy, embed, load_config
import checkpoints
import runlog
import suite

TARGETS = (30, 50)
SOURCES = (200, 1000)
SEEDS = (72, 73, 74)


def out_dir(cfg, t, s, seed):
    return os.path.join(cfg["results_root"], "mixed_pilot", f"t{t}_s{s}", f"seed_{seed}")


def pilot_cfg(cfg, t, s):
    c = suite.cfg_for_labels(cfg, t)
    c["source"]["train"] = s
    return c


def run_one(cfg, t, s, seed):
    d = out_dir(cfg, t, s, seed)
    path = os.path.join(d, "metrics.json")
    if os.path.exists(path):
        return json.load(open(path))
    os.makedirs(os.path.join(d, "models"), exist_ok=True)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    c = pilot_cfg(cfg, t, s)
    pre = suite._load("1_pretrain_tsne.py")
    runlog.start(run_dir=os.path.join(d, "logs"), config=c, seeds={"seed": seed}, extra_meta={"script": "mixed_pilot"})
    data = Data(c, seed)
    checkpoints.set_run_meta(target=c["target"]["name"], source=c["source"]["name"], seed=seed, batch_size=c["batch_size"],
                             classifier_model=c["classifier_model"], n_target_train=data.n["target"]["train"])
    classifier, _ = pre.train_role("mixed", c, data, d, seed)
    test = embed(classifier, data.cls["test"])
    res = {"target_labels": t, "source_images": s, "seed": seed, "n_source_train": data.n["source"]["train"],
           "target_test_acc": accuracy(test, "target"), "source_test_acc": accuracy(test, "source")}
    json.dump(res, open(path, "w"), indent=2)
    runlog.finish("completed")
    print(f"mixed t{t} s{s} seed {seed}: target test {res['target_test_acc']*100:.1f}%", flush=True)
    return res


def target_only(cfg, t, seed):
    p = os.path.join(cfg["results_root"], f"labels_{t}", f"seed_{seed}", "metrics_suite.json")
    return json.load(open(p))["target"]["target_test_acc"] if os.path.exists(p) else None


@click.group()
def cli():
    pass


@cli.command("run")
@click.option("--config", default=None)
@click.option("--seeds", default=",".join(map(str, SEEDS)))
def run_cmd(config, seeds):
    cfg = load_config(config)
    for seed in [int(x) for x in seeds.split(",")]:
        for t in TARGETS:
            for s in SOURCES:
                run_one(cfg, t, s, seed)


@cli.command("table")
@click.option("--config", default=None)
def table_cmd(config):
    cfg = load_config(config)
    rows = ["| target labels | source images | seeds | target only | mixed (target + source) | difference |", "|---|---|---|---|---|---|"]
    for t in TARGETS:
        for s in SOURCES:
            pairs = []
            for seed in SEEDS:
                p = os.path.join(out_dir(cfg, t, s, seed), "metrics.json")
                to = target_only(cfg, t, seed)
                if os.path.exists(p) and to is not None:
                    pairs.append((to * 100, json.load(open(p))["target_test_acc"] * 100))
            if not pairs:
                continue
            a = [x for x, _ in pairs]
            b = [y for _, y in pairs]
            diff = [y - x for x, y in pairs]
            m = lambda v: sum(v) / len(v)
            rows.append(f"| {t} | {s} | {len(pairs)} | {m(a):.1f} | {m(b):.1f} | {m(diff):+.1f} (per seed: {', '.join(f'{d:+.1f}' for d in diff)}) |")
    text = "\n".join(rows)
    print(text)
    open(os.path.join(cfg["results_root"], "mixed_pilot", "table.md"), "w").write(text + "\n")


if __name__ == "__main__":
    cli()
