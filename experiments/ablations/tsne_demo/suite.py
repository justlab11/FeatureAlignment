"""
The experiment suite for the small-scale demo: every run is a "job" (one UNet trained against one frozen model with
one setting), results are cached as JSON, and the figures are built from those files.

    python experiments/ablations/tsne_demo/suite.py list   --config <cfg>
    python experiments/ablations/tsne_demo/suite.py run    --config <cfg> [--parts 1,2,3] [--parallel 4]
    python experiments/ablations/tsne_demo/suite.py figures --config <cfg>

Parts (everything on the config's classifier; frozen model = target-only unless stated; ebsw, span 4 (resnet) or
span 5 (convnext) unless stated; 500 UNet epochs ~ 5000 updates):
    1  seeds (3 seeds), convergence (100 / 500 / 2000 epochs), span sweep (every span)
    2  frozen model (target / mixed / contrast), loss (ebsw / plain sliced Wasserstein / Gaussian MMD), layer weighting (sum / mean),
       number of target labels (20 / 100 / 1000, at a matched number of updates)
    3  class-conditioned against not class-conditioned alignment
"""
import copy
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import click

from common import (DEVICE, HERE, ROOT, Data, UnconditionedObjective, accuracy, build_classifier, build_unet, embed, knn_cross_domain, noise_diversity,
                    load_config, seed_everything)

import checkpoints
import helpers
import objectives
import runlog
import trainer

import importlib.util


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), os.path.join(HERE, name))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


FROZEN_FILES = {"target": "target.pt", "source": "source.pt", "mixed": "mixed.pt", "contrast": "contrast_full.pt"}
SEEDS_DEFAULT = [72, 73, 74]
BASE_EPOCHS = 500
SUITE_DIR = "suite_test" if os.environ.get("SUITE_EPOCH_SCALE") else "suite"


def base_epochs(cfg):
    """UNet epochs of the main setting. 500 epochs are ~5000 updates when an epoch is 10 class-pure batches (100 labels); with more
    labels the config sets `unet_epochs_scale` so the number of updates stays the same."""
    return max(1, round(BASE_EPOCHS * cfg.get("unet_epochs_scale", 1.0)))


def label_ablation(cfg):
    """The two other target label counts of the label ablation (default 20 and 1000, around the main 100)."""
    return tuple(cfg.get("labels_ablation", (20, 1000)))


def skipped(cfg, name):
    return name in cfg.get("skip", [])


def main_span(cfg):
    """The span used by every single-span experiment: the penultimate representation (resnet: 4 of 0..8, convnext: 5 of 0..9)."""
    return cfg.get("main_span", 4)


def n_layers_of(cfg):
    return helpers.build_classifier(cfg["classifier_model"], 10, split=cfg.get("classifier_split", "legacy")).get_num_layers()


# ---------------------------------------------------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------------------------------------------------
def job(cfg, part, group, name, seed, **over):
    """One UNet training. `over`: span, epochs, frozen, loss, weighting, conditioned, labels."""
    j = dict(part=part, group=group, name=name, seed=seed, span=main_span(cfg), epochs=base_epochs(cfg), frozen="target", loss="ebsw",
             weighting="sum", conditioned=True, labels=cfg["target"]["train"], unet="base")
    j.update(over)
    j["epochs"] = max(1, round(j["epochs"] * float(os.environ.get("SUITE_EPOCH_SCALE", 1))))   # SUITE_EPOCH_SCALE: smoke tests only
    j["id"] = "_".join(str(x) for x in (part, group, name, f"s{seed}"))
    return j


def label_epochs(labels, base_labels, base=BASE_EPOCHS):
    """Epochs that keep the number of updates equal. One epoch is a pass over the target train images, cut into class-pure
    batches: n/10 images per class, at most batch_size per batch. 20 labels: 10 tiny batches; 100: 10; 1000: ~40."""
    import math
    per_class = labels // 10
    n_batches = 10 * math.ceil(per_class / 32)
    base_batches = 10 * math.ceil((base_labels // 10) / 32)
    return round(base * base_batches / n_batches)


def all_jobs(cfg, seeds=SEEDS_DEFAULT):
    base_labels = cfg["target"]["train"]
    first = seeds[0]
    n = n_layers_of(cfg)
    jobs = []
    # part 1
    for s in seeds:
        jobs.append(job(cfg, 1, "seeds", "main", s))
    scale = cfg.get("unet_epochs_scale", 1.0)
    for e in (100, 2000):
        jobs.append(job(cfg, 1, "convergence", f"e{e}", first, epochs=round(e * scale)))   # the 500 epoch point is seeds/main of the first seed
    for sp in range(n):
        if sp != main_span(cfg):                                            # the main span is seeds/main of each seed
            for s in (seeds if cfg.get("spans_all_seeds") else [first]):
                jobs.append(job(cfg, 1, "spans", f"span{sp}", s, span=sp))
    # part 2
    for s in seeds:
        for fm in ("mixed", "contrast"):
            if not skipped(cfg, fm):
                jobs.append(job(cfg, 2, "frozen", fm, s, frozen=fm))
        for loss in ("sw", "mmd"):
            jobs.append(job(cfg, 2, "loss", loss, s, loss=loss))
        if not skipped(cfg, "mean"):
            jobs.append(job(cfg, 2, "weighting", "mean", s, weighting="mean"))
        for lab in label_ablation(cfg):
            jobs.append(job(cfg, 2, "labels", f"n{lab}", s, labels=lab, epochs=label_epochs(lab, base_labels, base_epochs(cfg))))
    # part 3
    for s in seeds:
        jobs.append(job(cfg, 3, "conditioning", "none", s, conditioned=False))
    # part 4: noise at every decoder scale (learned or fixed blend weights); main setting otherwise
    if cfg.get("noise_ablation"):
        for s in seeds:
            for kind in ("multi", "multi_fixed", "coarse", "coarse_fixed"):
                jobs.append(job(cfg, 4, "noise", kind, s, unet=kind))
    # duplicates in meaning (same settings as the "main" job) are reused by the figures, not rerun
    return jobs


def result_path(cfg, j):
    return os.path.join(cfg["results_root"], SUITE_DIR, j["id"], "result.json")


def pretrained_dir(cfg, seed, labels):
    base = cfg["target"]["train"]
    sub = f"seed_{seed}" if labels == base else f"labels_{labels}/seed_{seed}"
    return os.path.join(cfg["results_root"], sub)


def cfg_for_labels(cfg, labels):
    c = copy.deepcopy(cfg)
    c["target"]["train"] = labels
    if labels != cfg["target"]["train"]:
        # same number of classifier updates as the 100-label models (one batch of 32 per epoch for 20 labels, ~32 for 1000)
        scale = max(1, 1)
        import math
        base_b = max(1, math.ceil(cfg["target"]["train"] / cfg["batch_size"]))
        new_b = max(1, math.ceil(labels / cfg["batch_size"]))
        c["epochs"] = {k: max(1, round(v * base_b / new_b)) for k, v in cfg["epochs"].items()}
        c["results_root"] = os.path.join(cfg["results_root"], f"labels_{labels}")
    return c


def ensure_pretrained(cfg, seed, labels, roles):
    """Train (once, cached by file) the classifiers a job needs. For the base label count these are stage 1's files."""
    pre = _load("1_pretrain_tsne.py")
    c = cfg_for_labels(cfg, labels)
    out_dir = pretrained_dir(cfg, seed, labels)
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    missing = [r for r in roles if not os.path.exists(os.path.join(out_dir, "models", FROZEN_FILES[r]))]
    if not missing:
        return out_dir
    runlog.start(run_dir=os.path.join(out_dir, "logs"), config=c, seeds={"seed": seed}, extra_meta={"script": "suite:pretrain"})
    data = Data(c, seed)
    checkpoints.set_run_meta(target=c["target"]["name"], source=c["source"]["name"], seed=seed, batch_size=c["batch_size"],
                             classifier_model=c["classifier_model"], n_target_train=data.n["target"]["train"])
    metrics = {}
    for role in missing:
        classifier, _ = pre.train_role(role, c, data, out_dir, seed)
        test = embed(classifier, data.cls["test"])
        metrics[role] = {"target_test_acc": accuracy(test, "target"), "source_test_acc": accuracy(test, "source")}
        print(f"pretrained seed {seed} labels {labels} {role}: {metrics[role]}", flush=True)
    path = os.path.join(out_dir, "metrics_suite.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(metrics)
    json.dump(old, open(path, "w"), indent=2)
    runlog.finish("completed")
    return out_dir


# ---------------------------------------------------------------------------------------------------------------------
# running one job
# ---------------------------------------------------------------------------------------------------------------------
def run_job(cfg, j):
    path = result_path(cfg, j)
    if os.path.exists(path):
        return json.load(open(path))
    c = cfg_for_labels(cfg, j["labels"])
    out_dir = os.path.dirname(path)
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    pre_dir = ensure_pretrained(cfg, j["seed"], j["labels"], [j["frozen"]])
    seed = j["seed"]
    runlog.start(run_dir=os.path.join(out_dir, "logs"), config={"cfg": c, "job": j}, seeds={"seed": seed}, extra_meta={"script": "suite:" + j["id"]})
    data = Data(c, seed, align_val=cfg["unet"].get("val_images"))
    classifier = build_classifier(c)
    frozen_path = os.path.join(pre_dir, "models", FROZEN_FILES[j["frozen"]])
    checkpoints.load(classifier, frozen_path, what=f"frozen {j['frozen']} model")
    classifier.to(DEVICE).eval()
    n_layers = classifier.get_num_layers()
    layers = list(range(n_layers))[j["span"]:]

    div = _load("2_unet_only.py").divergence_per_layer
    base_test, base_val = embed(classifier, data.cls["test"]), embed(classifier, data.cls["val"])
    ref = {"target_test_acc": accuracy(base_test, "target"), "source_test_acc_raw": accuracy(base_test, "source"),
           "knn_raw": knn_cross_domain(base_val, cfg["tsne"]["knn_k"])}

    cls = UnconditionedObjective if not j["conditioned"] else objectives.Objective
    objective = cls(divergence=j["loss"], layer_weighting=j["weighting"])
    seed_everything(seed)
    ucfg = cfg["unet"]
    unet = build_unet(cfg, j.get("unet", "base"))
    loaders = data.align if j["conditioned"] else data.mixed
    ckpt = os.path.join(out_dir, "models", "unet.pt")
    t0 = time.time()
    with runlog.scope(role=j["frozen"], phase="suite", span=j["span"]):
        at = trainer.AlignmentTrainer(classifier, unet, Data.as_set(loaders), alignment_loss=objective)
        best = at.cascade_alignment_train_loop(layers=layers, device=DEVICE, alignment_fname=ckpt, epochs=j["epochs"], rel_tol=1e-3)
        history = at.last_history
    checkpoints.load(unet, ckpt)
    test, val = embed(classifier, data.cls["test"], unet=unet), embed(classifier, data.cls["val"], unet=unet)
    res = {"job": j, "reference": ref, "seconds": time.time() - t0, "alignment_best_val_loss": float(best),
           "aligned_source_test_acc": accuracy(test, "aligned"),
           "knn_aligned": knn_cross_domain(val, cfg["tsne"]["knn_k"], b="aligned"),
           "divergence_raw": div(classifier, data, None, n_layers),
           "divergence_aligned": div(classifier, data, unet, n_layers),
           "noise": noise_diversity(unet, data.cls["val"]), "history": history}
    json.dump(res, open(path, "w"))
    runlog.finish("completed")
    print(f"[{j['id']}] acc {res['aligned_source_test_acc']*100:.1f}%  kNN {res['knn_aligned']*100:.1f}%  ({res['seconds']/60:.1f} min)", flush=True)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------------------------
@click.group()
def cli():
    pass


def _select(cfg, parts, seeds):
    jobs = all_jobs(cfg, seeds)
    return [j for j in jobs if str(j["part"]) in parts.split(",")]


@cli.command("list")
@click.option("--config", default=None)
@click.option("--parts", default="1,2,3")
def list_cmd(config, parts):
    cfg = load_config(config)
    for j in _select(cfg, parts, SEEDS_DEFAULT):
        done = "done" if os.path.exists(result_path(cfg, j)) else "    "
        print(done, j["id"], {k: j[k] for k in ("span", "epochs", "frozen", "loss", "weighting", "conditioned", "labels")})


@cli.command("job")
@click.option("--config", default=None)
@click.option("--id", "job_id", required=True)
def job_cmd(config, job_id):
    cfg = load_config(config)
    j = next(j for j in all_jobs(cfg) if j["id"] == job_id)
    run_job(cfg, j)


@cli.command("pretrain")
@click.option("--config", default=None)
@click.option("--seeds", default="72,73,74")
@click.option("--labels", default=None, help="comma separated target label counts; default: the config's, 20 and 1000")
def pretrain_cmd(config, seeds, labels):
    """Train the classifiers the suite needs, before the jobs start (so parallel jobs never train the same model twice)."""
    cfg = load_config(config)
    counts = [int(x) for x in labels.split(",")] if labels else [cfg["target"]["train"], *label_ablation(cfg)]
    for lab in counts:
        for s in [int(x) for x in seeds.split(",")]:
            ensure_pretrained(cfg, s, lab, [r for r in ("target", "mixed", "contrast", "source") if not skipped(cfg, r)] if lab == cfg["target"]["train"] else ["target"])


@cli.command("run")
@click.option("--config", default=None)
@click.option("--parts", default="1,2,3")
@click.option("--parallel", default=4)
def run_cmd(config, parts, parallel):
    cfg = load_config(config)
    cfg_path = config or os.path.join(HERE, "config.yaml")
    subprocess.run([sys.executable, __file__, "pretrain", "--config", cfg_path], check=True)
    pending = [j for j in _select(cfg, parts, SEEDS_DEFAULT) if not os.path.exists(result_path(cfg, j))]
    # long jobs first so they do not end up alone at the tail
    pending.sort(key=lambda j: -j["epochs"])
    print(f"{len(pending)} jobs to run, {parallel} at a time", flush=True)
    log_dir = os.path.join(cfg["results_root"], SUITE_DIR, "_logs")
    os.makedirs(log_dir, exist_ok=True)

    def go(j):
        with open(os.path.join(log_dir, j["id"] + ".txt"), "w") as log:
            r = subprocess.run([sys.executable, __file__, "job", "--config", cfg_path, "--id", j["id"]], stdout=log, stderr=subprocess.STDOUT)
        print(("ok    " if r.returncode == 0 else "FAILED"), j["id"], flush=True)
        return r.returncode

    with ThreadPoolExecutor(parallel) as ex:
        codes = list(ex.map(go, pending))
    print("failed:", sum(c != 0 for c in codes), "of", len(codes))


# ---------------------------------------------------------------------------------------------------------------------
# final step: fine-tune the classifier head on target + translated source, then test on the target test set
# ---------------------------------------------------------------------------------------------------------------------
HEADFIT_EPOCHS = int(os.environ.get("SUITE_HEADFIT_EPOCHS", 100))   # 100 as the cascade head fit in main.py (env var: smoke tests only)


# what trains in the head fit: variant -> body learning rate as a fraction of the head's (0 = body frozen, the default used above)
VARIANTS = {"head": 0.0, "body01": 0.1, "body001": 0.01}
# the UNets that get the unfrozen-body variants: (group, name) of a job
VARIANT_JOBS = {("seeds", "main"), ("convergence", "e2000")}   # and the smaller label count of the ablation (see headfit_tasks)


def _suffix(variant):
    return "" if variant == "head" else "_" + variant


def headfit_path(cfg, job_id, variant="head"):
    return os.path.join(cfg["results_root"], SUITE_DIR, job_id, f"headfit{_suffix(variant)}.json")


def control_path(cfg, frozen, labels, seed, mode, variant="head"):
    return os.path.join(cfg["results_root"], SUITE_DIR, "controls", f"{frozen}_l{labels}_s{seed}_{mode}{_suffix(variant)}.json")


def head_fit(cfg, frozen, labels, seed, mode, unet_dir, out_path, variant="head"):
    """
    mode "aligned":     head trained on target + UNet-translated source images (the method)
    mode "raw":         head trained on target + untouched source images (control: what the alignment adds)
    mode "target_only": head trained on the target images alone (control: what the head fit alone does)
    variant "head": the body stays frozen, as in the cascade's head fit (body_lr_scale 0). Other variants train the whole body at
    that fraction of the head's learning rate, with BatchNorm statistics kept fixed (what main.py does for body_lr_scale > 0).
    Validation accuracy on the target picks the epoch.
    """
    scale = VARIANTS[variant]
    import figures
    c = cfg_for_labels(cfg, labels)
    data = Data(c, seed)
    clf = build_classifier(c)
    checkpoints.load(clf, os.path.join(pretrained_dir(cfg, seed, labels), "models", FROZEN_FILES[frozen]))
    ucfg = cfg["unet"]
    unet = (figures._load_unet(cfg, unet_dir) if unet_dir else
            build_unet(cfg))
    unet.to(DEVICE).eval()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    runlog.start(run_dir=os.path.join(os.path.dirname(out_path), "logs_" + os.path.basename(out_path)[:-5]), config={"cfg": c, "mode": mode},
                 seeds={"seed": seed}, extra_meta={"script": f"suite:headfit:{mode}:{variant}"})
    seed_everything(seed)
    ct = trainer.ClassifierTrainer(clf, unet, Data.as_set(data.cls), lr=c.get("classifier_lr", 1e-2), weight_decay=1e-5)
    _, before = ct.evaluate_model(DEVICE, test=True)
    clf.to(DEVICE).train()
    clf.set_freeze_head(False)
    clf.trainable_tail = None
    clf.set_freeze_body(scale <= 0)
    ct.keep_batchnorm_eval = scale > 0
    t0 = time.time()
    ckpt = out_path[:-5] + ".pt"
    with runlog.scope(role=frozen, phase="headfit", step=mode):
        ct.classification_train_loop(classifier_filename=ckpt, device=DEVICE, num_epochs=HEADFIT_EPOCHS, target_only=(mode == "target_only"),
                                     use_alignment=(mode == "aligned"), min_delta_se=1.0, body_lr_scale=scale)
    history = ct.last_history
    _, after = ct.evaluate_model(DEVICE, test=True)
    test = embed(clf, data.cls["test"], unet=unet if mode == "aligned" else None)
    res = {"mode": mode, "variant": variant, "body_lr_scale": scale, "frozen": frozen, "labels": labels, "seed": seed, "target_test_before": before, "target_test_after": after,
           "source_test_raw_after": accuracy(test, "source"), "aligned_test_after": accuracy(test, "aligned") if mode == "aligned" else None,
           "best_val": max(h["val_acc"] for h in history), "seconds": time.time() - t0,
           "history": [{k: h[k] for k in ("epoch", "train_loss", "val_acc")} for h in history]}
    json.dump(res, open(out_path, "w"))
    runlog.finish("completed")
    os.remove(ckpt) if os.path.exists(ckpt) else None
    print(f"[headfit {variant} {mode} {frozen} l{labels} s{seed}] target test {before*100:.1f}% -> {after*100:.1f}%", flush=True)
    return res


def headfit_tasks(cfg, variants=("head",)):
    """(mode, job, variant): 'aligned' for every finished UNet; the two controls once for every frozen model (frozen, labels, seed).
    The unfrozen-body variants only run for the UNets in VARIANT_JOBS (and the controls of their frozen models)."""
    tasks, seen = [], set()
    for variant in variants:
        for j in all_jobs(cfg):
            if not os.path.exists(result_path(cfg, j)):
                continue
            if variant != "head" and (j["group"], j["name"]) not in VARIANT_JOBS | {("labels", f"n{label_ablation(cfg)[0]}")}:
                continue
            tasks.append(("aligned", j, variant))
            key = (j["frozen"], j["labels"], j["seed"], variant)
            if key not in seen:
                seen.add(key)
                tasks += [("raw", j, variant), ("target_only", j, variant)]
    return tasks


def _task_out(cfg, mode, j, variant="head"):
    return headfit_path(cfg, j["id"], variant) if mode == "aligned" else control_path(cfg, j["frozen"], j["labels"], j["seed"], mode, variant)


@cli.command("headfit-task")
@click.option("--config", default=None)
@click.option("--mode", required=True)
@click.option("--id", "job_id", required=True)
@click.option("--variant", default="head")
def headfit_task_cmd(config, mode, job_id, variant):
    cfg = load_config(config)
    j = next(j for j in all_jobs(cfg) if j["id"] == job_id)
    out = _task_out(cfg, mode, j, variant)
    if os.path.exists(out):
        return
    unet_dir = os.path.dirname(result_path(cfg, j)) if mode == "aligned" else None
    head_fit(cfg, j["frozen"], j["labels"], j["seed"], mode, unet_dir, out, variant)


@cli.command("headfit")
@click.option("--config", default=None)
@click.option("--parallel", default=4)
@click.option("--variants", default="head", help="comma separated: head (body frozen), body01, body001 (body trains at that fraction of the lr)")
def headfit_cmd(config, parallel, variants):
    """Fine-tune the head for every finished UNet (and the two controls), after `run`."""
    cfg = load_config(config)
    cfg_path = config or os.path.join(HERE, "config.yaml")
    pending = [t for t in headfit_tasks(cfg, tuple(variants.split(","))) if not os.path.exists(_task_out(cfg, *t[:2], t[2]))]
    print(f"{len(pending)} head fits to run, {parallel} at a time", flush=True)
    log_dir = os.path.join(cfg["results_root"], SUITE_DIR, "_logs")
    os.makedirs(log_dir, exist_ok=True)

    def go(task):
        m, j, v = task
        with open(os.path.join(log_dir, f"headfit{_suffix(v)}_{m}_{j['id']}.txt"), "w") as log:
            r = subprocess.run([sys.executable, __file__, "headfit-task", "--config", cfg_path, "--mode", m, "--id", j["id"], "--variant", v],
                               stdout=log, stderr=subprocess.STDOUT)
        print(("ok    " if r.returncode == 0 else "FAILED"), v, m, j["id"], flush=True)
        return r.returncode

    with ThreadPoolExecutor(parallel) as ex:
        codes = list(ex.map(go, pending))
    print("failed:", sum(c != 0 for c in codes), "of", len(codes))


# ---- diagnostic: does the translated source carry label information that transfers to the real target? ----
SCRATCH_MODES = ("target_only", "raw_only", "aligned_only", "target_raw", "target_aligned")
SCRATCH_EPOCHS = 100


def scratch_path(cfg, seed, mode):
    return os.path.join(cfg["results_root"], SUITE_DIR, "scratch", f"s{seed}_{mode}.json")


def scratch_fit(cfg, seed, mode):
    """
    A fresh, randomly initialised classifier (no frozen model, whole network trains) fit on
      target_only: target images        raw_only: raw source           aligned_only: translated source (UNet applied each epoch, noise redrawn)
      target_raw / target_aligned: the target images plus the raw / translated source.
    The UNet is the main job's for this seed. Always tested on the real target; the epoch is picked on target validation accuracy
    (the same selection the head fits use, so this is the best case for how well the source images transfer).
    """
    import figures
    import torch
    import torch.nn as nn
    j = next(j for j in all_jobs(cfg) if (j["group"], j["name"], j["seed"]) == ("seeds", "main", seed))
    c = cfg_for_labels(cfg, j["labels"])
    data = Data(c, seed)
    seed_everything(seed)
    clf = build_classifier(c).to(DEVICE)
    unet = figures._load_unet(cfg, os.path.dirname(result_path(cfg, j))).to(DEVICE).eval() if "aligned" in mode else None
    lr, wd = c.get("classifier_lr", 1e-2), 1e-5
    if c.get("classifier_optimizer") == "adamw":
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.SGD(clf.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=1, eta_min=1e-8)
    crit = nn.CrossEntropyLoss()

    def batch(t, sr, lab):
        sr = sr.to(DEVICE)
        if unet is not None:
            with torch.no_grad():
                sr = unet(sr)[-1].detach()
        t = t.to(DEVICE)
        if mode == "target_only":
            return t, lab
        if mode.endswith("_only"):
            return sr, lab
        return torch.cat((t, sr)), lab.repeat(2)

    @torch.no_grad()
    def target_acc(loader):
        clf.eval()
        hit = n = 0
        for t, _, lab in loader:
            hit += (clf(t.to(DEVICE))[-1].argmax(1).cpu() == lab.long()).sum().item()
            n += len(lab)
        return hit / n

    best, best_state, history, t0 = -1.0, None, [], time.time()
    for epoch in range(SCRATCH_EPOCHS):
        clf.train()
        total = 0.0
        for t, sr, lab in data.cls["train"]:
            x, y = batch(t, sr, lab.long().to(DEVICE))
            opt.zero_grad()
            loss = crit(clf(x)[-1], y)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        val = target_acc(data.cls["val"])
        history.append({"epoch": epoch + 1, "train_loss": total, "val_acc": val})
        if val > best:
            best, best_state = val, copy.deepcopy(clf.state_dict())
    clf.load_state_dict(best_state)
    res = {"mode": mode, "seed": seed, "labels": j["labels"], "target_test": target_acc(data.cls["test"]), "best_val": best,
           "seconds": time.time() - t0, "history": history}
    os.makedirs(os.path.dirname(scratch_path(cfg, seed, mode)), exist_ok=True)
    json.dump(res, open(scratch_path(cfg, seed, mode), "w"))
    print(f"[scratch {mode} s{seed}] target test {res['target_test']*100:.1f}%  (val {best*100:.1f}%)", flush=True)
    return res


@cli.command("scratch-task")
@click.option("--config", default=None)
@click.option("--mode", required=True)
@click.option("--seed", type=int, required=True)
def scratch_task_cmd(config, mode, seed):
    cfg = load_config(config)
    if not os.path.exists(scratch_path(cfg, seed, mode)):
        scratch_fit(cfg, seed, mode)


@cli.command("scratch")
@click.option("--config", default=None)
@click.option("--parallel", default=4)
@click.option("--seeds", default=None, help="comma separated; default: the seeds that have a finished main job")
def scratch_cmd(config, parallel, seeds):
    """Train fresh classifiers on target / raw source / translated source mixes and test them on the real target, after `run`."""
    cfg = load_config(config)
    cfg_path = config or os.path.join(HERE, "config.yaml")
    seed_list = [int(x) for x in seeds.split(",")] if seeds else sorted({j["seed"] for j in all_jobs(cfg)
                                                                             if (j["group"], j["name"]) == ("seeds", "main") and os.path.exists(result_path(cfg, j))})
    pending = [(sd, m) for sd in seed_list for m in SCRATCH_MODES if not os.path.exists(scratch_path(cfg, sd, m))]
    print(f"{len(pending)} scratch fits to run, {parallel} at a time", flush=True)
    log_dir = os.path.join(cfg["results_root"], SUITE_DIR, "_logs")
    os.makedirs(log_dir, exist_ok=True)

    def go(task):
        sd, m = task
        with open(os.path.join(log_dir, f"scratch_{m}_s{sd}.txt"), "w") as log:
            r = subprocess.run([sys.executable, __file__, "scratch-task", "--config", cfg_path, "--mode", m, "--seed", str(sd)],
                               stdout=log, stderr=subprocess.STDOUT)
        print(("ok    " if r.returncode == 0 else "FAILED"), m, sd, flush=True)
        return r.returncode

    with ThreadPoolExecutor(parallel) as ex:
        codes = list(ex.map(go, pending))
    print("failed:", sum(c != 0 for c in codes), "of", len(codes))


@cli.command("figures")
@click.option("--config", default=None)
def figures_cmd(config):
    import figures
    figures.make_all(load_config(config), all_jobs(load_config(config)), result_path)


if __name__ == "__main__":
    cli()
