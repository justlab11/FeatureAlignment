"""Figures and tables for the suite (called by `suite.py figures`). Every figure is written to <results_root>/suite/figures/."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN, RED, GRAY = "#2563eb", "#ea7317", "#2a9d5c", "#d6336c", "#8a8f98"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight"})


class Results:
    def __init__(self, cfg, jobs, result_path):
        self.cfg, self.rows = cfg, {}
        for j in jobs:
            p = result_path(cfg, j)
            if os.path.exists(p):
                self.rows[(j["group"], j["name"], j["seed"])] = json.load(open(p))
        self.main_span = cfg.get("main_span", 4)
        self.seeds = sorted({k[2] for k in self.rows})
        self.first = self.seeds[0] if self.seeds else None

    def get(self, group, name, seed):
        return self.rows.get((group, name, seed))

    def main(self, seed):
        return self.rows.get(("seeds", "main", seed))

    def series(self, group, name, key):
        """values (in %) over seeds for a metric key; missing seeds are skipped"""
        out = []
        for s in self.seeds:
            r = self.get(group, name, s) if (group, name) != ("seeds", "main") else self.main(s)
            if r is not None:
                out.append(r[key] * 100 if key in ("aligned_source_test_acc", "knn_aligned") else r["reference"][key] * 100)
        return np.array(out)


def _be(cfg):
    import suite
    return suite.base_epochs(cfg)


def _labs(cfg):
    import suite
    return suite.label_ablation(cfg)


def _out(cfg):
    import suite
    d = os.path.join(cfg["results_root"], suite.SUITE_DIR, "figures")
    os.makedirs(d, exist_ok=True)
    return d


def _save(fig, cfg, name):
    path = os.path.join(_out(cfg), name)
    fig.savefig(path + ".png"); fig.savefig(path + ".pdf"); plt.close(fig)
    print("wrote", path + ".png")


def _title(cfg):
    return f"{cfg['classifier_model']}   target {cfg['target']['name']} ({cfg['target']['train']} labels)  ->  source {cfg['source']['name']}"


def _dots(ax, x, vals, color, width=0.55, label=None, fmt="{:.0f}", pad=1.5):
    if len(vals) == 0:
        return
    ax.bar(x, vals.mean(), width, color=color, alpha=0.35, label=label)
    ax.scatter(np.full(len(vals), x) + np.linspace(-0.1, 0.1, len(vals)), vals, s=26, color=color, zorder=3, edgecolor="white", linewidth=0.6)
    ax.errorbar(x, vals.mean(), vals.std(), color=color, capsize=3, zorder=2)
    ax.text(x, vals.mean() + (vals.std() if len(vals) > 1 else 0) + pad, fmt.format(vals.mean()), ha="center", fontsize=9)


def _refs(ax, R, with_raw=True):
    ref_t = R.series("seeds", "main", "target_test_acc")
    ref_r = R.series("seeds", "main", "source_test_acc_raw")
    if len(ref_t):
        ax.axhline(ref_t.mean(), color="k", ls="--", lw=1, label="target images (upper reference)")
    if with_raw and len(ref_r):
        ax.axhline(ref_r.mean(), color=GRAY, ls=":", lw=1.2, label="raw source")


# ---------------------------------------------------------------------------------------------------------------------
# part 1
# ---------------------------------------------------------------------------------------------------------------------
def part1(R):
    cfg = R.cfg
    # 1a seeds
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, name in ((axes[0], "aligned_source_test_acc", "Frozen model's accuracy on the source\n(test, %)"),
                          (axes[1], "knn_aligned", "Cross-domain kNN: target -> source\n(validation, %)")):
        raw = R.series("seeds", "main", "source_test_acc_raw" if key == "aligned_source_test_acc" else "knn_raw")
        _dots(ax, 0, raw, GRAY); _dots(ax, 1, R.series("seeds", "main", key), BLUE)
        if key == "aligned_source_test_acc":
            _refs(ax, R, with_raw=False)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["raw source", "UNet-translated\nsource"]); ax.set_ylabel(name); ax.set_ylim(0, 100)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Does the UNet move the source toward the target?  {len(R.seeds)} seeds, span {R.main_span}, {_be(cfg)} epochs\n{_title(cfg)}", fontsize=10)
    _save(fig, cfg, "fig1a_seeds")

    # 1b convergence
    runs = [R.get("convergence", "e100", R.first), R.main(R.first), R.get("convergence", "e2000", R.first)]
    runs = [(r["job"]["epochs"], r) for r in runs if r is not None]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for (e, r), c in zip(runs, (ORANGE, BLUE, GREEN)):
        h = r["history"]
        axes[0].plot([x["epoch"] for x in h], [x["val_loss"] for x in h], color=c, label=f"{e} epochs")
    axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("alignment loss (validation)")
    axes[0].set_title("Loss while training (each run has its own LR schedule)"); axes[0].legend()
    if runs:
        es = [e for e, _ in runs]
        axes[1].plot(es, [r["aligned_source_test_acc"] * 100 for _, r in runs], "o-", color=BLUE, label="frozen model on translated source")
        axes[1].plot(es, [r["knn_aligned"] * 100 for _, r in runs], "s--", color=ORANGE, label="cross-domain kNN")
        _refs(axes[1], R)
        axes[1].set_xscale("log"); axes[1].set_xlabel("training epochs (budget)"); axes[1].set_ylabel("%"); axes[1].set_ylim(0, 100)
        axes[1].set_title("Result against budget"); axes[1].legend(fontsize=8)
        axes[2].bar([str(e) for e in es], [r["seconds"] / 60 for _, r in runs], color=GRAY, alpha=0.6)
        axes[2].set_ylabel("minutes (shared GPU, not exact)"); axes[2].set_xlabel("epochs"); axes[2].set_title("Cost")
    fig.suptitle(f"How long does the alignment need?  seed {R.first}, span {R.main_span}\n{_title(cfg)}", fontsize=10)
    _save(fig, cfg, "fig1b_convergence")

    # 1c span sweep
    spans = {}
    for sp in range(64):
        r = R.main(R.first) if sp == R.main_span else R.get("spans", f"span{sp}", R.first)
        if r is not None:
            spans[sp] = r
    if spans:
        xs = sorted(spans)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.1]})
        axes[0].plot(xs, [spans[s]["aligned_source_test_acc"] * 100 for s in xs], "o-", color=BLUE, label="frozen model on translated source")
        axes[0].plot(xs, [spans[s]["knn_aligned"] * 100 for s in xs], "s--", color=ORANGE, label="cross-domain kNN")
        _refs(axes[0], R)
        axes[0].set_xlabel("span: first aligned layer (aligned: this layer to the last; 0 = input)"); axes[0].set_ylabel("%"); axes[0].set_ylim(0, 100)
        axes[0].legend(fontsize=8); axes[0].set_title("Result by span")
        nl = len(next(iter(spans.values()))["divergence_raw"])
        ratio = np.array([[spans[s]["divergence_aligned"][l] / max(spans[s]["divergence_raw"][l], 1e-12) for l in range(nl)] for s in xs])
        im = axes[1].imshow(np.clip(ratio, 0, 1.5), cmap="RdYlGn_r", vmin=0, vmax=1.5, aspect="auto")
        axes[1].set_yticks(range(len(xs))); axes[1].set_yticklabels([f"span {s}" for s in xs]); axes[1].set_xticks(range(nl)); axes[1].set_xlabel("layer")
        axes[1].grid(False); fig.colorbar(im, ax=axes[1], label="divergence after / before (1 = unchanged, <1 = closer)")
        for i in range(len(xs)):
            for l in range(nl):
                axes[1].text(l, i, f"{ratio[i, l]:.2f}", ha="center", va="center", fontsize=7)
        axes[1].set_title("Which layers actually got closer (validation divergence)")
        fig.suptitle(f"Which layers should be aligned?  seed {R.first}, {_be(cfg)} epochs\n{_title(cfg)}", fontsize=10)
        _save(fig, cfg, "fig1c_spans")


# ---------------------------------------------------------------------------------------------------------------------
# part 2
# ---------------------------------------------------------------------------------------------------------------------
def _panel(ax, R, entries, title, ylabel=True, key="aligned_source_test_acc", raw_markers=False):
    """entries: [(label, group, name, color)]; points are seeds"""
    entries = [e for e in entries if len(R.series(e[1], e[2], key))]   # settings that were not run are left out
    for x, (label, group, name, color) in enumerate(entries):
        _dots(ax, x, R.series(group, name, key), color)
        if raw_markers:
            raw = R.series(group, name, "source_test_acc_raw")
            if len(raw):
                ax.scatter([x], [raw.mean()], marker="_", s=420, color="k", zorder=4, label="raw source (this frozen model)" if x == 0 else None)
    ax.set_xticks(range(len(entries))); ax.set_xticklabels([e[0] for e in entries]); ax.set_title(title, fontsize=10); ax.set_ylim(0, 100)
    if ylabel:
        ax.set_ylabel("frozen model's accuracy on translated source (test, %)")


def part2(R):
    cfg = R.cfg
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    _panel(axes[0], R, [("target-only", "seeds", "main", BLUE), ("target+source", "frozen", "mixed", ORANGE), ("contrastive", "frozen", "contrast", GREEN)],
           "Which model is frozen", raw_markers=True)
    _refs(axes[0], R, with_raw=False)
    _panel(axes[1], R, [("ebsw", "seeds", "main", BLUE), ("sliced"+chr(10)+"Wasserstein", "loss", "sw", ORANGE), ("Gaussian"+chr(10)+"MMD", "loss", "mmd", GREEN)], "Divergence", ylabel=False)
    _panel(axes[2], R, [("sum over span", "seeds", "main", BLUE), ("mean over span", "weighting", "mean", ORANGE)], "Layer weighting", ylabel=False)
    lo, hi = _labs(cfg)
    ent = [(str(lo), "labels", f"n{lo}", ORANGE), (str(cfg["target"]["train"]), "seeds", "main", BLUE), (str(hi), "labels", f"n{hi}", GREEN)]
    _panel(axes[3], R, ent, "Labelled target images (updates matched)", ylabel=False)
    for ax in axes[1:]:
        _refs(ax, R, with_raw=False)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"What drives the alignment?  {len(R.seeds)} seeds, span {R.main_span}, {_be(cfg)} epochs (dots = seeds, bar = mean)\n{_title(cfg)}", fontsize=10)
    fig.tight_layout()
    _save(fig, cfg, "fig2_ablations")

    # the label panel needs its own references: the target-only accuracy changes with the number of labels
    pre = []
    for lab, sub in ((lo, f"labels_{lo}"), (cfg["target"]["train"], ""), (hi, f"labels_{hi}")):
        accs = []
        for s in R.seeds:
            p = os.path.join(cfg["results_root"], sub, f"seed_{s}", "metrics_suite.json" if sub else "metrics.json")
            if os.path.exists(p):
                m = json.load(open(p))
                m = m.get("metrics", m)
                if "target" in m:
                    accs.append(m["target"]["target_test_acc"] * 100)
        pre.append((lab, np.array(accs)))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labs = sorted([lo, cfg["target"]["train"], hi])
    names = {lo: ("labels", f"n{lo}"), hi: ("labels", f"n{hi}"), cfg["target"]["train"]: ("seeds", "main")}
    for lab in labs:
        ax.scatter([lab] * len(R.series(*names[lab], "aligned_source_test_acc")), R.series(*names[lab], "aligned_source_test_acc"), color=BLUE, s=24)
    mean_al = [R.series(*names[l], "aligned_source_test_acc").mean() if len(R.series(*names[l], "aligned_source_test_acc")) else np.nan for l in labs]
    ax.plot(labs, mean_al, "o-", color=BLUE, label="frozen model on translated source")
    ax.plot([l for l, a in pre if len(a)], [a.mean() for l, a in pre if len(a)], "k--", label="same model on target images")
    ax.set_xscale("log"); ax.set_xlabel("labelled target images"); ax.set_ylabel("test accuracy (%)"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
    ax.set_title(f"Labels: translated source vs the model it is aligned to\n{_title(cfg)}", fontsize=9)
    _save(fig, cfg, "fig2b_labels")


# ---------------------------------------------------------------------------------------------------------------------
# part 3
# ---------------------------------------------------------------------------------------------------------------------
def part3(R):
    cfg = R.cfg
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, key, ylab in ((axes[0], "aligned_source_test_acc", "frozen model's accuracy on the source (test, %)"), (axes[1], "knn_aligned", "cross-domain kNN (validation, %)")):
        _panel(ax, R, [("class-conditioned\n(pure-class batches)", "seeds", "main", BLUE), ("not conditioned\n(mixed batches)", "conditioning", "none", ORANGE)], "", ylabel=False, key=key)
        ax.set_ylabel(ylab)
        if key == "aligned_source_test_acc":
            _refs(ax, R)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Does the alignment need class labels?  {len(R.seeds)} seeds, span {R.main_span}, same updates and batch size\n{_title(cfg)}", fontsize=10)
    _save(fig, cfg, "fig3_conditioning")


# ---------------------------------------------------------------------------------------------------------------------
# t-SNE and example images from the saved UNets
# ---------------------------------------------------------------------------------------------------------------------
def _load_unet(cfg, run_dir):
    import checkpoints
    from common import build_unet
    kind = "base"
    rj = os.path.join(run_dir, "result.json")
    if os.path.exists(rj):
        kind = json.load(open(rj))["job"].get("unet", "base")
    unet = build_unet(cfg, kind)
    checkpoints.load(unet, os.path.join(run_dir, "models", "unet.pt"))
    return unet


def _frozen(cfg, seed):
    import checkpoints
    from common import DEVICE, build_classifier
    clf = build_classifier(cfg)
    checkpoints.load(clf, os.path.join(cfg["results_root"], f"seed_{seed}", "models", "target.pt"))
    return clf.to(DEVICE).eval()


def tsne_and_examples(R, entries, name, seed=None):
    """entries: [(title, (group, name) of a job)] -> one joint t-SNE (target, raw source, each translated source) and an image grid."""
    import torch
    from sklearn.manifold import TSNE
    from common import DEVICE, Data, embed
    cfg = R.cfg
    seed = seed or R.first
    data = Data(cfg, seed)
    clf = _frozen(cfg, seed)
    from suite import result_path
    n = min(cfg["tsne"]["points_per_domain"], 1000)
    raw = embed(clf, data.cls["val"])
    lab = raw["labels"][:n]
    sets = [("Raw source", raw["source_emb"][:n])]
    unets = []
    for title, (g, nm) in entries:
        r = R.main(seed) if (g, nm) == ("seeds", "main") else R.get(g, nm, seed)
        if r is None:
            continue
        unet = _load_unet(cfg, os.path.dirname(result_path(cfg, r["job"]))).to(DEVICE).eval()
        unets.append((title, unet))
        sets.append((title, embed(clf, data.cls["val"], unet=unet)["aligned_emb"][:n]))
    emb = np.concatenate([raw["target_emb"][:n]] + [e for _, e in sets])
    xy = TSNE(n_components=2, perplexity=cfg["tsne"]["perplexity"], init="pca", random_state=0).fit_transform(emb)
    t = xy[:n]
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, len(sets) + 1, figsize=(5.6 * (len(sets) + 1), 5.8), sharex=True, sharey=True)
    for ax, (title, o) in zip(axes, [("Target only", None)] + [(s[0], xy[n * (i + 1): n * (i + 2)]) for i, s in enumerate(sets)]):
        for c in range(10):
            m = lab == c
            ax.scatter(*t[m].T, s=12, color=colors(c), marker="o", alpha=0.8, label=str(c))
            if o is not None:
                ax.scatter(*o[m].T, s=20, color=colors(c), marker="x", alpha=0.8)
        ax.set_title(title, fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axes[0].legend(title="class", loc="lower left", fontsize=7, ncol=2, markerscale=1.4)
    fig.suptitle(f"Frozen target-only model, penultimate layer, one shared t-SNE (o = target, x = source)   seed {seed}\n{_title(cfg)}", fontsize=10)
    _save(fig, cfg, name + "_tsne")

    # image grid: two per class
    picked = {c: [] for c in range(10)}
    for tg, sr, lb in data.cls["val"]:
        for a, b, l in zip(tg, sr, lb.tolist()):
            if len(picked[l]) < 2:
                picked[l].append((a, b))
        if all(len(v) == 2 for v in picked.values()):
            break
    cols = [(c, a, b) for c in range(10) for a, b in picked[c]]
    tgt, src = torch.stack([a for _, a, _ in cols]), torch.stack([b for _, _, b in cols])
    rows = [("Target", tgt)]
    with torch.no_grad():
        for title, unet in unets:
            rows.append((title, unet(src.to(DEVICE))[-1].cpu().clamp(0, 1)))
    rows.append(("Source (original)", src))
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(len(cols) * 0.9, len(rows) * 1.0 + 0.6))
    for i, (title, imgs) in enumerate(rows):
        for j in range(len(cols)):
            axes[i, j].imshow(imgs[j].permute(1, 2, 0).numpy()); axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
            if i == 0:
                axes[i, j].set_title(str(cols[j][0]), fontsize=9)
        axes[i, 0].set_ylabel(title.replace(", ", "\n").replace(" (", "\n("), fontsize=8)
    fig.suptitle("Same source images in every row but the first (class above each column)", fontsize=10)
    _save(fig, cfg, name + "_examples")



# ---------------------------------------------------------------------------------------------------------------------
# part 4: head fine-tuning on target + translated source, tested on the target test set
# ---------------------------------------------------------------------------------------------------------------------
def _job_of(R, group, name, seed):
    return R.main(seed) if (group, name) == ("seeds", "main") else R.get(group, name, seed)


def _hf_file(R, group, name, seed, mode, variant="head"):
    import suite
    r = _job_of(R, group, name, seed)
    if r is None:
        return None
    j = r["job"]
    p = suite.headfit_path(R.cfg, j["id"], variant) if mode == "aligned" else suite.control_path(R.cfg, j["frozen"], j["labels"], j["seed"], mode, variant)
    return json.load(open(p)) if os.path.exists(p) else None


def hf(R, group, name, which, variant="head"):
    """over seeds, in %: 'before' (the frozen model), 'aligned' (head fit on target + translated source), 'raw', 'target_only'"""
    out = []
    for s in R.seeds:
        d = _hf_file(R, group, name, s, "aligned" if which in ("before", "aligned") else which, variant)
        if d is not None:
            out.append(d["target_test_before" if which == "before" else "target_test_after"] * 100)
    return np.array(out)


def part4(R):
    cfg = R.cfg
    main = ("seeds", "main")
    bars = [("frozen model\n(before)", "before", GRAY), ("head fit,\ntarget only", "target_only", GREEN),
            ("head fit, target\n+ raw source", "raw", ORANGE), ("head fit, target\n+ translated source", "aligned", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.1, 1]})
    for x, (label, which, color) in enumerate(bars):
        _dots(axes[0], x, hf(R, *main, which), color)
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels([b[0] for b in bars], fontsize=8.5); axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("target test accuracy (%)"); axes[0].set_title(f"After fine-tuning the classifier head ({len(R.seeds)} seeds)")
    for (label, which, color) in bars[1:]:
        d = _hf_file(R, *main, R.first, "aligned" if which == "aligned" else which)
        if d:
            axes[1].plot([h["epoch"] for h in d["history"]], [h["val_acc"] * 100 for h in d["history"]], color=color, label=label.replace(chr(10), " "))
    axes[1].set_xlabel("head-fit epoch"); axes[1].set_ylabel("target validation accuracy (%)"); axes[1].legend(fontsize=8)
    axes[1].set_title(f"Head-fit curves, seed {R.first}")
    fig.suptitle(f"Does translated source help the classifier?  span {R.main_span}, UNet {_be(cfg)} epochs, body frozen, head fit 100 epochs\n{_title(cfg)}", fontsize=10, y=1.06)
    _save(fig, cfg, "fig4a_headfit")

    entries = [("main", *main), ("mixed", "frozen", "mixed"), ("contrast", "frozen", "contrast"), ("sw", "loss", "sw"), ("mmd", "loss", "mmd"),
               ("mean", "weighting", "mean"), ("nlo", "labels", f"n{_labs(cfg)[0]}"), ("nhi", "labels", f"n{_labs(cfg)[1]}"), ("no cond.", "conditioning", "none")]
    names = {"main": "main\n(target-only\nfrozen)", "mixed": "frozen:\ntarget+source", "contrast": "frozen:\ncontrastive", "sw": "sliced\nWasserstein",
             "mmd": "Gaussian\nMMD", "mean": "mean over\nspan", "nlo": f"{_labs(cfg)[0]} labels", "nhi": f"{_labs(cfg)[1]} labels", "no cond.": "not class-\nconditioned"}
    entries = [e for e in entries if _job_of(R, e[1], e[2], R.first) is not None]   # settings that were not run
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    for x, (key, g, n) in enumerate(entries):
        _dots(ax, x, hf(R, g, n, "aligned"), BLUE, width=0.6)
        for which, color, marker in (("before", "k", "_"), ("raw", ORANGE, "_"), ("target_only", GREEN, "_")):
            v = hf(R, g, n, which)
            if len(v):
                ax.scatter([x], [v.mean()], marker=marker, s=520, color=color, zorder=4, linewidths=2.2,
                           label={"before": "frozen model, before", "raw": "head fit + raw source", "target_only": "head fit, target only"}[which] if x == 0 else None)
    ax.set_xticks(range(len(entries))); ax.set_xticklabels([names[e[0]] for e in entries], fontsize=8); ax.set_ylim(0, 100)
    ax.set_ylabel("target test accuracy (%)"); ax.set_title("Bars: head fit on target + translated source (dots = seeds).  Marks: reference points")
    ax.legend(fontsize=8, loc="lower left", ncol=3)
    ax = axes[1]
    spans = {}
    for sp in range(64):
        r = R.main(R.first) if sp == R.main_span else R.get("spans", f"span{sp}", R.first)
        if r is not None:
            spans[sp] = _hf_file(R, "seeds", "main", R.first, "aligned") if sp == R.main_span else _hf_file(R, "spans", f"span{sp}", R.first, "aligned")
    xs = [s for s in sorted(spans) if spans[s]]
    if xs:
        ax.plot(xs, [spans[s]["target_test_after"] * 100 for s in xs], "o-", color=BLUE, label="head fit + translated source")
        ax.axhline(spans[xs[0]]["target_test_before"] * 100, color="k", ls="--", lw=1, label="frozen model, before")
        c = _hf_file(R, *main, R.first, "raw")
        if c:
            ax.axhline(c["target_test_after"] * 100, color=ORANGE, ls=":", lw=1.5, label="head fit + raw source")
        ax.set_xlabel("span (first aligned layer)"); ax.set_ylabel("target test accuracy (%)"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
        ax.set_title(f"By span, seed {R.first}")
    fig.suptitle(f"Head fit on target + translated source for every UNet setting\n{_title(cfg)}", fontsize=10, y=1.05)
    _save(fig, cfg, "fig4b_headfit_settings")

def part6(R):
    """Does letting the classifier body train in the head fit make translated source more useful?"""
    import suite
    settings = [("main", "seeds", "main"), ("2000 epochs", "convergence", "e2000"), (f"{_labs(R.cfg)[0]} labels", "labels", f"n{_labs(R.cfg)[0]}")]
    variants = [("head", "body frozen"), ("body001", "body at 0.01 x lr"), ("body01", "body at 0.1 x lr")]
    series = [("target only", "target_only", GREEN), ("+ raw source", "raw", ORANGE), ("+ translated source", "aligned", BLUE)]
    fig, axes = plt.subplots(1, len(settings), figsize=(5.2 * len(settings), 4.5), sharey=True)
    for ax, (title, g, n) in zip(axes, settings):
        for vi, (v, vlabel) in enumerate(variants):
            for si, (label, which, color) in enumerate(series):
                vals = hf(R, g, n, which, v)
                x = vi + (si - 1) * 0.27
                if len(vals):
                    ax.bar(x, vals.mean(), 0.25, color=color, label=label if vi == 0 else None)
                    ax.scatter([x] * len(vals), vals, color="k", s=8, zorder=3)
            b = hf(R, g, n, "before", "head")
        if len(b):
            ax.axhline(b.mean(), color="k", ls="--", lw=1, label="frozen model, before")
        ax.set_xticks(range(len(variants))); ax.set_xticklabels([v[1] for v in variants], fontsize=8.5)
        ax.set_title(f"{title}  ({len(hf(R, g, n, 'aligned', 'head'))} seed{'s' if len(R.seeds) > 1 and g == 'seeds' or g == 'labels' else ''})", fontsize=10)
    axes[0].set_ylabel("target test accuracy (%)"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Head fit with the classifier body also training (BatchNorm statistics fixed), 100 epochs\n{_title(R.cfg)}", fontsize=10, y=1.05)
    _save(fig, R.cfg, "fig6_bodyfit")


def part7(R):
    """Noise at every decoder scale (learned / fixed blend weights) against the stock UNet (noise at the bottleneck only)."""
    import torch
    from common import DEVICE, Data, noise_diversity
    from suite import result_path
    cfg = R.cfg
    arms = [("stock\n(bottleneck noise)", "seeds", "main", GRAY), ("noise at every scale,\nlearned weights", "noise", "multi", BLUE),
            ("noise at every scale,\nfixed weights", "noise", "multi_fixed", ORANGE),
            ("coarse noise (2-16 px),\nlearned weights", "noise", "coarse", GREEN), ("coarse noise (2-16 px),\nfixed weights", "noise", "coarse_fixed", RED)]
    if not any(R.get(g, n, R.first) for _, g, n, _ in arms[1:]):
        return
    data = Data(cfg, R.first)

    def job(g, n, s):
        return R.main(s) if (g, n) == ("seeds", "main") else R.get(g, n, s)

    def diversity(g, n, s):
        r = job(g, n, s)
        if r is None:
            return None
        if "noise" in r:
            return r["noise"]
        return noise_diversity(_load_unet(cfg, os.path.dirname(result_path(cfg, r["job"]))), data.cls["val"])

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
    for x, (label, g, n, color) in enumerate(arms):
        _dots(axes[0], x, R.series(g, n, "aligned_source_test_acc"), color)
        _dots(axes[1], x, hf(R, g, n, "aligned"), color)
        divs = [d for d in (diversity(g, n, s_) for s_ in R.seeds) if d]
        if divs:
            _dots(axes[2], x, np.array([d["noise_std"] / d["image_std"] for d in divs]), color, fmt="{:.2f}", pad=0.02)
            _dots(axes[3], x, np.array([np.mean(d["noise_share"]) for d in divs]) * 100, color)
    to = hf(R, "seeds", "main", "target_only")
    bf = hf(R, "seeds", "main", "before")
    if len(to):
        axes[1].axhline(to.mean(), color=GREEN, ls="--", lw=1, label="head fit, target only")
    if len(bf):
        axes[1].axhline(bf.mean(), color="k", ls=":", lw=1, label="frozen model, before")
    axes[1].legend(fontsize=8, loc="lower left")
    titles = ["Frozen model on translated source (%)", "Target test accuracy after head fit (%)",
              "Variation from noise alone\n(pixel std over noise / over images)", "Noise share of the blend (%, mean over scales)"]
    for ax, t in zip(axes, titles):
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([a[0] for a in arms], fontsize=7, rotation=20, ha="right"); ax.set_title(t, fontsize=9.5)
    axes[0].set_ylim(0, 100); axes[1].set_ylim(0, 100)
    fig.suptitle(f"Does more noise in the UNet make the translation more varied, and does the head fit gain from it?  {len(R.seeds)} seeds, span {R.main_span}\n{_title(cfg)}", fontsize=10, y=1.06)
    _save(fig, cfg, "fig7_noise")

    # the same source images through each UNet, twice (two noise draws)
    picked = {}
    for tg, sr, lb in data.cls["val"]:
        for a, b, l in zip(tg, sr, lb.tolist()):
            picked.setdefault(l, (a, b))
        if len(picked) == 10:
            break
    classes = sorted(picked)
    rows = [("Target", [picked[c][0] for c in classes]), ("Source", [picked[c][1] for c in classes])]
    src = torch.stack([picked[c][1] for c in classes]).to(DEVICE)
    changes = []   # per arm: (label, two draws), for the difference figure
    for label, g, n, _ in arms:
        r = job(g, n, R.first)
        if r is None:
            continue
        u = _load_unet(cfg, os.path.dirname(result_path(cfg, r["job"]))).to(DEVICE).eval()
        draws = []
        for k in (1, 2):
            with torch.no_grad():
                out = u(src)[-1].cpu()
            draws.append(out)
            rows.append((label.replace(chr(10), " ") + f", draw {k}", list(out)))
        changes.append((label.replace(chr(10), " "), draws))

    # how much did the images change: per arm, the translated image, how far it moved from the source, and how far the two noise draws differ
    src_cpu = src.cpu()
    fig, axes = plt.subplots(1 + 3 * len(changes), 10, figsize=(14, 1.45 * (1 + 3 * len(changes))))
    diff_rows = [("Source", list(src_cpu), None)]
    for label, (d1, d2) in changes:
        diff_rows += [(label + chr(10) + "translated (draw 1)", list(d1.clamp(0, 1)), None),
                      (label + chr(10) + "|translated - source| (x3)", list((d1.clamp(0, 1) - src_cpu).abs().mean(1, keepdim=True).mul(3).clamp(0, 1)), "gray"),
                      (label + chr(10) + "|draw 1 - draw 2| (x10)", list((d1.clamp(0, 1) - d2.clamp(0, 1)).abs().mean(1, keepdim=True).mul(10).clamp(0, 1)), "gray")]
    for i, (label, ims, cmap) in enumerate(diff_rows):
        for j, im in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im.permute(1, 2, 0).numpy().squeeze(), cmap=cmap, vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if j == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7.5)
            if i == 0:
                ax.set_title(str(int(classes[j])), fontsize=9)
    fig.suptitle(f"How much the UNets change the image, and how much the noise alone changes it   seed {R.first}" + chr(10) + _title(cfg), fontsize=10)
    _save(fig, cfg, "fig7_noise_changes")
    fig, axes = plt.subplots(len(rows), 10, figsize=(14, 1.45 * len(rows)))
    for i, (label, ims) in enumerate(rows):
        for j, im in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im.clamp(0, 1).permute(1, 2, 0).numpy()); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if j == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
            if i == 0:
                ax.set_title(str(int(classes[j])), fontsize=9)
    fig.suptitle(f"Same source images through each UNet, two noise draws each   seed {R.first}\n{_title(cfg)}", fontsize=10)
    _save(fig, cfg, "fig7_noise_examples")


def span_strip(R, digit=3, seed=None, name=None):
    """Accuracy by span on top; below, one source image through each span's UNet, between the raw source and a target image."""
    import torch
    from common import DEVICE, Data
    cfg, seed = R.cfg, seed or R.first
    spans = {}
    for sp in range(64):
        g, n = (("seeds", "main") if sp == R.main_span else ("spans", f"span{sp}"))
        r = _job_of(R, g, n, seed)
        if r is not None:
            spans[sp] = (r, _hf_file(R, g, n, seed, "aligned"))
    if not spans:
        raise RuntimeError("no span jobs")
    data = Data(cfg, seed)
    pair = None
    for tg, sr, lb in data.cls["val"]:
        idx = (lb == digit).nonzero()
        if len(idx):
            pair = (tg[idx[0, 0]], sr[idx[0, 0]])
            break
    target, source = pair
    ref = spans[min(spans)][0]["reference"]
    xs = list(spans)
    cols = ["source"] + xs + ["target"]
    fig = plt.figure(figsize=(1.45 * len(cols) + 1.5, 6.4))
    gs = fig.add_gridspec(2, len(cols), height_ratios=[3.2, 1], hspace=0.12, wspace=0.05)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(range(1, len(xs) + 1), [spans[s][0]["aligned_source_test_acc"] * 100 for s in xs], "o-", color=ORANGE, label="frozen model on translated source")
    hx = [i + 1 for i, s in enumerate(xs) if spans[s][1]]
    ax.plot(hx, [spans[xs[i - 1]][1]["target_test_after"] * 100 for i in hx], "s-", color=BLUE, label="target test acc after head fit on target + translated source")
    ax.scatter([0], [ref["source_test_acc_raw"] * 100], color=GRAY, s=60, zorder=4)
    ax.scatter([len(cols) - 1], [ref["target_test_acc"] * 100], color=GREEN, s=60, zorder=4)
    ax.annotate(f"{ref['source_test_acc_raw'] * 100:.1f}%", (0, ref["source_test_acc_raw"] * 100), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.annotate(f"{ref['target_test_acc'] * 100:.1f}%", (len(cols) - 1, ref["target_test_acc"] * 100), textcoords="offset points", xytext=(0, 8), ha="center")
    tonly = _hf_file(R, "seeds", "main", seed, "target_only")
    if tonly:
        ax.axhline(tonly["target_test_after"] * 100, color=GREEN, ls="--", lw=1, label="head fit, target only")
    ax.set_xlim(-0.5, len(cols) - 0.5); ax.set_ylim(0, 100); ax.set_xticks([]); ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.1, 0.35))
    ax.set_title(f"Aligned span (first aligned layer) vs. accuracy, seed {seed}.  Source and target columns: frozen model on the full test set.\n{_title(cfg)}", fontsize=10)
    unets = []
    from suite import result_path
    for s in xs:
        r = spans[s][0]
        unets.append(_load_unet(cfg, os.path.dirname(result_path(cfg, r["job"]))).to(DEVICE).eval())
    imgs = [source] + [None] * len(xs) + [target]
    with torch.no_grad():
        for i, u in enumerate(unets):
            imgs[i + 1] = u(source[None].to(DEVICE))[-1][0].cpu()
    for c, (label, im) in enumerate(zip(["source"] + [f"span {s}" for s in xs] + ["target"], imgs)):
        a = fig.add_subplot(gs[1, c])
        a.imshow(im.clamp(0, 1).permute(1, 2, 0).numpy().squeeze(), cmap="gray" if im.shape[0] == 1 else None)
        a.set_xticks([]); a.set_yticks([]); a.grid(False); a.set_xlabel(label, fontsize=9)
        for sp_ in a.spines.values():
            sp_.set_visible(True)
    _save(fig, cfg, name or f"fig5_span_strip_digit{digit}")


# ---------------------------------------------------------------------------------------------------------------------
def table(R):
    """summary.md: every job's numbers, and per-group mean (std) over seeds"""
    lines = [f"# {_title(R.cfg)}", "", "| group | setting | seeds | frozen model acc on translated source (%) | kNN (%) | raw source acc (%) | target acc (%) | after head fit: translated source / raw source control / target only control (target test acc, %) |", "|---|---|---|---|---|---|---|---|"]
    seen = {}
    for (g, n, s) in sorted(R.rows):
        seen.setdefault((g, n), []).append(s)
    def f(v):
        return f"{v.mean():.1f} ({v.std():.1f})" if len(v) > 1 else (f"{v[0]:.1f}" if len(v) else "-")
    for (g, n), seeds in seen.items():
        a, k = R.series(g, n, "aligned_source_test_acc"), R.series(g, n, "knn_aligned")
        rw, tg = R.series(g, n, "source_test_acc_raw"), R.series(g, n, "target_test_acc")
        hf_cell = " / ".join(f(hf(R, g, n, m)) for m in ("aligned", "raw", "target_only"))
        lines.append(f"| {g} | {n} | {','.join(map(str, seeds))} | {f(a)} | {f(k)} | {f(rw)} | {f(tg)} | {hf_cell} |")
    path = os.path.join(_out(R.cfg), "summary.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", path)


def make_all(cfg, jobs, result_path):
    R = Results(cfg, jobs, result_path)
    if not R.rows:
        print("no results yet")
        return
    table(R)
    for fn in (part1, part2, part3, part4, part6, part7):
        try:
            fn(R)
        except Exception as e:   # a part with missing jobs should not stop the others
            print(f"{fn.__name__} skipped: {type(e).__name__}: {e}")
    for digit in (3, 7):
        try:
            span_strip(R, digit=digit)
        except Exception as e:
            print(f"span_strip skipped: {type(e).__name__}: {e}")
    try:
        tsne_and_examples(R, [("UNet, conditioned", ("seeds", "main"))] + ([("UNet, not conditioned", ("conditioning", "none"))] if R.get("conditioning", "none", R.first) else []), "fig_main")
    except Exception as e:
        print(f"t-SNE/examples skipped: {type(e).__name__}: {e}")
