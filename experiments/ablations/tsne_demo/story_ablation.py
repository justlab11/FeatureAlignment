"""
Builds results/story_ablation/: the figures behind the conclusions that are final so far (see that folder's story.md).
Reads the per-seed result files of every pair and architecture, so the comparisons are paired by seed.

    python experiments/ablations/tsne_demo/story_ablation.py        (from the repo root)
"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
os.chdir(ROOT)
import suite  # noqa: E402
from common import load_config  # noqa: E402

OUT = os.path.join(ROOT, "results", "story_ablation")
BLUE, ORANGE, GREEN, RED, GRAY = "#2563eb", "#ea7317", "#2a9d5c", "#d6336c", "#8a8f98"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight"})

CFG = os.path.join("experiments", "ablations", "tsne_demo")
PAIRS = [("A: MNIST <- Texture_MNIST", "config.yaml", "config_convnext.yaml", BLUE),
         ("B: SVHN <- coloured MNIST", "config_svhn_color.yaml", "config_svhn_color_convnext.yaml", GREEN),
         ("C: SVHN <- MNIST (stress test)", "config_svhn.yaml", "config_svhn_convnext.yaml", ORANGE)]
ARCHS = ("ResNet-9", "ConvNeXt-Tiny")


def _json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def collect(cfg_file):
    """per seed: frozen-model accuracy on the translated source (main and class-unconditioned UNet) and the head-fit target test
    accuracies (translated source / raw source / target only), all in %"""
    cfg = load_config(os.path.join(CFG, cfg_file))
    out = {}
    jobs = suite.all_jobs(cfg)
    by = {(j["group"], j["name"], j["seed"]): j for j in jobs}
    for (g, n, seed), j in by.items():
        if (g, n) != ("seeds", "main"):
            continue
        main = _json(suite.result_path(cfg, j))
        if main is None:
            continue
        row = {"frozen_main": main["aligned_source_test_acc"] * 100}
        jn = by.get(("conditioning", "none", seed))
        none = _json(suite.result_path(cfg, jn)) if jn else None
        row["frozen_none"] = none["aligned_source_test_acc"] * 100 if none else None
        hf = _json(suite.headfit_path(cfg, j["id"]))
        for mode in ("raw", "target_only"):
            c = _json(suite.control_path(cfg, j["frozen"], j["labels"], seed, mode))
            row["hf_" + mode] = c["target_test_after"] * 100 if c else None
        row["hf_aligned"] = hf["target_test_after"] * 100 if hf else None
        out[seed] = row
    return out


def dots(ax, x, vals, color, label=None, width=0.5):
    vals = np.array([v for v in vals if v is not None], dtype=float)
    if not len(vals):
        return
    ax.bar(x, vals.mean(), width, color=color, alpha=0.4, label=label)
    ax.scatter(np.full(len(vals), x) + np.linspace(-0.08, 0.08, len(vals)), vals, s=22, color=color, zorder=3, edgecolor="white", linewidth=0.6)
    ax.text(x, max(vals.max(), vals.mean()) + 1.5, f"{vals.mean():.0f}", ha="center", fontsize=9)


def spans_pairA():
    """span sweep on pair A (ResNet-9), 3 seeds: how readable the translated source is, and the head-fit gain, for every span"""
    R = os.path.join(ROOT, "results", "tsne_demo", "suite")
    cfg = load_config(os.path.join(CFG, "config.yaml"))
    fr, gain = {}, {}
    for sp in range(9):
        fr[sp], gain[sp] = [], []
        for s in (72, 73, 74):
            d = os.path.join(R, f"1_seeds_main_s{s}" if sp == cfg.get("main_span", 4) else f"1_spans_span{sp}_s{s}")
            r, h = _json(os.path.join(d, "result.json")), _json(os.path.join(d, "headfit.json"))
            c = _json(os.path.join(R, "controls", f"target_l100_s{s}_target_only.json"))
            if r and h and c:
                fr[sp].append(r["aligned_source_test_acc"] * 100)
                gain[sp].append((h["target_test_after"] - c["target_test_after"]) * 100)
    if not all(len(fr[sp]) == 3 for sp in range(9)):
        print("span sweep incomplete, figure skipped")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, data, color, title, ylab in ((axes[0], fr, BLUE, "How well the frozen model reads the translated source", "accuracy (%)"),
                                         (axes[1], gain, GREEN, "Head-fit gain over target-only (paired by seed)", "points")):
        for sp in range(9):
            v = np.array(data[sp])
            ax.bar(sp, v.mean(), 0.6, color=color, alpha=0.4)
            ax.scatter(np.full(3, sp) + np.linspace(-0.12, 0.12, 3), v, s=22, color=color, zorder=3, edgecolor="white", linewidth=0.6)
            ax.text(sp, (v.max() + 1.5) if ax is axes[0] else (max(v.max(), v.mean()) + 0.25 if v.mean() >= 0 else min(v.min(), v.mean()) - 0.55),
                    f"{v.mean():.0f}" if ax is axes[0] else f"{v.mean():+.1f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(9)); ax.set_xlabel("span: first aligned layer (aligned: this layer to the last; 0 = input)")
        ax.set_title(title, fontsize=10.5); ax.set_ylabel(ylab)
    axes[0].set_ylim(0, 100); axes[1].axhline(0, color="k", lw=1); axes[1].set_ylim(-2.5, 3.8)
    fig.suptitle("Span sweep, MNIST <- Texture_MNIST, ResNet-9, 3 seeds (span 4 is the main setting)", fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT, "f4_spans_pairA.png")); plt.close(fig)
    print("wrote f4_spans_pairA.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {(p[0], a): collect(p[1 + i]) for p in PAIRS for i, a in enumerate(ARCHS)}

    # 1. class conditioning, every pair and architecture
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6), sharey=True, gridspec_kw={"hspace": 0.5})
    for r, arch in enumerate(ARCHS):
        for c, (name, _, _, color) in enumerate(PAIRS):
            ax, d = axes[r, c], data[(name, arch)]
            dots(ax, 0, [d[s]["frozen_main"] for s in d], BLUE)
            dots(ax, 1, [d[s]["frozen_none"] for s in d], GRAY)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["class-conditioned\\n(pure-class batches)".replace("\\n", chr(10)), "not conditioned\\n(mixed batches)".replace("\\n", chr(10))], fontsize=8.5)
            ax.set_title(f"{arch}\\n{name}".replace("\\n", chr(10)), fontsize=9.5); ax.set_ylim(0, 100)
    axes[0, 0].set_ylabel("frozen model on translated source (%)"); axes[1, 0].set_ylabel("frozen model on translated source (%)")
    fig.suptitle("Conclusion 1: the alignment needs the class labels (same updates and batch size, only the class composition of a batch differs)", fontsize=11, y=1.0)
    fig.savefig(os.path.join(OUT, "f1_conditioning_all_pairs.png")); plt.close(fig)

    # 2. readability against usefulness: frozen accuracy on translated source vs the head-fit gain over target only (paired by seed)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    table = []
    for name, _, _, color in PAIRS:
        for arch, marker in zip(ARCHS, ("o", "s")):
            d = data[(name, arch)]
            seeds = [s for s in d if d[s]["hf_aligned"] is not None and d[s]["hf_target_only"] is not None]
            if not seeds:
                continue
            x = np.array([d[s]["frozen_main"] for s in seeds])
            y = np.array([d[s]["hf_aligned"] - d[s]["hf_target_only"] for s in seeds])
            ax.errorbar(x.mean(), y.mean(), xerr=x.std(), yerr=y.std(), color=color, marker=marker, ms=9, capsize=3, lw=1.2,
                        label=f"{arch}, pair {name[0]}")
            table.append((name, arch, x.mean(), y.mean(), y.std(), list(np.round(y, 1))))
    ax.axhline(0, color="k", lw=1, ls="--")
    ax.set_xlabel("how well the frozen model reads the translated source (%)")
    ax.set_ylabel("head-fit gain from translated source\\n(target test accuracy, points over target-only head fit)".replace("\\n", chr(10)))
    ax.set_title("Conclusion 2: reading the translated source well does not predict a gain\\n(mean and standard deviation over 3 seeds)".replace("\\n", chr(10)), fontsize=10.5)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    fig.savefig(os.path.join(OUT, "f2_readability_vs_gain.png")); plt.close(fig)

    # 3. head-fit gain over target only, raw source against translated source
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ticks, labels, gains = [], [], []
    x = 0
    for name, _, _, color in PAIRS:
        for arch in ARCHS:
            d = data[(name, arch)]
            seeds = [s for s in d if None not in (d[s]["hf_aligned"], d[s]["hf_raw"], d[s]["hf_target_only"])]
            if not seeds:
                continue
            raw = [d[s]["hf_raw"] - d[s]["hf_target_only"] for s in seeds]
            ali = [d[s]["hf_aligned"] - d[s]["hf_target_only"] for s in seeds]
            for k, (vals, col) in enumerate(((raw, ORANGE), (ali, BLUE))):
                ax.bar(x + k * 0.38 - 0.19, np.mean(vals), 0.34, color=col, alpha=0.45, label=("raw source" if (x == 0 and k == 0) else ("translated source" if (x == 0 and k == 1) else None)))
                ax.scatter(np.full(len(vals), x + k * 0.38 - 0.19) + np.linspace(-0.05, 0.05, len(vals)), vals, s=20, color=col, zorder=3, edgecolor="white", linewidth=0.6)
                ypos = max(max(vals), np.mean(vals)) + 0.4 if np.mean(vals) >= 0 else min(min(vals), np.mean(vals)) - 0.9
                ax.text(x + k * 0.38 - 0.19, ypos, f"{np.mean(vals):+.1f}", ha="center", fontsize=8.5)
            gains.append((name, arch, np.mean(raw), np.mean(ali), [round(v, 1) for v in raw], [round(v, 1) for v in ali]))
            ticks.append(x); labels.append(f"{arch}{chr(10)}pair {name[0]}")
            x += 1
        x += 0.4
    ax.axhline(0, color="k", lw=1); ax.set_ylim(-6, 6.2)
    ax.set_xlabel("pairs: A = MNIST <- Texture_MNIST, B = SVHN <- coloured-background MNIST, C = SVHN <- MNIST (stress test)", fontsize=8.5)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("head-fit gain over target only\\n(points, paired by seed)".replace("\\n", chr(10)))
    ax.legend(fontsize=9)
    ax.set_title("Conclusion 3: a raw source never helps a frozen-body head fit; the alignment removes the harm everywhere and gains only on pair A", fontsize=10.5)
    fig.savefig(os.path.join(OUT, "f3_raw_vs_translated_gain.png")); plt.close(fig)

    spans_pairA()

    # copies of existing suite figures that back the same conclusions
    copies = {"f1_pairA_conditioning.png": "tsne_demo/suite/figures/fig3_conditioning.png",
              "f1_pairA_examples.png": "tsne_demo/suite/figures/fig_main_examples.png",
              "f1_pairB_examples.png": "tsne_demo_svhn_color/suite/figures/fig_main_examples.png",
              "f2_arc_summary.png": "story/26_arc_summary.png",
              "f3_pairA_head_fit.png": "tsne_demo/suite/figures/fig4a_headfit.png",
              "f3_from_scratch.png": "story/20_scratch_diagnostic.png",
              "fC_noise_pairA.png": "tsne_demo/suite/figures/fig7_noise.png",
              "fC_noise_examples_pairA.png": "tsne_demo/suite/figures/fig7_noise_examples.png"}
    for dst, src in copies.items():
        p = os.path.join(ROOT, "results", src)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(OUT, dst))

    print("\nCONCLUSION 1: frozen accuracy on translated source, class-conditioned / not conditioned")
    for (name, arch), d in data.items():
        a = [d[s]["frozen_main"] for s in d]; b = [d[s]["frozen_none"] for s in d if d[s]["frozen_none"] is not None]
        print(f"  {arch:14s} {name:32s} {np.mean(a):5.1f} / {np.mean(b):5.1f}   seeds {np.round(a,1).tolist()} / {np.round(b,1).tolist()}")
    print("CONCLUSION 2: pair, arch, frozen acc on translated, head-fit gain mean (std), per-seed gains")
    for t in table:
        print(f"  {t[1]:14s} {t[0]:32s} {t[2]:5.1f}  {t[3]:+5.2f} ({t[4]:.2f})  {t[5]}")
    print("CONCLUSION 3: head-fit gain over target only, raw / translated, per seed")
    for g in gains:
        print(f"  {g[1]:14s} {g[0]:32s} {g[2]:+5.2f} / {g[3]:+5.2f}   {g[4]} / {g[5]}")


if __name__ == "__main__":
    main()
