"""
Collects figures from the suites into results/story/ in the order the story.md tells them, and builds the two overview figures that
do not exist in any single suite (the arc across pairs, and the fresh-classifier diagnostic). Re-run it after a suite finishes:

    python experiments/ablations/tsne_demo/story.py

Figures whose source does not exist yet are skipped (the coloured-background pair is added as soon as its suite has produced them).
"""
import glob
import json
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results"))
OUT = os.path.join(RESULTS, "story")
BLUE, ORANGE, GREEN, RED, GRAY = "#2563eb", "#ea7317", "#2a9d5c", "#d6336c", "#8a8f98"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight"})

# the pairs, easiest to hardest: (label, resnet results dir, convnext results dir)
PAIRS = [("MNIST <- Texture\nMNIST\n(100 labels)", "tsne_demo", "tsne_demo_convnext"),
         ("SVHN <- coloured\nbackground MNIST\n(1000 labels)", "tsne_demo_svhn_color", "tsne_demo_svhn_color_convnext"),
         ("SVHN <- MNIST,\nthe stress test\n(1000 labels)", "tsne_demo_svhn", "tsne_demo_svhn_convnext")]

# destination name -> source figure (relative to results/); numbers are stable so story.md can refer to them
COPIES = {
    "01_pair_examples": "tsne_demo/suite/figures/fig_main_examples",
    "02_pair_tsne": "tsne_demo/suite/figures/fig_main_tsne",
    "03_does_it_move": "tsne_demo/suite/figures/fig1a_seeds",
    "04_how_long": "tsne_demo/suite/figures/fig1b_convergence",
    "05_which_layers": "tsne_demo/suite/figures/fig1c_spans",
    "06_what_matters": "tsne_demo/suite/figures/fig2_ablations",
    "07_class_conditioning": "tsne_demo/suite/figures/fig3_conditioning",
    "08_head_fit": "tsne_demo/suite/figures/fig4a_headfit",
    "09_span_strip": "tsne_demo/suite/figures/fig5_span_strip_digit3",
    "10_body_training": "tsne_demo/suite/figures/fig6_bodyfit",
    "11_convnext_head_fit": "tsne_demo_convnext/suite/figures/fig4a_headfit",
    "12_hard_examples": "tsne_demo_svhn/suite/figures/fig_main_examples",
    "13_hard_tsne": "tsne_demo_svhn/suite/figures/fig_main_tsne",
    "14_hard_does_it_move": "tsne_demo_svhn/suite/figures/fig1a_seeds",
    "15_hard_head_fit": "tsne_demo_svhn/suite/figures/fig4a_headfit",
    "16_hard_span_strip": "tsne_demo_svhn/suite/figures/fig5_span_strip_digit3",
    "17_hard_convnext_examples": "tsne_demo_svhn_convnext/suite/figures/fig_main_examples",
    "18_noise_examples": "tsne_demo_svhn/suite/figures/fig7_noise_examples",
    "19_noise_results": "tsne_demo_svhn/suite/figures/fig7_noise",
    "22_colour_examples": "tsne_demo_svhn_color/suite/figures/fig_main_examples",
    "23_colour_tsne": "tsne_demo_svhn_color/suite/figures/fig_main_tsne",
    "24_colour_does_it_move": "tsne_demo_svhn_color/suite/figures/fig1a_seeds",
    "25_colour_head_fit": "tsne_demo_svhn_color/suite/figures/fig4a_headfit",
}


def main_row(results_dir):
    """headline numbers of the main job from a suite's summary.md: dict of mean values (%), or None"""
    path = os.path.join(RESULTS, results_dir, "suite", "figures", "summary.md")
    if not os.path.exists(path):
        return None
    for line in open(path, encoding="utf-8"):
        if line.startswith("| seeds | main |"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            num = lambda s: float(s.split()[0])
            head = [num(x) for x in cells[7].split("/")]
            return {"frozen_raw": num(cells[5]), "frozen_translated": num(cells[3]), "target": num(cells[6]),
                    "hf_translated": head[0], "hf_raw": head[1], "hf_target_only": head[2]}
    return None


def arc():
    """frozen-model accuracy on raw vs translated source, and head-fit accuracy without / with translated source, for every pair"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    series = [("frozen_raw", "frozen model, raw source", GRAY, None), ("frozen_translated", "frozen model, translated source", BLUE, None),
              ("hf_target_only", "head fit, target only", GREEN, "//"), ("hf_translated", "head fit, target + translated source", BLUE, "//")]
    for ax, (arch, col) in zip(axes, (("ResNet-9", 1), ("ConvNeXt-Tiny", 2))):
        shown = [(p[0], main_row(p[col])) for p in PAIRS if main_row(p[col])]
        w = 0.2
        for k, (key, label, color, hatch) in enumerate(series):
            xs = np.arange(len(shown)) + (k - 1.5) * w
            vals = [r[key] for _, r in shown]
            ax.bar(xs, vals, w * 0.92, color=color, alpha=0.45 if hatch is None else 0.9, hatch=hatch, label=label,
                   edgecolor="white" if hatch else "none")
            for x, v in zip(xs, vals):
                ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=8)
        for i, (_, r) in enumerate(shown):
            ax.plot([i - 0.4, i + 0.4], [r["target"]] * 2, "k--", lw=1, label="frozen model, target test" if i == 0 else None)
        ax.set_xticks(range(len(shown))); ax.set_xticklabels([s for s, _ in shown], fontsize=8.5)
        ax.set_title(arch); ax.set_ylim(0, 100)
    axes[0].set_ylabel("accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Across pairs, easy to hard: how far the alignment moves the source (frozen model) and what the head fit gains from it", fontsize=11, y=1.02)
    fig.savefig(os.path.join(OUT, "26_arc_summary.png")); plt.close(fig)
    print("wrote 26_arc_summary.png")


def scratch():
    """fresh classifier trained on target / raw source / translated source mixes, tested on the real target"""
    modes = [("target_only", "target\nonly", GREEN), ("raw_only", "raw\nonly", GRAY), ("aligned_only", "translated\nonly", BLUE),
             ("target_raw", "target +\nraw", ORANGE), ("target_aligned", "target +\ntranslated", BLUE)]
    panels = []
    for label, r, c in PAIRS:
        for arch, d in (("ResNet-9", r), ("ConvNeXt-Tiny", c)):
            files = glob.glob(os.path.join(RESULTS, d, "suite", "scratch", "s*_target_only.json"))
            if files:
                panels.append((f"{arch}\n{label.replace(chr(10), ' ')}", d))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (title, d) in zip(axes[0], panels):
        for x, (mode, label, color) in enumerate(modes):
            v = np.array([json.load(open(f))["target_test"] * 100 for f in sorted(glob.glob(os.path.join(RESULTS, d, "suite", "scratch", f"s*_{mode}.json")))])
            if not len(v):
                continue
            ax.bar(x, v.mean(), 0.6, color=color, alpha=0.4 if "aligned" in mode else 0.5)
            ax.scatter(np.full(len(v), x) + np.linspace(-0.1, 0.1, len(v)), v, s=22, color=color, zorder=3, edgecolor="white", linewidth=0.6)
            ax.text(x, v.mean() + (v.std() if len(v) > 1 else 0) + 1.5, f"{v.mean():.0f}", ha="center", fontsize=9)
        ax.axhline(19, color="k", ls=":", lw=1)   # SVHN: the majority class (1) is 19% of the test set
        ax.set_xticks(range(len(modes))); ax.set_xticklabels([m[1] for m in modes], fontsize=8); ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0, 100)
    axes[0][0].set_ylabel("real SVHN test accuracy (%)")
    fig.suptitle("A new classifier trained from scratch on each mix, tested on real SVHN (dotted: always guessing the most common class)", fontsize=10.5, y=1.04)
    fig.savefig(os.path.join(OUT, "20_scratch_diagnostic.png")); plt.close(fig)
    print("wrote 20_scratch_diagnostic.png")


def colour_samples():
    """eight source images per class of data/mnist_color_32 (the intermediate pair's source)"""
    import pillow_heif
    from PIL import Image
    pillow_heif.register_heif_opener()
    d = os.path.join(RESULTS, "..", "data", "mnist_color_32")
    if not os.path.isdir(d):
        return
    grid = Image.new("RGB", (8 * 34, 10 * 34), "white")
    for c in range(10):
        for k, name in enumerate(sorted(os.listdir(os.path.join(d, str(c))))[:8]):
            grid.paste(Image.open(os.path.join(d, str(c), name)), (k * 34, c * 34))
    grid.resize((8 * 68, 10 * 68), Image.NEAREST).save(os.path.join(OUT, "21_colour_source_samples.png"))
    print("wrote 21_colour_source_samples.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    colour_samples()
    for dest, src in COPIES.items():
        path = os.path.join(RESULTS, src + ".png")
        if os.path.exists(path):
            shutil.copyfile(path, os.path.join(OUT, dest + ".png"))
        else:
            print("skipped (not found yet):", dest)
    scratch()
    arc()


if __name__ == "__main__":
    main()
