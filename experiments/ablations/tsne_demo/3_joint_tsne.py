"""
One t-SNE, fitted once on target + raw source + translated source together, shown as three panels on the same axes:
target only / target + raw source / target + translated source. Needs stage 2 to have been run (default: the 500-epoch
span-4 UNet of seed 72).

    python experiments/ablations/tsne_demo/3_joint_tsne.py [--seed 72] [--span 4] [--tag _e500]
"""
import os

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DEVICE, build_classifier, Data, embed, load_config

import checkpoints
import helpers


@click.command()
@click.option("--config", default=None)
@click.option("--seed", default=72)
@click.option("--span", default=4)
@click.option("--tag", default="_e500")
def main(config, seed, span, tag):
    cfg = load_config(config)
    seed_dir = os.path.join(cfg["results_root"], f"seed_{seed}")
    out_dir = os.path.join(seed_dir, "unet_only" + tag)
    data = Data(cfg, seed)
    clf = build_classifier(cfg)
    checkpoints.load(clf, os.path.join(seed_dir, "models", "target.pt"))
    clf.to(DEVICE).eval()
    u = cfg["unet"]
    unet = helpers.build_unet(size="small", attention=False, base_channels=u["base_channels"], noise_channels=u["noise_channels"], norm_size=2)()
    checkpoints.load(unet, os.path.join(out_dir, "models", f"unet_span{span}.pt"))
    unet.to(DEVICE).eval()

    raw = embed(clf, data.cls["val"], unet=None)
    ali = embed(clf, data.cls["val"], unet=unet)
    n = min(cfg["tsne"]["points_per_domain"], len(raw["labels"]))
    lab = raw["labels"][:n]
    from sklearn.manifold import TSNE
    emb = np.concatenate([raw["target_emb"][:n], raw["source_emb"][:n], ali["aligned_emb"][:n]])
    xy = TSNE(n_components=2, perplexity=cfg["tsne"]["perplexity"], init="pca", random_state=0).fit_transform(emb)
    t, s, a = xy[:n], xy[n:2 * n], xy[2 * n:]

    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), sharex=True, sharey=True)
    panels = [("Target only", None), ("Target + raw source", s), ("Target + translated source", a)]
    for ax, (title, other) in zip(axes, panels):
        for c in range(10):
            m = lab == c
            ax.scatter(*t[m].T, s=14, color=colors(c), marker="o", alpha=0.8, label=str(c))
            if other is not None:
                ax.scatter(*other[m].T, s=22, color=colors(c), marker="x", alpha=0.8)
        ax.set_title(title, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(title="class", loc="lower left", fontsize=8, ncol=2, markerscale=1.5)
    fig.suptitle("Frozen target-only model, penultimate layer, one shared t-SNE   (o = target, x = source / translated source)", fontsize=14)
    fig.tight_layout()
    path = os.path.join(out_dir, "tsne_joint")
    fig.savefig(path + ".png", dpi=150); fig.savefig(path + ".pdf")
    print("wrote", path + ".png")


if __name__ == "__main__":
    main()
