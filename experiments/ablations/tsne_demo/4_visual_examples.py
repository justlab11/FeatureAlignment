"""
Image examples, one column per class (validation images):
    row 1: target image        row 2: source image after the UNet        row 3: the same source image, untouched

    python experiments/ablations/tsne_demo/4_visual_examples.py [--seed 72] [--span 4] [--tag _e500] [--per_class 2]
"""
import os

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import DEVICE, Data, load_config

import checkpoints
import helpers


@click.command()
@click.option("--config", default=None)
@click.option("--seed", default=72)
@click.option("--span", default=4)
@click.option("--tag", default="_e500")
@click.option("--per_class", default=2, help="columns per class")
def main(config, seed, span, tag, per_class):
    cfg = load_config(config)
    out_dir = os.path.join(cfg["results_root"], f"seed_{seed}", "unet_only" + tag)
    data = Data(cfg, seed)
    u = cfg["unet"]
    unet = helpers.build_unet(size="small", attention=False, base_channels=u["base_channels"], noise_channels=u["noise_channels"], norm_size=2)()
    checkpoints.load(unet, os.path.join(out_dir, "models", f"unet_span{span}.pt"))
    unet.to(DEVICE).eval()

    picked = {c: [] for c in range(10)}
    for target, source, labels in data.cls["val"]:
        for t, s, l in zip(target, source, labels.tolist()):
            if len(picked[l]) < per_class:
                picked[l].append((t, s))
        if all(len(v) == per_class for v in picked.values()):
            break
    cols = [(c, t, s) for c in range(10) for t, s in picked[c]]
    tgt = torch.stack([t for _, t, _ in cols])
    src = torch.stack([s for _, _, s in cols])
    with torch.no_grad():
        ali = unet(src.to(DEVICE))[-1].cpu().clamp(0, 1)

    def show(ax, img):
        ax.imshow(img.permute(1, 2, 0).numpy()); ax.set_xticks([]); ax.set_yticks([])

    fig, axes = plt.subplots(3, len(cols), figsize=(len(cols) * 0.95, 3 * 1.0 + 0.8))
    for j, (c, _, _) in enumerate(cols):
        for i, imgs in enumerate((tgt, ali, src)):
            show(axes[i, j], imgs[j])
        axes[0, j].set_title(str(c), fontsize=10)
    for i, name in enumerate(("Target", "Source\n(UNet-aligned)", "Source\n(original)")):
        axes[i, 0].set_ylabel(name, fontsize=10)
    fig.suptitle("Class label above each column", fontsize=11)
    fig.tight_layout()
    path = os.path.join(out_dir, "examples")
    fig.savefig(path + ".png", dpi=170); fig.savefig(path + ".pdf")
    print("wrote", path + ".png")


if __name__ == "__main__":
    main()
