"""
Stage 2: train a UNet against a FROZEN pretrained classifier (stage 1's target-only model by default) and nothing else:
no head fine-tuning, no inner loop. For every span of layers (from the last layer up to the input) a fresh UNet is
aligned, then the frozen model is asked about the translated source images.

    python experiments/ablations/tsne_demo/2_unet_only.py [--config path] [--seeds 72]

Needs stage 1 to have run for the same seeds. No span is "selected": the frozen model's target accuracy cannot change,
so everything is reported per span. Writes, under results/tsne_demo/seed_<seed>/unet_only/: spans.json, spans.png and
(for the first seed) tsne_unet.png / .pdf.
"""
import json
import os

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DEVICE, build_classifier, Data, accuracy, embed, knn_cross_domain, load_config, seed_everything

import checkpoints
import helpers
import objectives
import plotters
import runlog
import trainer

FROZEN_FILES = {"target": "target.pt", "source": "source.pt", "mixed": "mixed.pt", "contrast": "contrast_full.pt"}


def divergence_per_layer(classifier, data, unet, n_layers):
    """Mean class-conditional divergence per layer between target and (aligned) source on the validation images."""
    plotter = plotters.EBSW_Plotter(dataloaders=Data.as_set(data.align), batch_size=data.align["val"].batch_sampler.batch_size)
    values = plotter.run_divergence("ebsw", model=classifier, dataloader=data.align["val"], layers=list(range(n_layers)),
                                    device=DEVICE, target_only=False, alignment_model=unet)
    return np.nanmean(values, axis=0).tolist()


def tsne_panels(panels, frozen, cfg, path):
    from sklearn.manifold import TSNE
    n = cfg["tsne"]["points_per_domain"]
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6.4))
    for ax, (title, r, other) in zip(np.atleast_1d(axes), panels):
        idx = np.arange(min(n, len(r["labels"])))
        emb = np.concatenate([r["target_emb"][idx], r[f"{other}_emb"][idx]])
        xy = TSNE(n_components=2, perplexity=cfg["tsne"]["perplexity"], init="pca", random_state=0).fit_transform(emb)
        t_xy, o_xy = xy[: len(idx)], xy[len(idx):]
        for c in range(10):
            m = r["labels"][idx] == c
            ax.scatter(*t_xy[m].T, s=14, color=colors(c), marker="o", alpha=0.8, label=str(c))
            ax.scatter(*o_xy[m].T, s=22, color=colors(c), marker="x", alpha=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(title="class", loc="lower left", fontsize=8, ncol=2, markerscale=1.5)
    fig.suptitle(f"Frozen {frozen} model, validation images   (o = target, x = source or translated source)", fontsize=15)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=150)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def run_seed(cfg, seed, first, only_spans=None, tag=""):
    ucfg = cfg["unet"]
    seed_dir = os.path.join(cfg["results_root"], f"seed_{seed}")
    out_dir = os.path.join(seed_dir, "unet_only" + tag)
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    frozen_path = os.path.join(seed_dir, "models", FROZEN_FILES[ucfg["frozen_model"]])
    if not os.path.exists(frozen_path):
        raise click.ClickException(f"{frozen_path} not found; run 1_pretrain_tsne.py for seed {seed} first")

    runlog.start(run_dir=os.path.join(out_dir, "logs"), config=cfg, seeds={"seed": seed}, extra_meta={"script": "2_unet_only"})
    data = Data(cfg, seed)
    checkpoints.set_run_meta(target=cfg["target"]["name"], source=cfg["source"]["name"], seed=seed, batch_size=cfg["batch_size"],
                             classifier_model=cfg["classifier_model"], frozen_model=ucfg["frozen_model"])

    classifier = build_classifier(cfg)
    checkpoints.load(classifier, frozen_path, what=f"frozen {ucfg['frozen_model']} model",
                     expect={"target": cfg["target"]["name"], "source": cfg["source"]["name"], "seed": seed})
    runlog.event("model_source", source="loaded", path=frozen_path, sha256=runlog.file_sha256(frozen_path), role=ucfg["frozen_model"])
    n_layers = classifier.get_num_layers()
    layers = list(range(n_layers))
    classifier.to(DEVICE).eval()

    base_val, base_test = embed(classifier, data.cls["val"], unet=None), embed(classifier, data.cls["test"], unet=None)
    reference = {
        "target_test_acc": accuracy(base_test, "target"),
        "source_test_acc_raw": accuracy(base_test, "source"),
        "knn_target_to_raw_source": knn_cross_domain(base_val, cfg["tsne"]["knn_k"]),
        "divergence_raw": divergence_per_layer(classifier, data, None, n_layers),
    }
    print(f"seed {seed} frozen {ucfg['frozen_model']}: " + "  ".join(f"{k}={v*100:.1f}" for k, v in reference.items() if not isinstance(v, list)))

    objective = objectives.Objective(divergence=ucfg["loss"])
    spans, panels = {}, [(f"Raw source  (kNN {reference['knn_target_to_raw_source']*100:.1f}%)", base_val, "source")]
    for start in [l for l in reversed(layers) if only_spans is None or l in only_spans]:  # span 8 = the last layer alone ... span 0 = every layer down to the input
        span_layers = layers[start:]
        seed_everything(seed)
        unet = helpers.build_unet(size="small", attention=False, base_channels=ucfg["base_channels"],
                                  noise_channels=ucfg["noise_channels"], norm_size=2)()
        path = os.path.join(out_dir, "models", f"unet_span{start}.pt")
        with runlog.scope(role=ucfg["frozen_model"], phase="unet_only", span=start):
            at = trainer.AlignmentTrainer(classifier, unet, Data.as_set(data.align), alignment_loss=objective)
            with runlog.timed("alignment_fit"):
                best_val_loss = at.cascade_alignment_train_loop(layers=span_layers, device=DEVICE, alignment_fname=path, epochs=ucfg["epochs"], rel_tol=1e-3)
            checkpoints.load(unet, path)
            test, val = embed(classifier, data.cls["test"], unet=unet), embed(classifier, data.cls["val"], unet=unet)
            spans[start] = {
                "alignment_best_val_loss": float(best_val_loss),
                "aligned_source_test_acc": accuracy(test, "aligned"),
                "knn_target_to_aligned": knn_cross_domain(val, cfg["tsne"]["knn_k"], b="aligned"),
                "divergence_aligned": divergence_per_layer(classifier, data, unet, n_layers),
            }
            runlog.event("unet_only_span", **spans[start])
        print(f"  span {start}: aligned-source acc {spans[start]['aligned_source_test_acc']*100:5.1f}%   kNN {spans[start]['knn_target_to_aligned']*100:5.1f}%   align val loss {best_val_loss:.4f}")
        if first and (start in ucfg["tsne_spans"] or only_spans is not None):
            panels.append((f"UNet on span {start}  (kNN {spans[start]['knn_target_to_aligned']*100:.1f}%, acc {spans[start]['aligned_source_test_acc']*100:.1f}%)", val, "aligned"))

    with open(os.path.join(out_dir, "spans.json"), "w") as f:
        json.dump({"seed": seed, "frozen_model": ucfg["frozen_model"], "reference": reference, "spans": spans}, f, indent=2)

    xs = sorted(spans)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [spans[s]["aligned_source_test_acc"] * 100 for s in xs], "o-", label="frozen model on translated source (test acc)")
    ax.plot(xs, [spans[s]["knn_target_to_aligned"] * 100 for s in xs], "s--", label="cross-domain kNN, target -> translated source")
    ax.axhline(reference["source_test_acc_raw"] * 100, color="gray", ls=":", label="raw source (test acc)")
    ax.axhline(reference["target_test_acc"] * 100, color="k", ls=":", label="target (test acc)")
    ax.set_xlabel("span: first layer aligned (8 = last layer only, 0 = input and every layer)"); ax.set_ylabel("%")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "spans.png"), dpi=150); plt.close(fig)

    if first:
        tsne_panels(panels, ucfg["frozen_model"], cfg, os.path.join(out_dir, "tsne_unet"))
    runlog.finish("completed")
    return reference, spans


@click.command()
@click.option("--config", "config_path", default=None)
@click.option("--seeds", default=None, help="comma separated; default: the config's")
@click.option("--spans", default=None, help="comma separated span starts to run (default: all)")
@click.option("--epochs", default=None, type=int, help="override unet.epochs; results go to unet_only_e<epochs>/")
def main(config_path, seeds, spans, epochs):
    cfg = load_config(config_path)
    only_spans = [int(s) for s in spans.split(",")] if spans else None
    tag = ""
    if epochs:
        cfg["unet"]["epochs"] = epochs
        tag = f"_e{epochs}"
    seed_list = [int(s) for s in seeds.split(",")] if seeds else cfg["seeds"]
    all_spans = {}
    for i, seed in enumerate(seed_list):
        _, span_results = run_seed(cfg, seed, first=(i == 0), only_spans=only_spans, tag=tag)
        all_spans[seed] = span_results
    if len(seed_list) > 1:
        print("\nmean over seeds (std), frozen model accuracy on translated source (%):")
        for start in sorted(all_spans[seed_list[0]]):
            v = np.array([all_spans[s][start]["aligned_source_test_acc"] for s in seed_list]) * 100
            print(f"  span {start}: {v.mean():.1f} ({v.std():.1f})")


if __name__ == "__main__":
    main()
