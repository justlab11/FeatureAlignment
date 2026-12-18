"""
Stage 1: train the four models (target-only, source-only, target+source, target+source contrastive) on a small target and
a larger source, then compare where each puts target and source samples.

    python experiments/ablations/tsne_demo/1_pretrain_tsne.py [--config path] [--seeds 72]

Per seed it writes results/tsne_demo/seed_<seed>/ with models/, logs/ (events.jsonl as in the main pipeline) and
metrics.json; the first seed also gets tsne.png / tsne.pdf and embeddings.npz (re-plot without retraining).
"""
import json
import logging
import os

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DEVICE, build_classifier, Data, accuracy, embed, knn_cross_domain, load_config, seed_everything

import checkpoints
import helpers
import runlog
import trainer

ROLES = ["target", "source", "mixed", "contrast"]
TITLES = {"target": "Target only", "source": "Source only", "mixed": "Target + source", "contrast": "Target + source, contrastive"}


def train_role(role, cfg, data, out_dir, seed):
    seed_everything(seed)
    classifier = build_classifier(cfg)
    unet = helpers.build_unet(size="small", attention=False, base_channels=32, noise_channels=8, norm_size=2)()
    loaders = data.swapped_cls if role == "source" else data.cls
    ct = trainer.ClassifierTrainer(classifier, unet, Data.as_set(loaders), lr=cfg.get("classifier_lr", 1e-2), weight_decay=1e-5)
    path = os.path.join(out_dir, "models", f"{role}_body.pt" if role == "contrast" else f"{role}.pt")
    epochs = cfg["epochs"][role]
    with runlog.scope(role=role, phase="pretrain"):
        if role == "contrast":
            ct.contrastive_train_loop(filename=path, device=DEVICE, num_epochs=epochs, temp_range=[cfg["contrast_temperature"]])
            path = path.replace("body", "full")
        else:
            # target-only and source-only models use one domain; the source model's "target" side is the source images
            ct.classification_train_loop(classifier_filename=path, device=DEVICE, num_epochs=epochs, target_only=role in ("target", "source"))
        runlog.event("model_source", source="trained", path=path, sha256=runlog.file_sha256(path))
    return classifier, path


def tsne_figure(results, cfg, out_dir):
    from sklearn.manifold import TSNE
    n = cfg["tsne"]["points_per_domain"]
    fig, axes = plt.subplots(1, len(ROLES), figsize=(6 * len(ROLES), 6.4))
    colors = plt.get_cmap("tab10")
    for ax, role in zip(axes, ROLES):
        r = results[role]
        idx = np.arange(min(n, len(r["labels"])))
        emb = np.concatenate([r["target_emb"][idx], r["source_emb"][idx]])
        xy = TSNE(n_components=2, perplexity=cfg["tsne"]["perplexity"], init="pca", random_state=0).fit_transform(emb)
        t_xy, s_xy = xy[: len(idx)], xy[len(idx):]
        for c in range(10):
            m = r["labels"][idx] == c
            ax.scatter(*t_xy[m].T, s=14, color=colors(c), marker="o", alpha=0.8, label=str(c))
            ax.scatter(*s_xy[m].T, s=22, color=colors(c), marker="x", alpha=0.8)
        ax.set_title(f"{TITLES[role]}\ntarget test acc {r['metrics']['target_test_acc']*100:.1f}%   "
                     f"cross-domain kNN {r['metrics']['knn_target_to_source']*100:.1f}%", fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(title="class", loc="lower left", fontsize=8, ncol=2, markerscale=1.5)
    fig.suptitle(f"Penultimate-layer embeddings, validation images   (o = target {cfg['target']['name']}, x = source {cfg['source']['name']})", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tsne.png"), dpi=150)
    fig.savefig(os.path.join(out_dir, "tsne.pdf"))
    plt.close(fig)


@click.command()
@click.option("--config", "config_path", default=None)
@click.option("--seeds", default=None, help="comma separated; default: the config's")
def main(config_path, seeds):
    cfg = load_config(config_path)
    seed_list = [int(s) for s in seeds.split(",")] if seeds else cfg["seeds"]
    summary = {}
    for i, seed in enumerate(seed_list):
        out_dir = os.path.join(cfg["results_root"], f"seed_{seed}")
        for sub in ("models", "logs"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
        runlog.start(run_dir=os.path.join(out_dir, "logs"), config=cfg, seeds={"seed": seed}, extra_meta={"script": "1_pretrain_tsne"})
        data = Data(cfg, seed)
        runlog.event("data_summary", sizes=data.n, target=cfg["target"]["name"], source=cfg["source"]["name"])
        checkpoints.set_run_meta(target=cfg["target"]["name"], source=cfg["source"]["name"], seed=seed, batch_size=cfg["batch_size"],
                                 classifier_model=cfg["classifier_model"], n_target_train=data.n["target"]["train"])
        results = {}
        for role in ROLES:
            classifier, _ = train_role(role, cfg, data, out_dir, seed)
            test = embed(classifier, data.cls["test"])
            val = embed(classifier, data.cls["val"])
            val["metrics"] = {
                "target_test_acc": accuracy(test, "target"),
                "source_test_acc": accuracy(test, "source"),
                "knn_target_to_source": knn_cross_domain(val, cfg["tsne"]["knn_k"]),
            }
            results[role] = val
            runlog.event("demo_metrics", role=role, **val["metrics"])
            print(f"seed {seed}  {role:9s} " + "  ".join(f"{k}={v*100:.1f}" for k, v in val["metrics"].items()))
        metrics = {role: results[role]["metrics"] for role in ROLES}
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump({"seed": seed, "data": data.n, "metrics": metrics}, f, indent=2)
        summary[seed] = metrics
        if i == 0:
            np.savez(os.path.join(out_dir, "embeddings.npz"), **{f"{role}_{k}": v for role in ROLES for k, v in results[role].items() if k != "metrics"})
            tsne_figure(results, cfg, out_dir)
        runlog.finish("completed")

    print("\nmean over seeds (std):")
    for role in ROLES:
        row = []
        for key in ("target_test_acc", "source_test_acc", "knn_target_to_source"):
            vals = np.array([summary[s][role][key] for s in summary]) * 100
            row.append(f"{key} {vals.mean():.1f} ({vals.std():.1f})")
        print(f"  {role:9s} " + "   ".join(row))


if __name__ == "__main__":
    main()
