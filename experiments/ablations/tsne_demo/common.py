"""Shared setup for the demo scripts: data splits and loaders. Mirrors what main.py builds, without touching it."""
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision import transforms

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)  # data paths in the config are relative to the repo root

import datasets  # noqa: E402
import helpers  # noqa: E402
import models  # noqa: E402
import objectives  # noqa: E402
import samplers  # noqa: E402
import transforms as tr  # noqa: E402,F401  (src/transforms.py; shadowed below by torchvision's name, so imported as tr)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))


def _use_adamw():
    """The classifier trainer hard-codes SGD. LayerNorm networks trained from scratch (ConvNeXt on SVHN) never leave chance accuracy
    with it, so a config can ask for AdamW; the swap is local to this demo process (src/ is untouched)."""
    import trainer

    def adamw(params, lr, momentum=None, nesterov=None, weight_decay=0.0):
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    trainer.optim = type("optim_with_adamw", (), {**{k: getattr(trainer.optim, k) for k in dir(trainer.optim) if not k.startswith("__")}, "SGD": staticmethod(adamw)})


def build_classifier(cfg):
    """The classifier named in the config; `classifier_split: blocks` uses the block splits (needed for convnext)."""
    if cfg.get("classifier_optimizer") == "adamw":
        _use_adamw()
    return helpers.build_classifier(cfg["classifier_model"], 10, split=cfg.get("classifier_split", "legacy"))


def load_config(path=None):
    with open(path or os.path.join(HERE, "config.yaml")) as f:
        return yaml.safe_load(f)


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _n_files(folder):
    return sum(len(files) for _, _, files in os.walk(folder))


def _splits(domain_cfg, seed):
    n = _n_files(domain_cfg["folder"])
    pcts = [domain_cfg[k] / n for k in ("train", "val", "test")]
    train, test, val = helpers.build_splits(folder=domain_cfg["folder"], split_pcts=pcts, seed=seed)
    return train, val, test


class Data:
    """Datasets and loaders for one seed. `swapped_*` present the source as the 'target' side, for the source-only model."""

    def __init__(self, cfg, seed, align_val=None):
        bs = cfg["batch_size"]
        t_train, t_val, t_test = _splits(cfg["target"], seed)
        s_train, s_val, s_test = _splits(cfg["source"], seed)
        self.n = {"target": {"train": len(t_train), "val": len(t_val), "test": len(t_test)},
                  "source": {"train": len(s_train), "val": len(s_val), "test": len(s_test)}}
        tf = transforms.Compose([transforms.Resize(32), tr.EnsureThreeChannelsPIL(), transforms.ToTensor()])
        folder = cfg["target"]["folder"]

        def combined(t, s):
            return datasets.CombinedDataset(data_folder=folder, target_split_samples=t, source_split_samples=s, transform=tf)

        self.train_ds, self.val_ds, self.test_ds = combined(t_train, s_train), combined(t_val, s_val), combined(t_test, s_test)
        swapped = (combined(s_train, t_train), combined(s_val, t_val), combined(s_test, t_test))

        def loaders(train, val, test):
            return dict(
                train=torch.utils.data.DataLoader(train, batch_size=bs, shuffle=True, drop_last=False),
                val=torch.utils.data.DataLoader(val, batch_size=bs, shuffle=False),
                test=torch.utils.data.DataLoader(test, batch_size=bs, shuffle=False),
            )

        def pure(ds, shuffle):
            return torch.utils.data.DataLoader(ds, batch_sampler=samplers.PureBatchSampler(ds, batch_size=bs, shuffle=shuffle, drop_last=False))

        self.cls = loaders(self.train_ds, self.val_ds, self.test_ds)
        self.swapped_cls = loaders(*swapped)
        self.align = dict(train=pure(self.train_ds, True), val=pure(self.val_ds, False), test=pure(self.test_ds, False))

        # batches of mixed classes for the class-unconditioned alignment: as many batches per epoch (so as many updates) and
        # the same batch size on average as the class-pure loaders, so only the class composition of a batch differs
        def mixed(ds, loader):
            size = max(2, round(len(ds) / len(loader)))
            return torch.utils.data.DataLoader(ds, batch_size=size, shuffle=True, drop_last=True)

        self.mixed = {k: mixed(ds, self.align[k]) for k, ds in (("train", self.train_ds), ("val", self.val_ds), ("test", self.test_ds))}

        if align_val:
            # validate the alignment on fewer images: the full validation pass is ~10x the cost of the training pass of an epoch
            small = combined(t_val[:align_val], s_val[:align_val])
            self.align["val"] = pure(small, False)
            self.mixed["val"] = mixed(small, self.align["val"])

    @staticmethod
    def as_set(loaders):
        import type_defs
        return type_defs.DataLoaderSet(train_loader=loaders["train"], val_loader=loaders["val"], test_loader=loaders["test"])


@torch.no_grad()
def embed(classifier, loader, device=DEVICE, unet=None, limit=None):
    """
    Penultimate-layer embeddings of both domains of a loader (every batch holds a target image, a same-class source
    image and the label), plus the logits-based predictions: returns dict of arrays
    target_emb, source_emb, (aligned_emb), labels, target_pred, source_pred, (aligned_pred).
    """
    classifier.to(device).eval()
    if unet is not None:
        unet.to(device).eval()
    out = {k: [] for k in ("target_emb", "source_emb", "labels", "target_pred", "source_pred", "aligned_emb", "aligned_pred")}
    seen = 0
    for target, source, labels in loader:
        target, source = target.to(device), source.to(device)
        domains = {"target": target, "source": source}
        if unet is not None:
            domains["aligned"] = unet(source)[-1]
        for name, x in domains.items():
            reps = classifier(x)
            out[f"{name}_emb"].append(reps[-2].reshape(x.shape[0], -1).cpu().numpy())
            out[f"{name}_pred"].append(reps[-1].argmax(1).cpu().numpy())
        out["labels"].append(labels.numpy().reshape(-1))
        seen += len(labels)
        if limit and seen >= limit:
            break
    return {k: np.concatenate(v) for k, v in out.items() if v}


def accuracy(result, domain):
    return float((result[f"{domain}_pred"] == result["labels"]).mean())


def knn_cross_domain(result, k=5, a="target", b="source"):
    """Accuracy of a kNN fitted on domain `a` embeddings (with their labels) when asked about domain `b` embeddings."""
    from sklearn.neighbors import KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=k).fit(result[f"{a}_emb"], result["labels"])
    return float((knn.predict(result[f"{b}_emb"]) == result["labels"]).mean())


class UnconditionedObjective(objectives.Objective):
    """
    The alignment loss without class conditioning: used with batches of mixed classes, it compares the whole target batch
    with the whole translated-source batch at every layer. No labels are read; the output layer, which the normal
    objective compares against the one-hot label, is compared as softmax(target logits) against softmax(source logits).
    """

    def describe(self):
        return {**super().describe(), "conditioning": "none"}

    def layer_loss(self, target_reps, source_reps, labels, layer, device):
        target = target_reps[layer].reshape(target_reps[layer].size(0), -1)
        source = source_reps[layer].reshape(source_reps[layer].size(0), -1)
        if layer == len(target_reps) - 1:
            target, source = F.softmax(target, dim=1), F.softmax(source, dim=1)
        else:
            target = target / torch.norm(target, dim=1, keepdim=True).clamp(min=1e-8)
            source = source / torch.norm(source, dim=1, keepdim=True).clamp(min=1e-8)
        return objectives.DIVERGENCES[self.divergence].train(target, source, device)


# ---------------------------------------------------------------------------------------------------------------------
# two cheap divergences for the loss ablation (registered here, so src/ stays as it is). mmdfuse, the other registered
# option, costs seconds per call (about 100x ebsw), which is days for one 500 epoch run.
# ---------------------------------------------------------------------------------------------------------------------
@objectives.register_divergence("sw")
def _plain_sliced_wasserstein(x, y, device, projections=256):
    """Sliced Wasserstein-2 with uniform weights over random directions (what ebsw reweights by an energy-based score)."""
    theta = torch.randn(x.size(1), projections, device=x.device)
    theta = theta / torch.norm(theta, dim=0, keepdim=True).clamp(min=1e-8)
    px, _ = torch.sort(x @ theta, dim=0)
    py, _ = torch.sort(y @ theta, dim=0)
    return ((px - py) ** 2).mean()


@objectives.register_divergence("mmd")
def _gaussian_mmd(x, y, device):
    """Biased MMD^2 with a Gaussian kernel, bandwidth = median pairwise distance of the two batches together."""
    z = torch.cat([x, y])
    d2 = torch.cdist(z, z) ** 2
    bandwidth = d2.detach().median().clamp(min=1e-8)
    k = torch.exp(-d2 / bandwidth)
    n = x.size(0)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


# ---------------------------------------------------------------------------------------------------------------------
# a UNet with noise at every decoder scale (the stock one adds noise only to the 2x2 bottleneck, at ~5% of the blend, so the
# noise can only change global properties such as the background tint). Defined here so src/models.py stays as it is.
# ---------------------------------------------------------------------------------------------------------------------
class MultiScaleNoiseUNET(models.SmallCustomUNET):
    """
    Same network as SmallCustomUNET; after the bottleneck and after every decoder block a spatial noise map (noise_channels
    wide, at that block's resolution) goes through a 1x1 conv, is rescaled to the RMS of the features it joins, and is blended
    with them as features * a + noise * b, a + b = 1 (|latent weight| and |noise weight| normalised, as the stock UNet does).
    learn_share=False freezes the weights, so training cannot switch the noise off.
    """

    def __init__(self, base_channels=32, noise_channels=8, noise_share=0.3, learn_share=True):
        """noise_share: one share for every scale, or one per scale (bottleneck 2x2, 4x4, 8x8, 16x16, 32x32); a share of 0 leaves that scale without noise."""
        super().__init__(base_channels, noise_channels)
        shares = list(noise_share) if isinstance(noise_share, (list, tuple)) else [noise_share] * 5
        self.shares = shares
        chans = [base_channels * m for m in (16, 8, 4, 2, 1)]    # bottleneck, d4, d3, d2, d1
        self.noise_convs = torch.nn.ModuleList([torch.nn.Conv2d(noise_channels, c, kernel_size=1) for c in chans])
        mk = (lambda v: torch.nn.Parameter(torch.tensor(float(v)))) if learn_share else (lambda v: torch.nn.Parameter(torch.tensor(float(v)), requires_grad=False))
        self.scale_noise_w = torch.nn.ParameterList([mk(sh) for sh in shares])
        self.scale_latent_w = torch.nn.ParameterList([mk(1 - sh) for sh in shares])

    def noise_shares(self):
        """the share of the blend at every scale that has noise"""
        return [float(n.abs() / (n.abs() + l.abs() + 1e-8)) for n, l, sh in zip(self.scale_noise_w, self.scale_latent_w, self.shares) if sh > 0]

    def _blend(self, i, feat):
        if self.shares[i] <= 0:
            return feat
        noise = torch.randn(feat.size(0), self.noise_channels, feat.size(2), feat.size(3), device=feat.device)
        n = self.noise_convs[i](noise)
        rms = lambda t: t.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        n = n / (rms(n) + 1e-6) * rms(feat).detach()
        nw, lw = self.scale_noise_w[i].abs(), self.scale_latent_w[i].abs()
        total = nw + lw + 1e-8
        return feat * (lw / total) + n * (nw / total)

    def forward(self, x):
        out = []
        e1 = self.enc1(x); out.append(e1)
        e2 = self.enc2(self.pool(e1)); out.append(e2)
        e3 = self.enc3(self.pool(e2)); out.append(e3)
        e4 = self.enc4(self.pool(e3)); out.append(e4)
        e5 = self.enc5(self.pool(e4)); out.append(e5)
        b = self._blend(0, e5)
        d4 = self._blend(1, self.dec4(torch.cat([self.upsample(b), e4], dim=1))); out.append(d4)
        d3 = self._blend(2, self.dec3(torch.cat([self.upsample(d4), e3], dim=1))); out.append(d3)
        d2 = self._blend(3, self.dec2(torch.cat([self.upsample(d3), e2], dim=1))); out.append(d2)
        d1 = self._blend(4, self.dec1(torch.cat([self.upsample(d2), e1], dim=1))); out.append(d1)
        out.append(self.final(d1))
        return out


UNET_KINDS = ("base", "multi", "multi_fixed", "coarse", "coarse_fixed")


def build_unet(cfg, kind="base"):
    """The UNet of a job: 'base' is the stock one; 'multi' noise at every scale (weights learned); 'multi_fixed' (weights fixed)."""
    u = cfg["unet"]
    if kind == "base":
        return helpers.build_unet(size="small", attention=False, base_channels=u["base_channels"], noise_channels=u["noise_channels"], norm_size=2)()
    if kind.startswith("coarse"):   # no noise at 32x32, half the share at 16x16: structured variation without pixel speckle
        share = u.get("coarse_noise_shares", [0.3, 0.3, 0.3, 0.15, 0.0])
    else:
        share = u.get("multi_noise_share", 0.3)
    return MultiScaleNoiseUNET(u["base_channels"], u["noise_channels"], noise_share=share, learn_share=not kind.endswith("fixed"))


@torch.no_grad()
def noise_diversity(unet, loader, device=DEVICE, images=64, draws=8):
    """How much the output changes with the noise alone (pixel std over draws, same source image) against how much it changes
    between source images (pixel std over images of the draw-averaged output); plus the noise share of the blend."""
    unet.to(device).eval()
    for _, source, _ in loader:
        x = source[:images].to(device)
        break
    outs = torch.stack([unet(x)[-1] for _ in range(draws)])
    if hasattr(unet, "noise_shares"):
        share = unet.noise_shares()
    else:
        share = [float(unet.get_normalized_weights()[0])]
    return {"noise_std": outs.std(0).mean().item(), "image_std": outs.mean(0).std(0).mean().item(), "noise_share": share}
