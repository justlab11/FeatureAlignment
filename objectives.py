"""
What the alignment step minimizes, as three small choices that can be swapped from the config:

    divergence      how two batches of representations are compared      unet.loss             "ebsw" | "mmdfuse" | ...
    output_anchor   what the source's logits are compared against        unet.output_anchor    "onehot" | ...
    layer_weighting how the per-layer losses of a span are combined      unet.layer_weighting  "sum" | "mean"

Each registry is a dict, so a new option is one function and one decorator:

    @objectives.register_divergence("my_div", measure=lambda x, y, device: float(...))
    def my_div(x, y, device): ...                      # (n, d), (n, d) -> scalar tensor with grad

    @objectives.register_anchor("text")
    def text_anchor(labels, num_classes, device): ...  # -> (n, num_classes) target for the softmax of the source logits

Intermediate layers are compared after L2 normalisation (target first, source second, as the losses expect). The last
layer (the logits) is compared as `anchor(labels)` against `softmax(source logits)`.
"""
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from losses import ISEBSW, mmdfuse


@dataclass
class Divergence:
    train: Callable      # (target, source, device) -> scalar tensor, differentiable
    measure: Callable    # (target, source, device) -> float, for the layerwise divergence logs and plots


DIVERGENCES: dict[str, Divergence] = {}
ANCHORS: dict[str, Callable] = {}
WEIGHTINGS: dict[str, Callable] = {
    "sum": lambda losses: sum(losses),
    "mean": lambda losses: sum(losses) / len(losses),
}


def register_divergence(name: str, measure: Callable | None = None):
    def wrap(train):
        DIVERGENCES[name] = Divergence(train=train, measure=measure or (lambda x, y, device: float(train(x, y, device))))
        return train
    return wrap


def register_anchor(name: str):
    def wrap(fn):
        ANCHORS[name] = fn
        return fn
    return wrap


# ---------------------------------------------------------------------------------------------------------------------
# built-in options
# ---------------------------------------------------------------------------------------------------------------------
@register_divergence("ebsw", measure=lambda x, y, device: ISEBSW(x, y, L=256, device=device).item() / x.size(0))
def _ebsw(x, y, device):
    return ISEBSW(x, y, device=device)


@register_divergence("mmdfuse", measure=lambda x, y, device: mmdfuse(x, y, device=device).item())
def _mmdfuse(x, y, device):
    return mmdfuse(x, y, device=device)


@register_anchor("onehot")
def _onehot(labels, num_classes, device):
    return F.one_hot(labels, num_classes).float()


@dataclass
class Objective:
    divergence: str = "ebsw"
    output_anchor: str = "onehot"
    layer_weighting: str = "sum"

    def __post_init__(self):
        for value, registry, what in ((self.divergence, DIVERGENCES, "divergence (unet.loss)"),
                                      (self.output_anchor, ANCHORS, "output_anchor"),
                                      (self.layer_weighting, WEIGHTINGS, "layer_weighting")):
            if value not in registry:
                raise ValueError(f"Unknown {what}: '{value}'; choose from {list(registry)}")

    def describe(self) -> dict:
        return {"divergence": self.divergence, "output_anchor": self.output_anchor, "layer_weighting": self.layer_weighting}

    def layer_loss(self, target_reps, source_reps, labels, layer: int, device):
        target = target_reps[layer].reshape(target_reps[layer].size(0), -1)
        source = source_reps[layer].reshape(source_reps[layer].size(0), -1)
        if layer == len(target_reps) - 1:  # logits: compare the class anchor with the predicted distribution
            target = ANCHORS[self.output_anchor](labels, target.size(1), device)
            source = F.softmax(source, dim=1)
        else:
            target = target / torch.norm(target, dim=1, keepdim=True).clamp(min=1e-8)
            source = source / torch.norm(source, dim=1, keepdim=True).clamp(min=1e-8)
        return DIVERGENCES[self.divergence].train(target, source, device)

    def __call__(self, target_reps, source_reps, labels, layers, device):
        return WEIGHTINGS[self.layer_weighting]([self.layer_loss(target_reps, source_reps, labels, l, device) for l in layers])

    def measure(self, target_flat, source_flat, device) -> float:
        return DIVERGENCES[self.divergence].measure(target_flat, source_flat, device)
