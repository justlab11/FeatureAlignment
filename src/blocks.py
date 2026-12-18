"""
Any network becomes a cascade-ready classifier by saying how to cut it into blocks.

A split function takes a network and returns a list of `nn.Module`s that run one after the other. The input image is
representation 0, the output of block i is representation i + 1, and the LAST block is the head (features -> logits).
The cascade, the divergence measurements and the head fine-tuning all work on that list, so supporting a new
architecture means writing one small function:

    @blocks.register_split("my_net")
    def split_my_net(net):
        return [net.stem, net.stage1, net.stage2, nn.Sequential(nn.Flatten(), net.fc)]

    classifier = blocks.BlockNet(split_my_net(net))
    classifier = blocks.build("resnet18", num_classes=10)        # by name, using the registered split

`BlockNet` has the same interface as the older `DynamicResNet` (a forward pass returns the list of representations, with
the logits last; `set_freeze_head`, `set_freeze_body`, ...), so the trainers need no changes.
"""
import logging
from typing import Callable

import torch
import torch.nn as nn
from torchvision import models as tv_models

logger = logging.getLogger(__name__)

SPLITS: dict[str, Callable[[nn.Module], list[nn.Module]]] = {}


def register_split(name: str):
    def wrap(fn):
        SPLITS[name] = fn
        return fn
    return wrap


class BlockNet(nn.Module):
    """A network held as a list of blocks; the last block is the head."""

    def __init__(self, blocks: list[nn.Module]):
        super().__init__()
        if len(blocks) < 2:
            raise ValueError("a split needs at least one body block and a head")
        self.blocks = nn.ModuleList(blocks)
        self.freeze_head = False
        self.freeze_body = False
        self.trainable_tail: int | None = None  # when the body trains: only this many of its last blocks (None = all)
        self._body_output_size = self._find_out_features(blocks[-1])

    @staticmethod
    def _find_out_features(head: nn.Module) -> int:
        for module in reversed(list(head.modules())):
            if isinstance(module, nn.Linear):
                return module.in_features
        raise ValueError("the last block (the head) must contain an nn.Linear")

    @property
    def body(self) -> nn.ModuleList:
        return self.blocks[:-1]

    @property
    def head(self) -> nn.Module:
        return self.blocks[-1]

    def set_freeze_head(self, freeze: bool):
        if freeze and self.freeze_body:
            raise ValueError("Cannot freeze both head and body simultaneously.")
        self.freeze_head = freeze
        for p in self.head.parameters():
            p.requires_grad = not freeze

    def set_freeze_body(self, freeze: bool):
        if freeze and self.freeze_head:
            raise ValueError("Cannot freeze both head and body simultaneously.")
        self.freeze_body = freeze
        n_body = len(self.body)
        first_trainable = 0 if self.trainable_tail is None else max(0, n_body - self.trainable_tail)
        for i, block in enumerate(self.body):
            for p in block.parameters():
                p.requires_grad = (not freeze) and i >= first_trainable

    def body_parameters(self):
        return [p for block in self.body for p in block.parameters()]

    def head_parameters(self):
        return list(self.head.parameters())

    def get_body_output_size(self) -> int:
        return self._body_output_size

    def get_num_layers(self) -> int:
        return len(self.blocks)  # representations 0..n-1 are the input and the body blocks; the logits are the last

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                module.reset_parameters()
            elif isinstance(module, nn.BatchNorm2d):
                module.reset_running_stats()
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def reset_head_parameters(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        reps = [x]
        for block in self.body:
            x = block(x)
            reps.append(x.detach() if self.freeze_body else x)
        if not self.freeze_head:
            reps.append(self.head(x))
        return reps


# ---------------------------------------------------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------------------------------------------------
def _flatten_head(fc: nn.Module) -> nn.Module:
    return nn.Sequential(nn.Flatten(1), fc)


@register_split("resnet")
def split_resnet(net: nn.Module) -> list[nn.Module]:
    """Stem pieces, the four stages, the pooling, and flatten + fc as the head (torchvision-style ResNets)."""
    out = [net.conv1, net.bn1, nn.ReLU(inplace=False)]  # not in place: the stored bn1 representation must survive
    if getattr(net, "maxpool", None) is not None and not isinstance(net.maxpool, nn.Identity):
        out.append(net.maxpool)
    out += [net.layer1, net.layer2, net.layer3, net.layer4, net.avgpool, _flatten_head(net.fc)]
    return out


@register_split("vgg")
def split_vgg(net: nn.Module) -> list[nn.Module]:
    """Convolution blocks (each ends at a max pool), the pooled classifier trunk, and the last linear layer as head."""
    blocks, current = [], []
    for layer in net.features:
        current.append(layer)
        if isinstance(layer, nn.MaxPool2d):
            blocks.append(nn.Sequential(*current))
            current = []
    trunk = nn.Sequential(net.avgpool, nn.Flatten(1), *list(net.classifier.children())[:-1])
    return blocks + [trunk, list(net.classifier.children())[-1]]


@register_split("sequential")
def split_sequential(net: nn.Module) -> list[nn.Module]:
    """The children of any `nn.Sequential`, one block each (the last child must hold the head's Linear)."""
    return list(net.children())


@register_split("convnext")
def split_convnext(net: nn.Module) -> list[nn.Module]:
    """Stem, the four stages with the downsampling layers between them, the pooling, and norm + flatten + linear as head."""
    return list(net.features.children()) + [net.avgpool, net.classifier]


def family(name: str) -> str:
    if "convnext" in name:
        return "convnext"
    if "resnet" in name:
        return "resnet"
    if "vgg" in name:
        return "vgg"
    raise ValueError(f"no split registered for '{name}'; use blocks.BlockNet(your_split(net)) directly")


def build(name: str, num_classes: int) -> BlockNet:
    """A fresh (untrained) torchvision network of this name, cut into blocks and with its last layer sized to the classes."""
    if name == "resnet9":
        import models  # the 4-stage CIFAR-style ResNet used everywhere else lives next to the other architectures
        net = models.ResNet(models.BasicBlock, [1, 1, 1, 1])
    elif family(name) == "convnext":
        net = getattr(tv_models, name)(weights=None, num_classes=num_classes)
        # 32 px images: the 4x4 / stride 4 stem would leave an 8x8 map, so use 2x2 / stride 2 (16x16, down to 2x2)
        stem = net.features[0][0]
        net.features[0][0] = nn.Conv2d(stem.in_channels, stem.out_channels, kernel_size=2, stride=2)
        return BlockNet(SPLITS["convnext"](net))
    else:
        net = getattr(tv_models, name)(weights=None)
    if family(name) == "resnet":
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    else:
        last = net.classifier[-1]
        net.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return BlockNet(SPLITS[family(name)](net))
