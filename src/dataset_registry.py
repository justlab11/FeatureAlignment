"""
The datasets this project knows about, and what is true of each *family* of them.

Before this file existed the same facts were guessed from the dataset's name in several places (`"mnist" in name`,
`"cifar10" in name`, ...). Now a dataset is registered once, with its family, and everything else asks the registry:

    dataset_registry.get("SVHN").family          # "digits"
    dataset_registry.split_fractions("SVHN", n_images=..., train_size=1000)
    dataset_registry.augmentation_kind("Amazon") # "crop_flip"
    dataset_registry.check("SVHN")               # folder exists, class count matches the class folders

To add a dataset: add one `Dataset(...)` line to `_DATASETS`. A new family needs an entry in `FAMILIES`.
Only datasets in the registry get family defaults; a dataset that is not registered is an error with the list of names
that are, instead of silently being treated like an Office-31 set.
"""
import logging
import os
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Family:
    # (n_images, train_size) -> (train fraction, test fraction or None for "whatever train and val leave over")
    split: Callable[[int, int], tuple[float, float | None]]
    # which random geometric augmentation suits the images (see transforms.train_augmentations)
    augmentation: str


def _digits_split(n_images: int, train_size: int):
    # a small labelled target set; hold out 10% for test, the remaining images stay unused (and available to a paired source)
    return min(1.0, train_size / n_images), 0.1


def _cifar_split(n_images: int, train_size: int):
    return min(1.0, 4000 / n_images), None


def _office_split(n_images: int, train_size: int):
    return 0.8, None


FAMILIES: dict[str, Family] = {
    "digits": Family(split=_digits_split, augmentation="shift"),        # small shifts and tilts; no flips (2/5, 6/9)
    "cifar": Family(split=_cifar_split, augmentation="crop_flip"),
    "office": Family(split=_office_split, augmentation="crop_flip"),    # Office-31 / Office-Home
}


@dataclass(frozen=True)
class Dataset:
    name: str
    folder: str
    num_classes: int
    family: str


_DATASETS = [
    Dataset("MNIST", "data/mnist_32", 10, "digits"),
    Dataset("Gap_MNIST", "data/mnist_skip_32", 10, "digits"),
    Dataset("Texture_MNIST", "data/texture_mnist_32", 10, "digits"),
    Dataset("SVHN", "data/house_mnist_32", 10, "digits"),
    Dataset("Cifar10", "data/cifar10_32", 10, "cifar"),
    Dataset("Smear_Cifar10", "data/cifar10_smear_32", 10, "cifar"),
    Dataset("Cut_Cifar10", "data/cifar10_cut_32", 10, "cifar"),
    Dataset("Amazon", "data/amazon", 31, "office"),
    Dataset("DSLR", "data/dslr", 31, "office"),
    Dataset("Webcam", "data/webcam", 31, "office"),
    Dataset("Clipart", "data/Clipart", 65, "office"),
    Dataset("Real World", "data/RealWorld", 65, "office"),
    Dataset("Product", "data/Product", 65, "office"),
    Dataset("Art", "data/Art", 65, "office"),
]

DATASETS: dict[str, Dataset] = {d.name: d for d in _DATASETS}
assert all(d.family in FAMILIES for d in _DATASETS)


def get(name: str) -> Dataset:
    if name not in DATASETS:
        raise ValueError(f"Dataset '{name}' is not in dataset_registry.py (registered: {list(DATASETS)}). Add a Dataset(...) line there.")
    return DATASETS[name]


def family(name: str) -> Family:
    return FAMILIES[get(name).family]


def split_fractions(name: str, n_images: int, train_size: int) -> tuple[float, float | None]:
    """(train, test) fractions of the target dataset for this family; the caller adds validation and any explicit sizes."""
    return family(name).split(n_images, train_size)


def augmentation_kind(name: str) -> str:
    return family(name).augmentation


def check(dataset: "str | Dataset", root: str = ".") -> list[str]:
    """
    Problems with a registered dataset on disk: missing folder, no images, or a class count that does not match the
    class folders (the parent folder name of each image, as the dataset classes read it). Empty list = fine.
    """
    dataset = get(dataset) if isinstance(dataset, str) else dataset
    name = dataset.name
    folder = dataset.folder if os.path.isabs(dataset.folder) else os.path.join(root, dataset.folder)
    if not os.path.isdir(folder):
        return [f"{name}: folder {folder} does not exist"]
    classes = set()
    n_images = 0
    for dirpath, _, files in os.walk(folder):
        if files:
            classes.add(os.path.basename(dirpath))
            n_images += len(files)
    problems = []
    if n_images == 0:
        problems.append(f"{name}: {folder} contains no files")
    elif len(classes) != dataset.num_classes:
        problems.append(f"{name}: registry says {dataset.num_classes} classes but {folder} has {len(classes)} class folders")
    return problems
