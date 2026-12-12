import itertools
import json
import os

import dataset_registry
import run_main
import transforms
from type_defs import MetaConfig, MetaDatasetPair

SNAPSHOT = os.path.join(os.path.dirname(__file__), "data", "registry_snapshot.json")


def _current():
    out = {}
    for name in dataset_registry.DATASETS:
        for n_images, ts, vs, te, cap in itertools.product([1000, 50000, 70000], [1000, None], [None, 500], [None, 300], [None, 400]):
            pair = MetaDatasetPair(target=name, source="x", target_train_size=ts, target_val_size=vs, target_test_size=te)
            try:
                result = run_main.target_split_pcts(pair, name, n_images, 1000, MetaConfig.model_construct(target_val_size=cap))
            except ValueError:
                result = "ERR"
            out[f"{name}|{n_images}|{ts}|{vs}|{te}|{cap}"] = result
        for kind in ["none", "geometric"]:
            out[f"aug|{name}|{kind}"] = [repr(t) for t in transforms.train_augmentations(kind, name, 32)]
    return out


def test_splits_and_augmentation_match_the_name_based_rules_they_replaced():
    """The snapshot was taken from the code that guessed the family from the dataset name."""
    with open(SNAPSHOT) as f:
        expected = json.load(f)
    current = json.loads(json.dumps(_current(), default=str))
    assert current == expected


def test_all_registered_datasets_are_on_disk_with_matching_class_counts():
    for name in dataset_registry.DATASETS:
        assert dataset_registry.check(name) == []


def test_unknown_dataset_is_an_error():
    try:
        dataset_registry.get("Nope")
    except ValueError as e:
        assert "dataset_registry.py" in str(e)
    else:
        raise AssertionError("expected ValueError")
