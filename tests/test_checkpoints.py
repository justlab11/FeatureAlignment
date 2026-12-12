import logging

import pytest
import torch

import checkpoints


def _model():
    return torch.nn.Linear(3, 2)


def test_matching_metadata_is_silent_and_mismatch_warns(tmp_path, caplog):
    checkpoints.set_run_meta(target="SVHN", num_classes=10)
    path = str(tmp_path / "m.pt")
    checkpoints.save(_model(), path, num_epochs=1)

    with caplog.at_level(logging.WARNING):
        checkpoints.load(_model(), path, expect={"target": "SVHN", "num_epochs": 1})
    assert not caplog.records

    with caplog.at_level(logging.WARNING):
        checkpoints.load(_model(), path, expect={"target": "MNIST", "num_epochs": 2})
    assert "target: file has 'SVHN', this run has 'MNIST'" in caplog.text
    assert "num_epochs: file has 1, this run has 2" in caplog.text


def test_strict_mode_raises(tmp_path):
    checkpoints.set_run_meta(target="SVHN")
    path = str(tmp_path / "m.pt")
    checkpoints.save(_model(), path)
    with pytest.raises(RuntimeError):
        checkpoints.load(_model(), path, expect={"target": "MNIST"}, strict=True)


def test_legacy_bare_state_dict_still_loads(tmp_path, caplog):
    path = str(tmp_path / "old.pt")
    model = _model()
    torch.save(model.state_dict(), path)
    with caplog.at_level(logging.WARNING):
        assert checkpoints.load(_model(), path, expect={"target": "SVHN"}) is None
    assert "no metadata" in caplog.text
    assert set(checkpoints.read_state_dict(path)) == set(model.state_dict())


def test_file_loads_with_weights_only(tmp_path):
    path = str(tmp_path / "m.pt")
    checkpoints.save(_model(), path, val_acc=0.5)
    torch.load(path, weights_only=True)
