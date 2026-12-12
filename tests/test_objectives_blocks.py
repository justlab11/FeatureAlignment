import torch

import blocks
import helpers
import models
import objectives
from losses import ISEBSW, mmdfuse


def test_objective_equals_the_old_layer_loss():
    torch.manual_seed(0)
    target = [torch.randn(8, 3, 4, 4), torch.randn(8, 16), torch.randn(8, 10)]
    source = [torch.randn(8, 3, 4, 4, requires_grad=True), torch.randn(8, 16), torch.randn(8, 10)]
    labels = torch.randint(0, 10, (8,))
    for name, criterion in (("ebsw", ISEBSW), ("mmdfuse", mmdfuse)):
        torch.manual_seed(1)
        old = sum(helpers.compute_layer_loss(target, source, labels, l, criterion, "cpu") for l in range(3))
        torch.manual_seed(1)
        new = objectives.Objective(name)(target, source, labels, [0, 1, 2], "cpu")
        assert torch.equal(old, new)


def test_unknown_objective_options_are_errors():
    for kwargs in ({"divergence": "x"}, {"output_anchor": "x"}, {"layer_weighting": "x"}):
        try:
            objectives.Objective(**kwargs)
        except ValueError:
            continue
        raise AssertionError(kwargs)


def test_blocknet_matches_dynamicresnet_with_shared_weights():
    for name in ("resnet9", "resnet18"):
        old = models.DynamicResNet(name, 10).eval()
        new = blocks.BlockNet(blocks.split_resnet(old.model)).eval()
        x = torch.randn(4, 3, 32, 32)
        expected = [t.clone() for t in old(x)][: new.get_num_layers() + 1]
        got = new(x)
        assert len(got) == new.get_num_layers() + 1 == old.get_num_layers() + 1
        assert all(torch.equal(a, b) for a, b in zip(expected, got))
        assert new.get_body_output_size() == old.get_body_output_size()


def test_trainable_tail_limits_which_blocks_train():
    net = blocks.build("resnet9", 10)
    net.trainable_tail = 2
    net.set_freeze_head(False)
    net.set_freeze_body(False)
    trainable = [sum(p.requires_grad for p in b.parameters()) for b in net.blocks]
    assert trainable[:6] == [0] * 6 and trainable[6] > 0 and trainable[-1] > 0
