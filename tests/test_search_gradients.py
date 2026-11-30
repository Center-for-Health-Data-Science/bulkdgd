import pytest
import torch
from torch import nn

from bulkdgd.core.models import BulkDGD


def _module_fixture():

    module = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))

    module[1].bias.requires_grad_(False)

    return module


def test_parameters_stop_tracking_gradients_inside_the_block():

    module = _module_fixture()

    with BulkDGD._parameters_without_gradients(module):

        assert not any(p.requires_grad for p in module.parameters())

    assert [p.requires_grad for p in module.parameters()] == \
        [True, True, True, False]


def test_parameters_are_restored_after_an_error():

    module = _module_fixture()

    with pytest.raises(RuntimeError):

        with BulkDGD._parameters_without_gradients(module):

            raise RuntimeError("stop")

    assert [p.requires_grad for p in module.parameters()] == \
        [True, True, True, False]


def test_parameters_get_no_gradients_from_a_loss_in_the_block():

    module = _module_fixture()

    weights = [p.detach().clone() for p in module.parameters()]

    rep = torch.zeros(4, 3, requires_grad = True)

    optimizer = torch.optim.AdamW([rep], lr = 0.1)

    with BulkDGD._parameters_without_gradients(module):

        for _ in range(3):

            optimizer.zero_grad()

            module(rep).sum().backward()

            optimizer.step()

    assert rep.grad is not None

    assert all(p.grad is None for p in module.parameters())

    assert all(torch.equal(w, p) for w, p in
               zip(weights, module.parameters()))
