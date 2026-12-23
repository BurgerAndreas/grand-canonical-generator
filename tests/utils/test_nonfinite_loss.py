import pytest
import torch

from grand_canonical_generator.utils.nonfinite_loss import (
    NONFINITE_TRAIN_LOSS_MESSAGE,
    raise_if_nonfinite_loss,
    record_nonfinite_loss,
)


def test_finite_loss_does_not_raise():
    flag = record_nonfinite_loss(None, torch.tensor(1.25))
    assert flag.dtype == torch.bool
    assert not bool(flag.item())
    raise_if_nonfinite_loss(flag)
    raise_if_nonfinite_loss(None)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_loss_latches_and_raises(bad):
    flag = record_nonfinite_loss(None, torch.tensor(0.5))
    flag = record_nonfinite_loss(flag, torch.tensor(bad))
    flag = record_nonfinite_loss(flag, torch.tensor(0.5))
    with pytest.raises(RuntimeError, match=NONFINITE_TRAIN_LOSS_MESSAGE):
        raise_if_nonfinite_loss(flag)
