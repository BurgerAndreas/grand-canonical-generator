"""The experimental shell must be C1 and preserve the interior field."""

import torch
import pytest
from grand_canonical_generator.model.backbones.dit import cosine_cutoff_envelope


def test_shell_preserves_interior_and_has_zero_boundary_derivatives():
    r = torch.tensor(
        [0.0, 2.0, 2.8, 2.9, 3.0, 3.1], dtype=torch.float64, requires_grad=True
    )
    value = cosine_cutoff_envelope(r, 3.0, 0.2)
    torch.testing.assert_close(
        value, torch.tensor([1.0, 1.0, 1.0, 0.5, 0.0, 0.0], dtype=r.dtype)
    )
    (derivative,) = torch.autograd.grad(value.sum(), r)
    torch.testing.assert_close(
        derivative[[0, 1, 2, 4, 5]], torch.zeros(5, dtype=r.dtype), atol=1e-12, rtol=0
    )
    assert derivative[3] < 0


def test_shell_derivative_agrees_with_finite_difference():
    r = torch.tensor([2.81, 2.86, 2.93, 2.99], dtype=torch.float64, requires_grad=True)
    y = cosine_cutoff_envelope(r, 3.0, 0.2)
    (derivative,) = torch.autograd.grad(y.sum(), r)
    eps = 1e-6
    finite = (
        cosine_cutoff_envelope(r.detach() + eps, 3.0, 0.2)
        - cosine_cutoff_envelope(r.detach() - eps, 3.0, 0.2)
    ) / (2 * eps)
    torch.testing.assert_close(derivative, finite, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("width", [0.0, -0.1, 3.1])
def test_invalid_shell_width(width):
    with pytest.raises(ValueError):
        cosine_cutoff_envelope(torch.tensor([2.0]), 3.0, width)


def test_default_is_legacy_envelope():
    r = torch.linspace(0, 4, 100)
    expected = 0.5 * (torch.cos(torch.pi * (r / 3.0).clamp(0, 1)) + 1)
    assert torch.equal(cosine_cutoff_envelope(r, 3.0), expected)
