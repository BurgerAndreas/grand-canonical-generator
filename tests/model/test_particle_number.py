"""Particle-number normalization, chemical-potential tilt, factorial ablations and gradients."""

import pytest
import torch
from grand_canonical_generator.model.particle_number import (
    MLPCanonicalLogitParticleNumberModel,
    UnconstrainedConditionalParticleNumberModel,
)


@pytest.mark.parametrize("factorial", [False, True])
def test_normalization_exact_tilt_and_gradients(factorial):
    model = MLPCanonicalLogitParticleNumberModel(
        max_particle_number=8, hidden_dim=8, include_factorial=factorial
    )
    mu = torch.tensor([-1.0, 0.5])
    logp = torch.log_softmax(model.logits(mu), -1)
    torch.testing.assert_close(logp.exp().sum(-1), torch.ones(2))
    shift = (logp[1, 5] - logp[1, 1]) - (logp[0, 5] - logp[0, 1])
    torch.testing.assert_close(shift, (mu[1] - mu[0]) * 4)
    model.negative_log_likelihood(torch.tensor([0, 8]), mu).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


@pytest.mark.parametrize("factorial", [False, True])
def test_zero_residual_reference_and_sampling_support(factorial):
    model = MLPCanonicalLogitParticleNumberModel(
        max_particle_number=8, include_factorial=factorial, zero_initialize_output=True
    )
    expected = torch.zeros(9)
    if factorial:
        expected = expected - torch.lgamma(torch.arange(9.0) + 1)
    torch.testing.assert_close(model.logits(0.0)[0], expected)
    draws = model.sample(torch.linspace(-1000, 1000, 100))
    assert draws.min() >= 0 and draws.max() <= 8
    assert torch.isfinite(model.logits(torch.tensor([-1000.0, 1000.0]))).all()


def test_factorial_is_default_and_invalid_particle_numbers_fail():
    model = MLPCanonicalLogitParticleNumberModel(max_particle_number=8)
    assert model.include_factorial
    with pytest.raises(ValueError, match="outside"):
        model.negative_log_likelihood(torch.tensor([9]), torch.tensor([0.0]))


def test_zero_residual_mlp_matches_supported_poisson():
    model = MLPCanonicalLogitParticleNumberModel(
        max_particle_number=12, reference_log_volume=0.7, zero_initialize_output=True
    )
    mu = torch.tensor([-1.0, 0.5])
    reference = torch.distributions.Poisson(
        torch.exp(mu[:, None] + 0.7)
    ).log_prob(model.particle_numbers)
    reference = reference - torch.logsumexp(reference, dim=1, keepdim=True)
    torch.testing.assert_close(torch.log_softmax(model.logits(mu), dim=1), reference)
    model.negative_log_likelihood(torch.tensor([0, 4]), mu).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    assert model.network[-1].weight.grad.abs().sum() > 0


def test_mlp_unconstrained_normalization_gradients_and_sampling():
    model = UnconstrainedConditionalParticleNumberModel(max_particle_number=12, hidden_dim=8)
    mu = torch.tensor([-1.0, 0.5])
    probabilities = model.probabilities(mu)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(2))
    model.negative_log_likelihood(torch.tensor([0, 4]), mu).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    draws = model.sample(mu)
    assert ((draws >= 0) & (draws <= 12)).all()
