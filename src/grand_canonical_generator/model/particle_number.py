"""Particle-number models with normalized grand-canonical probabilities."""

from __future__ import annotations
import torch
from torch import nn


class _ParticleNumberModel(nn.Module):
    """Common normalized-likelihood interface for finite particle-number models."""

    @property
    def canonical_logits(self) -> torch.Tensor:
        raise NotImplementedError

    @property
    def min_particle_number(self) -> int:
        """Smallest particle number in the enumerated support."""
        return int(self.particle_numbers[0].item())

    @property
    def max_particle_number(self) -> int:
        """Largest particle number in the enumerated support."""
        return int(self.particle_numbers[-1].item())

    @staticmethod
    def _as_batch(beta_mu: torch.Tensor | float) -> torch.Tensor:
        value = torch.as_tensor(beta_mu)
        if not value.is_floating_point():
            value = value.float()
        if value.ndim == 0:
            value = value.unsqueeze(0)
        if value.ndim == 2 and value.shape[1] == 1:
            value = value[:, 0]
        if value.ndim != 1:
            raise ValueError(
                "beta_mu must be a scalar, [batch], or [batch, 1] tensor; "
                f"got shape {tuple(value.shape)}"
            )
        return value

    def logits(self, beta_mu: torch.Tensor | float) -> torch.Tensor:
        """Return normalized-model logits for every condition and particle number."""
        beta_mu = self._as_batch(beta_mu).to(
            device=self.particle_numbers.device,
            dtype=self.canonical_logits.dtype,
        )
        logits = self.canonical_logits.unsqueeze(0) + beta_mu.unsqueeze(1) * self.particle_numbers
        if getattr(self, "include_factorial", False):
            logits = logits - torch.lgamma(self.particle_numbers + 1.0).unsqueeze(0)
        return logits

    def log_prob(
        self, particle_numbers: torch.Tensor, beta_mu: torch.Tensor | float
    ) -> torch.Tensor:
        """Evaluate log probabilities of observed particle_numbers."""
        beta_mu = self._as_batch(beta_mu)
        target = torch.as_tensor(particle_numbers, device=beta_mu.device)
        if target.ndim == 0:
            target = target.unsqueeze(0)
        target = target.reshape(-1).long()
        if target.numel() != beta_mu.numel():
            raise ValueError("particle_numbers and beta_mu must have the same batch size")
        indices = target - self.min_particle_number
        if ((indices < 0) | (indices >= self.particle_numbers.numel())).any():
            raise ValueError(
                f"observed particle number lies outside [{self.min_particle_number}, {self.max_particle_number}]"
            )
        log_probs = torch.log_softmax(self.logits(beta_mu), dim=-1)
        return log_probs.gather(1, indices.to(log_probs.device).unsqueeze(1)).squeeze(1)

    def negative_log_likelihood(
        self,
        particle_numbers: torch.Tensor,
        beta_mu: torch.Tensor | float,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Return negative particle number log likelihood with the requested reduction."""
        losses = -self.log_prob(particle_numbers, beta_mu)
        if reduction == "none":
            return losses
        if reduction == "mean":
            return losses.mean()
        if reduction == "sum":
            return losses.sum()
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")

    @torch.no_grad()
    def sample(
        self,
        beta_mu: torch.Tensor | float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw one terminal particle number for every chemical-potential condition."""
        probabilities = torch.softmax(self.logits(beta_mu), dim=-1)
        indices = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        return self.particle_numbers[indices].long()

    def probabilities(self, beta_mu: torch.Tensor | float) -> torch.Tensor:
        """Return normalized particle-number probabilities for every condition."""
        return torch.softmax(self.logits(beta_mu), dim=-1)


class UnconstrainedConditionalParticleNumberModel(_ParticleNumberModel):
    """Generic MLP model without exact chemical-potential reweighting.

    This model supplies an unconstrained particle-number ablation. It receives
    ``beta_mu`` as an ordinary scalar feature and predicts one free logit per
    particle number. Consequently, it must learn both the state-specific particle-number
    distributions and their interpolation across chemical potential from data.
    """

    def __init__(
        self,
        max_particle_number: int,
        min_particle_number: int = 0,
        hidden_dim: int = 64,
        num_hidden_layers: int = 2,
        condition_center: float = 0.0,
        condition_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if min_particle_number < 0 or max_particle_number < min_particle_number:
            raise ValueError(
                "particle-number support must satisfy "
                "0 <= min_particle_number <= max_particle_number"
            )
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if num_hidden_layers < 0:
            raise ValueError("num_hidden_layers must be non-negative")
        if condition_scale <= 0.0:
            raise ValueError("condition_scale must be positive")

        particle_numbers = torch.arange(
            min_particle_number, max_particle_number + 1, dtype=torch.float32
        )
        self.register_buffer("particle_numbers", particle_numbers)
        self.condition_center = float(condition_center)
        self.condition_scale = float(condition_scale)

        layers: list[nn.Module] = []
        input_dim = 1
        for _ in range(num_hidden_layers):
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.SiLU()))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, particle_numbers.numel()))
        self.network = nn.Sequential(*layers)

    @property
    def canonical_logits(self) -> torch.Tensor:
        """Reject a thermodynamic interpretation of the conditional logits."""
        raise AttributeError(
            "UnconstrainedConditionalParticleNumberModel has no canonical logits"
        )

    def logits(self, beta_mu: torch.Tensor | float) -> torch.Tensor:
        """Predict free particle number logits from the scalar chemical potential."""
        parameter = next(self.network.parameters())
        beta_mu = self._as_batch(beta_mu).to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        condition = (
            (beta_mu - self.condition_center) / self.condition_scale
        ).unsqueeze(1)
        logits = self.network(condition)
        return logits - logits[:, :1]


class MLPCanonicalLogitParticleNumberModel(_ParticleNumberModel):
    """Parameterize the chemical-potential-independent logit ``a(N)`` by MLP.

    The network receives normalized particle number and emits one scalar per
    queried particle number.  Subtracting the value at the first supported particle number fixes
    the irrelevant additive gauge.  Chemical potential is not an MLP input;
    :class:`_ParticleNumberModel` applies the exact ``beta_mu * N`` tilt.
    """

    def __init__(
        self,
        max_particle_number: int,
        min_particle_number: int = 0,
        hidden_dim: int = 64,
        num_hidden_layers: int = 2,
        particle_number_center: float | None = None,
        particle_number_scale: float | None = None,
        include_factorial: bool = True,
        reference_log_volume: float = 0.0,
        zero_initialize_output: bool = False,
    ) -> None:
        super().__init__()
        if min_particle_number < 0 or max_particle_number < min_particle_number:
            raise ValueError(
                "particle-number support must satisfy "
                "0 <= min_particle_number <= max_particle_number"
            )
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if num_hidden_layers < 0:
            raise ValueError("num_hidden_layers must be non-negative")

        particle_numbers = torch.arange(
            min_particle_number, max_particle_number + 1, dtype=torch.float32
        )
        self.register_buffer("particle_numbers", particle_numbers)
        default_center = 0.5 * float(min_particle_number + max_particle_number)
        default_scale = max(0.5 * float(max_particle_number - min_particle_number), 1.0)
        self.particle_number_center = (
            default_center if particle_number_center is None else float(particle_number_center)
        )
        self.particle_number_scale = default_scale if particle_number_scale is None else float(particle_number_scale)
        if self.particle_number_scale <= 0.0:
            raise ValueError("particle_number_scale must be positive")
        normalized = ((particle_numbers - self.particle_number_center) / self.particle_number_scale).unsqueeze(1)
        self.register_buffer("normalized_particle_numbers", normalized)

        layers: list[nn.Module] = []
        input_dim = 1
        for _ in range(num_hidden_layers):
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.SiLU()))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)
        if zero_initialize_output:
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)
        self.include_factorial = bool(include_factorial)
        self.reference_log_volume = float(reference_log_volume)

    @property
    def canonical_logits(self) -> torch.Tensor:
        """Return MLP logits with their irrelevant additive offset removed."""
        values = self.network(self.normalized_particle_numbers).squeeze(-1)
        reference = self.reference_log_volume * (self.particle_numbers - self.particle_numbers[0])
        return reference + values - values[0]
