"""Periodic coordinate sources with known normalized mathematical densities."""

from __future__ import annotations

import itertools

import torch

from grand_canonical_generator.utils.periodic import BoxLike, torch_box, uniform_centered, wrap_centered


class UniformPeriodicSource:
    """Independent uniform base distribution on an orthorhombic three-torus."""

    def sample(
        self,
        num_particles: int,
        box: BoxLike,
        *,
        device=None,
        dtype=None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return uniform_centered(
            (int(num_particles), 3),
            box,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    def log_prob(self, coordinates: torch.Tensor, box: BoxLike) -> torch.Tensor:
        box_tensor = torch_box(box, coordinates)
        volume = box_tensor.pow(3) if box_tensor.ndim == 0 else box_tensor.prod()
        return (-torch.log(volume)).expand(coordinates.shape[0])


class WrappedGaussianSource:
    """Independent diagonal Gaussian wrapped onto an orthorhombic torus.

    The mathematical density is the normalized infinite image sum. ``log_prob``
    evaluates its symmetric finite-image truncation; ``image_radius`` controls
    the numerical accuracy without introducing an unknown packing integral.
    """

    def __init__(self, sigma_fraction: float = 0.25, image_radius: int = 2):
        self.sigma_fraction = float(sigma_fraction)
        self.image_radius = int(image_radius)
        if self.sigma_fraction <= 0 or self.image_radius < 0:
            raise ValueError(
                "sigma_fraction must be positive and image_radius nonnegative"
            )

    def sample(
        self,
        num_particles: int,
        box: BoxLike,
        *,
        device=None,
        dtype=None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        template = torch.empty((int(num_particles), 3), device=device, dtype=dtype)
        box_tensor = torch_box(box, template)
        sigma = self.sigma_fraction * box_tensor
        noise = torch.randn(
            template.shape, device=device, dtype=dtype, generator=generator
        )
        return wrap_centered(noise * sigma, box_tensor)

    def component_log_prob(
        self, coordinates: torch.Tensor, mean: torch.Tensor, box: BoxLike
    ) -> torch.Tensor:
        box_tensor = torch_box(box, coordinates)
        sigma = (self.sigma_fraction * box_tensor).expand(coordinates.shape[-1])
        shifts = torch.tensor(
            list(
                itertools.product(
                    range(-self.image_radius, self.image_radius + 1), repeat=3
                )
            ),
            device=coordinates.device,
            dtype=coordinates.dtype,
        )
        images = coordinates[:, None, :] + shifts[None, :, :] * box_tensor
        delta = (images - mean) / sigma
        normalizer = (
            torch.log(sigma).sum() + 1.5 * coordinates.new_tensor(2.0 * torch.pi).log()
        )
        return torch.logsumexp(-0.5 * delta.square().sum(-1) - normalizer, dim=1)

    def log_prob(self, coordinates: torch.Tensor, box: BoxLike) -> torch.Tensor:
        return self.component_log_prob(coordinates, coordinates.new_zeros(3), box)


class WrappedMoGSource(WrappedGaussianSource):
    """Equal-weight wrapped Gaussian mixture at all orthorhombic octants."""

    def __init__(self, sigma_fraction: float = 0.125, image_radius: int = 2):
        super().__init__(sigma_fraction=sigma_fraction, image_radius=image_radius)

    @staticmethod
    def centers(box: BoxLike, reference: torch.Tensor) -> torch.Tensor:
        box_tensor = torch_box(box, reference)
        signs = reference.new_tensor(list(itertools.product((-1.0, 1.0), repeat=3)))
        return 0.25 * signs * box_tensor

    def sample(
        self,
        num_particles: int,
        box: BoxLike,
        *,
        device=None,
        dtype=None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        template = torch.empty((int(num_particles), 3), device=device, dtype=dtype)
        centers = self.centers(box, template)
        assignments = torch.randint(
            len(centers), (len(template),), device=template.device, generator=generator
        )
        box_tensor = torch_box(box, template)
        sigma = self.sigma_fraction * box_tensor
        noise = torch.randn(
            template.shape, device=device, dtype=dtype, generator=generator
        )
        return wrap_centered(centers[assignments] + noise * sigma, box_tensor)

    def log_prob(self, coordinates: torch.Tensor, box: BoxLike) -> torch.Tensor:
        centers = self.centers(box, coordinates)
        component_lp = torch.stack(
            [self.component_log_prob(coordinates, center, box) for center in centers],
            dim=1,
        )
        return (
            torch.logsumexp(component_lp, dim=1)
            - coordinates.new_tensor(len(centers)).log()
        )


def periodic_source(family: str):
    """Construct a general-purpose normalized periodic source by name."""
    family = str(family).lower()
    if family == "uniform":
        return UniformPeriodicSource()
    if family == "gaussian":
        return WrappedGaussianSource()
    if family == "mog":
        return WrappedMoGSource()
    raise ValueError(f"unknown periodic source family {family!r}")
