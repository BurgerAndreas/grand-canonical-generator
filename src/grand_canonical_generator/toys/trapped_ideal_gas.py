"""Continuous 2D ideal gas in a double-well external potential.

Reduced units beta = Lambda = 1. The normalized one-body density f is a
rotated two-Gaussian mixture; V = -log(f), Q1 = integral exp(-V) = 1.
Thus Xi = exp(exp(mu)), N ~ Poisson(exp(mu)), and r_i | N are iid f.
Coordinates cover R^2: there are no sites, walls, particle cap, or pair forces.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp, ndtr


@dataclass(frozen=True)
class DoubleWellGas:
    """An exact target and its Gaussian-to-target probability flow."""

    separation: float = 1.35
    sigma_parallel: float = 0.38
    sigma_perpendicular: float = 0.52
    angle: float = np.pi / 7

    def __post_init__(self):
        if not np.isfinite([self.separation, self.sigma_parallel,
                            self.sigma_perpendicular, self.angle]).all():
            raise ValueError('Parameters must be finite')
        if self.separation < 0 or min(self.sigma_parallel, self.sigma_perpendicular) <= 0:
            raise ValueError('Separation must be nonnegative and widths positive')

    @property
    def rotation(self):
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.array([[c, -s], [s, c]])

    def _parameters(self, t):
        if not 0 <= t <= 1:
            raise ValueError('Flow time must lie in [0, 1]')
        return t * self.separation, 1 + t * (self.sigma_parallel - 1), 1 + t * (self.sigma_perpendicular - 1)

    def log_density(self, positions, t=1.0):
        """Normalized one-particle log density on R^2 at flow time t."""
        a, sx, sy = self._parameters(t)
        uv = np.asarray(positions) @ self.rotation
        u, v = uv[..., 0], uv[..., 1]
        modes = np.stack([-.5*((u-a)/sx)**2, -.5*((u+a)/sx)**2], axis=-1)
        return logsumexp(modes, axis=-1) - np.log(2 * sx * sy * 2 * np.pi) - .5*(v/sy)**2

    def potential(self, positions):
        """External potential in kT units, with fixed energy zero Q1=1."""
        return -self.log_density(positions)

    def transport(self, source, t=1.0):
        """Exact quantile flow of iid standard Gaussian points (float precision).

        At time t the principal-axis density is an equal Gaussian mixture
        centered at +/-t*a with widths 1+t*(sigma-1). Invert its CDF by
        52 bisections. Symmetry and survival probabilities avoid tail cancellation.
        Source and result are both in physical (rotated) coordinates.
        """
        a, sx, sy = self._parameters(t)
        source = np.asarray(source, dtype=float)
        if source.shape[-1] != 2 or not np.isfinite(source).all():
            raise ValueError('Source must contain finite two-dimensional points')
        uv = source @ self.rotation
        u, v = uv[..., 0], uv[..., 1]
        if t == 0:
            return source.copy()
        tail = ndtr(-np.abs(u))
        lo = np.zeros_like(u)
        hi = a + sx * (np.abs(u) + 2)
        for _ in range(52):
            mid = (lo + hi) / 2
            survival = .5 * (ndtr((a-mid)/sx) + ndtr((-a-mid)/sx))
            lo = np.where(survival > tail, mid, lo)
            hi = np.where(survival > tail, hi, mid)
        result = np.stack([np.sign(u)*(lo+hi)/2, sy*v], axis=-1)
        return result @ self.rotation.T

    def velocity(self, positions, t):
        """Analytic velocity whose ODE realizes the same probability flow."""
        a, sx, sy = self._parameters(t)
        uv = np.asarray(positions) @ self.rotation
        u, v = uv[..., 0], uv[..., 1]
        posterior_sign = np.tanh(a*u/sx**2)
        du = self.separation*posterior_sign + (self.sigma_parallel-1)/sx*(u-a*posterior_sign)
        dv = (self.sigma_perpendicular-1)/sy*v
        return np.stack([du, dv], axis=-1) @ self.rotation.T

    def joint_log_density(self, positions, chemical_potential):
        """Density for N and an ordered coordinate array, including 1/N! once."""
        n = len(positions)
        return -np.exp(chemical_potential) + n*chemical_potential - gammaln(n+1) + self.log_density(positions).sum()

    def sample(self, rng, num_configurations, chemical_potential, method='transport'):
        """Packed independent configurations, including empty configurations.

        offsets[i]:offsets[i+1] indexes configuration i. `direct` draws mixture
        components independently, providing a reference independent of the flow.
        """
        if not np.isfinite(chemical_potential):
            raise ValueError('Chemical potential must be finite')
        if method not in {'transport', 'direct'}:
            raise ValueError('Method must be transport or direct')
        counts = rng.poisson(np.exp(chemical_potential), size=num_configurations)
        offsets = np.r_[0, np.cumsum(counts)]
        source = rng.standard_normal((int(offsets[-1]), 2))
        if method == 'transport':
            positions = self.transport(source)
        else:
            uv = source * [self.sigma_parallel, self.sigma_perpendicular]
            uv[:, 0] += self.separation * rng.choice([-1, 1], len(source))
            positions = uv @ self.rotation.T
        return {'counts': counts, 'offsets': offsets, 'positions': positions, 'source': source}
