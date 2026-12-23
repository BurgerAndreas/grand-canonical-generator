"""Exactly solvable 2D trapped gas with attractive harmonic pair interactions.

At beta=Lambda=1, U_N = sum_i r_i^T K r_i/2
+ coupling/2 sum_{i<j}|r_i-r_j|^2 + N log(2*pi/sqrt(det K)).
The per-particle constant fixes Q1=1; it does not affect configurations.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import norm


@dataclass(frozen=True)
class HarmonicGas:
    """Attraction narrows fixed-N marginals as N increases."""

    kx: float = 1.0
    ky: float = 2.0
    coupling: float = 0.8

    def __post_init__(self):
        if not np.isfinite([self.kx, self.ky, self.coupling]).all():
            raise ValueError('Parameters must be finite')
        if min(self.kx,self.ky) <= 0 or self.coupling < 0:
            raise ValueError('Trap stiffnesses must be positive; coupling nonnegative')

    def log_partition(self, n):
        """Canonical Z_N including indistinguishability, with Z_0=Z_1=1."""
        n = np.asarray(n)
        return -gammaln(n+1) - .5*(n-1)*(
            np.log1p(self.coupling*n/self.kx)+np.log1p(self.coupling*n/self.ky))

    def count_distribution(self, mu, max_n=1024):
        """Evaluate the infinite count sum with a certified negligible tail.

        Q_N decreases with N. Thus subsequent unnormalized weight ratios
        are bounded by exp(mu)/(N+1); a geometric bound controls the tail.
        The returned law is normalized on the retained numerical support.
        """
        if not np.isfinite(mu):
            raise ValueError('Chemical potential must be finite')
        n = np.arange(max_n+1)
        logw = mu*n+self.log_partition(n)
        logxi = logsumexp(logw)
        ratio = np.exp(mu)/(max_n+2)
        if ratio >= 1:
            raise ValueError('Increase max_n to certify the count tail')
        log_tail_bound = float(mu*(max_n+1)+self.log_partition(max_n+1)
                               - np.log1p(-ratio)-logxi)
        if log_tail_bound > np.log(1e-12):
            raise ValueError('Increase max_n: omitted count probability exceeds tolerance')
        return n, np.exp(logw-logxi), log_tail_bound

    def mu_for_mean(self, mean):
        if not 0 < mean < 20:
            raise ValueError('This toy calibration supports mean counts in (0,20)')
        return brentq(lambda mu: np.dot(*self.count_distribution(mu)[:2])-mean,
                      min(-10.,np.log(mean)-2),6.1)

    def marginal_variance(self, n):
        """Variance of one particle at fixed N, for each spatial axis."""
        n = np.asarray(n)
        if np.any(n < 1):
            raise ValueError('A one-particle marginal requires N >= 1')
        k = np.array([self.kx,self.ky])
        return 1/(n[...,None]*k)+(1-1/n[...,None])/(k+self.coupling*n[...,None])

    def projected_density(self, grid, mu, axis=0):
        """Normalized marginal for particles pooled across configurations.

        Its mixing weights are N*P_mu(N)/E_mu[N], not P_mu(N).
        """
        n,p,_ = self.count_distribution(mu)
        variance = self.marginal_variance(n[1:])[:,axis]
        return (n[1:]*p[1:]/(n@p)) @ norm.pdf(
            np.asarray(grid)[None,:],scale=np.sqrt(variance)[:,None])

    def sample(self, rng, num_configurations, mu):
        n,p,log_tail = self.count_distribution(mu)
        counts = rng.choice(n,num_configurations,p=p)
        offsets = np.r_[0,np.cumsum(counts)]
        source = rng.normal(size=(offsets[-1],2))
        positions = np.empty_like(source)
        k = np.array([self.kx,self.ky])
        for count in np.unique(counts):
            if count == 0:
                continue
            ids = np.flatnonzero(counts==count)
            indices = offsets[ids,None]+np.arange(count)
            z = source[indices]
            center = z.mean(axis=1,keepdims=True)
            positions[indices] = (z-center)/np.sqrt(k+self.coupling*count)+center/np.sqrt(k)
        return {'counts':counts,'offsets':offsets,'positions':positions,
                'log_omitted_count_probability_bound':log_tail}
