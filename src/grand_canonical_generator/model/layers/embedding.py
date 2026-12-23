import torch.nn as nn
import torch
import math
import os


_FUSE_GEOMETRY = os.environ.get("GRAND_CANONICAL_GENERATOR_FUSE_GEOMETRY", "0") == "1"


def _rbf_features(distances, centers, sigma):
    distances = distances.reshape(-1)
    gamma = 1.0 / (torch.abs(sigma) + 1e-5).square()
    return torch.exp(-gamma * (distances.unsqueeze(-1) - centers).square())


def _fourier_features(displacements, freqs, box_size):
    flat = displacements.reshape(-1, 3)
    phase = (
        2.0
        * math.pi
        * flat.unsqueeze(-1)
        * freqs.view(1, 1, -1)
        / box_size.view(1, -1, 1)
    )
    return torch.cat([phase.sin(), phase.cos()], dim=-1).flatten(start_dim=1)


def _random_fourier_features(distances, omega, phase, scale):
    flat = distances.reshape(-1)
    return scale * torch.cos(flat.unsqueeze(-1) * omega + phase)


if _FUSE_GEOMETRY and hasattr(torch, "compile"):
    # These functions contain only pointwise/broadcast work and concatenation;
    # torch.compile lowers them to a small number of fused CUDA kernels while
    # leaving the following projection GEMM on the vendor-optimized path.
    _rbf_features_fused = torch.compile(_rbf_features, dynamic=True, mode="reduce-overhead")
    _fourier_features_fused = torch.compile(
        _fourier_features, dynamic=True, mode="reduce-overhead"
    )
    _random_fourier_features_fused = torch.compile(
        _random_fourier_features, dynamic=True, mode="reduce-overhead"
    )
else:
    _rbf_features_fused = _rbf_features
    _fourier_features_fused = _fourier_features
    _random_fourier_features_fused = _random_fourier_features


class Embedding(nn.Module):
    """
    Advanced embedding layer for node features.

    Structure:
    Input Indices -> Lookup -> Linear -> Norm -> Activation -> Dropout -> Output
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        out_dim: int = None,
        dropout: float = 0.0,
    ):
        """
        Args:
            num_embeddings: Vocabulary size (e.g., number of unique node types).
            embedding_dim: Size of the initial lookup vector.
            out_dim: Size of the output vector (if None, typically matches embedding_dim).
            dropout: Probability of dropout.
        """
        super().__init__()

        # If out_dim isn't specified, keep dimensions constant
        if out_dim is None:
            out_dim = embedding_dim

        # 1. The Base Lookup
        self.emb = nn.Embedding(num_embeddings, embedding_dim)

        # 2. The Feature Projection Block (MLP)
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Optional: Initialize weights specifically for embeddings if needed
        self._init_weights()

    def _init_weights(self):
        # Xavier initialization often works better than default for projections
        nn.init.xavier_uniform_(self.emb.weight)
        for module in self.projection.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, x):
        # x shape: [batch_size, num_nodes] or [num_nodes]

        # Get raw vectors
        x_emb = self.emb(x)

        # Apply non-linearity and normalization
        x_out = self.projection(x_emb)

        return x_out


class SinusoidalEncoding(nn.Module):
    """
    The mathematical engine for sinusoidal embeddings.
    Computes: [sin(x*w0), cos(x*w0), sin(x*w1), cos(x*w1)...]
    """

    def __init__(self, embedding_dim: int, max_period: float = 10000.0):
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError(f"Embedding dimension {embedding_dim} must be even.")

        self.embedding_dim = embedding_dim
        half_dim = embedding_dim // 2

        # Calculate frequencies (DDPM style / Vaswani style)
        # We want frequencies ranging from 1 to 1/max_period
        # The formula creates a geometric progression of frequencies
        lambda_max = max_period

        # Derived from: exp(-2 * i / d * ln(10000))
        # This matches the JAX 'half_dim - 1' logic for exact boundary alignment
        exponent = -math.log(lambda_max) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32
        )
        exponent = exponent / (half_dim - 1)

        freqs = torch.exp(exponent)

        # Register as fixed buffer (not a learnable parameter)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [Batch, 1] (values can be float or int)
        Returns:
            Tensor of shape [Batch, embedding_dim]
        """
        # x: [Batch, 1], freqs: [Half_Dim]
        # args: [Batch, Half_Dim]
        args = x.float() * self.freqs.unsqueeze(0)

        # Concatenate sin and cos -> [Batch, Dim]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        return embedding


class CountEmbedding(nn.Module):
    """
    Embeds integer counts (e.g., Number of Nodes).
    Input:  Long Tensor [Batch] (e.g., [5, 20, 10])
    Output: Float Tensor [Batch, Dim]
    """

    def __init__(
        self, embedding_dim: int, out_dim: int = None, max_period: float = 100.0
    ):
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim

        self.embedding_dim = embedding_dim
        self.out_dim = out_dim

        self.encoder = SinusoidalEncoding(embedding_dim, max_period)

        # Optional: A small MLP to adapt the fixed features to the task
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, out_dim),
            # nn.LayerNorm(out_dim),
            # nn.GELU(),
        )

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        # Ensure input is [Batch, 1] for the encoder
        if counts.ndim == 1:
            counts = counts.unsqueeze(-1)

        x_enc = self.encoder(counts)
        return self.projection(x_enc)


class ExtrapolatableCountEmbedding(nn.Module):
    """Count embedding designed to extrapolate slightly outside the training range.

    The standard :class:`CountEmbedding` concatenates sinusoidal features whose
    shortest period is ``2π`` (the geometric series of frequencies starts at
    ``freq=1``).  For small integer counts (e.g. QM9 with counts in ``[3, 29]``)
    this produces aliased, non-monotonic features: neighbouring counts map to
    unrelated sin/cos patterns, and counts just outside the training support
    land on patterns the downstream linear projection has never seen — so it
    cannot extrapolate.

    This module fixes both issues:

    * It uses a **low-frequency** Fourier basis whose shortest period is larger
      than the expected training support (``min_period``), so every dimension
      varies smoothly over the training range and its immediate neighbourhood.
    * It concatenates a **raw normalised scalar** ``count / max_count``, giving
      the MLP a strictly linear (monotonic, unbounded) axis to extrapolate
      along — the Fourier basis only contributes local precision within range.

    With defaults tuned for QM9 (``min_period=64``, ``max_period=512``,
    ``max_count=32``), counts in ``[0, 32]`` map to half a period at most on
    any Fourier component, and ``count=30`` — just outside the training
    support — produces an embedding that is a smooth continuation of the
    ``count=29`` embedding rather than a novel aliased fingerprint.

    Input:  Long / Float Tensor ``[Batch]`` or ``[Batch, 1]``.
    Output: Float Tensor ``[Batch, out_dim]``.
    """

    def __init__(
        self,
        embedding_dim: int,
        out_dim: int = None,
        min_period: float = 64.0,
        max_period: float = 512.0,
        max_count: float = 32.0,
    ):
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        if embedding_dim % 2 != 0:
            raise ValueError(
                f"embedding_dim {embedding_dim} must be even (sin/cos pairs)."
            )
        if min_period <= 0 or max_period < min_period:
            raise ValueError(
                f"Expected 0 < min_period <= max_period, got "
                f"min_period={min_period}, max_period={max_period}."
            )
        if max_count <= 0:
            raise ValueError(f"max_count must be > 0, got {max_count}.")

        self.embedding_dim = embedding_dim
        self.out_dim = out_dim
        self.min_period = float(min_period)
        self.max_period = float(max_period)
        self.max_count = float(max_count)

        # Log-spaced periods in [min_period, max_period].  Highest frequency
        # has the *shortest* period (= min_period), ensuring every component
        # stays in a monotonic half-cycle across [0, max_count].
        half_dim = embedding_dim // 2
        if half_dim == 1:
            periods = torch.tensor([min_period], dtype=torch.float32)
        else:
            log_pmin = math.log(min_period)
            log_pmax = math.log(max_period)
            periods = torch.exp(torch.linspace(log_pmin, log_pmax, half_dim))
        self.register_buffer("freqs", 2 * math.pi / periods)

        # MLP takes [fourier_features, raw_scalar] and mixes them.  The raw
        # scalar is the path responsible for linear extrapolation.
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim + 1, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        if counts.ndim == 1:
            counts = counts.unsqueeze(-1)

        x = counts.float()
        args = x * self.freqs.unsqueeze(0)
        fourier = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        scalar = x / self.max_count
        return self.projection(torch.cat([fourier, scalar], dim=-1))


class ExtrapolatableScalarEmbedding(nn.Module):
    """Scalar (continuous, possibly negative) embedding designed to extrapolate
    slightly outside the training range.

    Continuous-valued analogue of :class:`ExtrapolatableCountEmbedding`.  Suited
    for signals like RDKit Crippen logP, molecular weight, or any other
    real-valued conditioning scalar where:

    * Training values can be negative.
    * The desired query range at inference exceeds the training support
      (e.g. QM9 trains at logP ∈ [-3, 4] but you want to query logP=6).

    The naive ``SinusoidalEncoding(..., max_period=20)`` + MLP path has two
    failure modes:

    * Its highest-frequency components have wavelengths comparable to (or
      shorter than) the training range, so they alias inside-distribution and
      produce never-seen sin/cos quadrants for slight OOD queries.
    * Every output dim is bounded in ``[-1, 1]``, so there is no monotonic /
      unbounded direction the downstream MLP can ride to "go further".

    This module fixes both:

    * Uses a low-frequency Fourier basis whose **shortest period
      (``min_period``)** is larger than the expected training-range span
      (``value_max - value_min``), so every Fourier dim varies smoothly across
      the training range and its immediate neighbourhood.
    * Concatenates a **raw centred-and-normalised scalar**
      ``(value - mid) / half_range`` (``mid = (value_min + value_max) / 2``,
      ``half_range = (value_max - value_min) / 2``) so the projection MLP has
      a strictly linear, unbounded axis to extrapolate along — the Fourier
      basis only contributes local precision within range.

    Defaults are tuned for QM9 logP (training span ~``[-3, 4]``) with query
    headroom up to logP=8: ``min_period=16`` (> training-span 7), plus
    ``value_min=-4``, ``value_max=8`` so ``value=8`` maps to scalar=+1 and
    ``value=14`` would map to scalar=+2 (extrapolation direction).

    Args:
        embedding_dim: Number of Fourier features (must be even — sin/cos
            pairs).
        out_dim: Output embedding size.  Defaults to ``embedding_dim``.
        min_period: Shortest Fourier wavelength in input units.  Must
            exceed ``(value_max - value_min)`` so every dim is monotonic
            across the training range.
        max_period: Longest Fourier wavelength.
        value_min: Lower end of the expected (training) value range.  Used
            only to centre/normalise the raw scalar pass-through.
        value_max: Upper end of the expected (training) value range.

    Input:  Float Tensor ``[Batch]`` or ``[Batch, 1]``.
    Output: Float Tensor ``[Batch, out_dim]``.
    """

    def __init__(
        self,
        embedding_dim: int,
        out_dim: int = None,
        min_period: float = 16.0,
        max_period: float = 64.0,
        value_min: float = -4.0,
        value_max: float = 8.0,
    ):
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        if embedding_dim % 2 != 0:
            raise ValueError(
                f"embedding_dim {embedding_dim} must be even (sin/cos pairs)."
            )
        if min_period <= 0 or max_period < min_period:
            raise ValueError(
                f"Expected 0 < min_period <= max_period, got "
                f"min_period={min_period}, max_period={max_period}."
            )
        if value_max <= value_min:
            raise ValueError(
                f"Expected value_max > value_min, got "
                f"value_min={value_min}, value_max={value_max}."
            )

        self.embedding_dim = embedding_dim
        self.out_dim = out_dim
        self.min_period = float(min_period)
        self.max_period = float(max_period)
        self.value_min = float(value_min)
        self.value_max = float(value_max)
        self.value_mid = 0.5 * (self.value_min + self.value_max)
        self.value_half_range = 0.5 * (self.value_max - self.value_min)

        half_dim = embedding_dim // 2
        if half_dim == 1:
            periods = torch.tensor([min_period], dtype=torch.float32)
        else:
            log_pmin = math.log(min_period)
            log_pmax = math.log(max_period)
            periods = torch.exp(torch.linspace(log_pmin, log_pmax, half_dim))
        self.register_buffer("freqs", 2 * math.pi / periods)

        # MLP takes [fourier_features, raw_centred_scalar] and mixes them.
        # The raw scalar is the path responsible for linear extrapolation.
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim + 1, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 1:
            value = value.unsqueeze(-1)

        x = value.float()
        args = x * self.freqs.unsqueeze(0)
        fourier = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        scalar = (x - self.value_mid) / self.value_half_range
        return self.projection(torch.cat([fourier, scalar], dim=-1))


class TimeEmbedding(nn.Module):
    """
    Embeds continuous time/noise levels.
    Input:  Float Tensor [Batch, 1] (e.g., values 0.0 to 1.0)
    Output: Float Tensor [Batch, Dim]
    """

    def __init__(self, embedding_dim: int, out_dim: int = None):
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        # For time in [0,1], max_period=10000 ensures high precision
        # for even very small time steps.
        self.encoder = SinusoidalEncoding(embedding_dim, max_period=5000.0)

        # Standard MLP block for Diffusion/Flow models
        # Projects the fixed sinusoids into the learnable semantic space
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),  # SiLU is standard for time
            nn.Linear(embedding_dim, out_dim),
        )

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        # Ensure input is [Batch, 1]
        if times.ndim == 1:
            times = times.unsqueeze(-1)

        times = times * 1000.0
        t_enc = self.encoder(times)
        return self.mlp(t_enc)


class RBFEncoding(nn.Module):
    """
    Trainable Radial Basis Function (RBF) encoding.
    Both the centers and the widths (sigmas) of the Gaussians are learnable.
    """

    def __init__(
        self, num_rbf: int = 16, rbf_dmax: float = 10.0, trainable: bool = True
    ):
        super().__init__()
        self.num_rbf = num_rbf
        self.rbf_dmax = rbf_dmax

        # 1. Initialize centers evenly spaced (same as before)
        initial_centers = torch.linspace(0, rbf_dmax, num_rbf)

        # 2. Initialize sigmas (widths)
        # The gap between centers is dmax / num_rbf.
        # A good default sigma is often the gap size itself or slightly smaller.
        initial_sigma = (rbf_dmax / num_rbf) * torch.ones(num_rbf)

        if trainable:
            # Wrap in nn.Parameter to enable gradient descent
            self.rbf_centers = nn.Parameter(initial_centers)
            self.rbf_sigma = nn.Parameter(initial_sigma)
        else:
            # Keep them fixed if desired
            self.register_buffer("rbf_centers", initial_centers)
            self.register_buffer("rbf_sigma", initial_sigma)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Returns: [N, num_rbf]"""
        if distances.ndim > 1:
            distances = distances.squeeze(-1)

        # Broadcasting logic:
        # distances:       [N, 1]
        # centers/sigmas:  [num_rbf]

        # We calculate gamma dynamically based on the current learnable sigma
        # Gamma = 1 / sigma^2
        # We use abs() or clamp() on sigma to ensure widths stay positive and non-zero
        output_shape = distances.shape[:-1] if distances.ndim > 1 else distances.shape
        return _rbf_features_fused(
            distances, self.rbf_centers, self.rbf_sigma
        ).reshape(*output_shape, self.num_rbf)


class RBFEmbedding(nn.Module):
    """
    Radial Basis Function (RBF) embedding for distances with projection layer.
    Wraps RBFEncoding with a learnable projection MLP.

    Structure:
    Input Distances -> RBFEncoding -> Linear -> Norm -> Activation -> Dropout -> Output

    Input:  Float Tensor [N] (distances)
    Output: Float Tensor [N, out_dim]
    """

    expects_displacement = False

    def __init__(
        self,
        num_rbf: int = 16,
        rbf_dmax: float = 10.0,
        out_dim: int = None,
        dropout: float = 0.0,
        trainable: bool = True,
    ):
        """
        Args:
            num_rbf: Number of RBF basis functions
            rbf_dmax: Maximum distance for RBF
            out_dim: Output dimension (if None, uses num_rbf)
            dropout: Dropout probability
        """
        super().__init__()

        # If out_dim isn't specified, keep dimensions constant
        if out_dim is None:
            out_dim = num_rbf

        # Store out_dim for easy access
        self.out_dim = out_dim

        # RBF encoding layer
        self.rbf_encoding = RBFEncoding(
            num_rbf=num_rbf, rbf_dmax=rbf_dmax, trainable=trainable
        )

        # Simple projection block (matching Embedding class style)
        self.projection = nn.Sequential(
            nn.Linear(num_rbf, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for projection layers."""
        for module in self.projection.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Compute RBF embeddings for distances.

        Args:
            distances: Tensor of shape [N] or [N, 1] containing distances

        Returns:
            Tensor of shape [N, out_dim] containing RBF embeddings
        """
        # Get RBF encoding
        rbf_enc = self.rbf_encoding(distances)  # [N, num_rbf]

        # Apply projection
        return self.projection(rbf_enc)  # [N, out_dim]


class NarrowRBFEmbedding(nn.Module):
    """Concatenate a broad RBF bank with a higher-resolution short-range bank."""

    expects_displacement = False

    def __init__(
        self,
        num_rbf: int = 64,
        narrow_num_rbf: int = 64,
        rbf_dmax: float = 3.5,
        narrow_dmax: float = 1.0,
        out_dim: int = 64,
        dropout: float = 0.0,
        trainable: bool = False,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.broad = RBFEncoding(num_rbf, rbf_dmax, trainable=trainable)
        self.narrow = RBFEncoding(
            narrow_num_rbf, narrow_dmax, trainable=trainable
        )
        self.projection = nn.Sequential(
            nn.Linear(num_rbf + narrow_num_rbf, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            [self.broad(distances), self.narrow(distances)], dim=-1
        )
        return self.projection(features)


class MultiScaleGaussianRBFEmbedding(nn.Module):
    """Broad RBFs plus fixed-width Gaussians centered at zero distance."""

    expects_displacement = False

    def __init__(
        self,
        num_rbf: int = 64,
        rbf_dmax: float = 3.5,
        out_dim: int = 64,
        dropout: float = 0.0,
        trainable: bool = False,
        widths: tuple[float, ...] = (0.03, 0.06, 0.12, 0.24, 0.48),
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.broad = RBFEncoding(num_rbf, rbf_dmax, trainable=trainable)
        width_tensor = torch.as_tensor(widths, dtype=torch.float32)
        if width_tensor.ndim != 1 or width_tensor.numel() == 0:
            raise ValueError("widths must be a non-empty one-dimensional sequence")
        if torch.any(width_tensor <= 0):
            raise ValueError("all Gaussian widths must be positive")
        self.register_buffer("widths", width_tensor)
        self.projection = nn.Sequential(
            nn.Linear(num_rbf + width_tensor.numel(), out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        d = distances.reshape(-1, 1)
        centered = torch.exp(-d.square() / self.widths.to(d).square())
        features = torch.cat([self.broad(distances).reshape(d.shape[0], -1), centered], dim=-1)
        return self.projection(features).reshape(*distances.shape, self.out_dim)


class LogSpacedRBFEmbedding(RBFEmbedding):
    """RBF embedding with logarithmically spaced centers and widths."""

    def __init__(
        self,
        num_rbf: int = 128,
        rbf_dmax: float = 3.5,
        rbf_min: float = 0.03,
        out_dim: int = 64,
        dropout: float = 0.0,
        trainable: bool = False,
    ):
        super().__init__(
            num_rbf=num_rbf,
            rbf_dmax=rbf_dmax,
            out_dim=out_dim,
            dropout=dropout,
            trainable=trainable,
        )
        centers = torch.cat(
            [
                torch.zeros(1),
                torch.exp(
                    torch.linspace(
                        math.log(rbf_min), math.log(rbf_dmax), num_rbf - 1
                    )
                ),
            ]
        )
        widths = torch.empty_like(centers)
        widths[0] = rbf_min
        widths[1:] = centers[1:] * (
            math.exp(
                math.log(rbf_dmax / rbf_min) / max(num_rbf - 2, 1)
            )
            - 1.0
        )
        if trainable:
            self.rbf_encoding.rbf_centers = nn.Parameter(centers)
            self.rbf_encoding.rbf_sigma = nn.Parameter(widths)
        else:
            self.rbf_encoding.rbf_centers = centers
            self.rbf_encoding.rbf_sigma = widths


class ExplicitDistanceEmbedding(nn.Module):
    """Smooth explicit short-range distance features followed by an MLP."""

    expects_displacement = False

    def __init__(
        self,
        out_dim: int = 64,
        distance_floor: float = 0.05,
        dropout: float = 0.0,
        num_rbf: int | None = None,
        rbf_dmax: float | None = None,
        trainable: bool | None = None,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.distance_floor = float(distance_floor)
        self.projection = nn.Sequential(
            nn.Linear(5, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        d = distances.reshape(-1, 1)
        safe = d.clamp_min(self.distance_floor)
        features = torch.cat(
            [d, d.square(), safe.reciprocal(), safe.log(), torch.exp(-d)],
            dim=-1,
        )
        return self.projection(features).reshape(*distances.shape, self.out_dim)


class LearnedShortRangeRBFEmbedding(LogSpacedRBFEmbedding):
    """Log-spaced RBFs whose centers and widths adapt during training."""

    def __init__(
        self,
        num_rbf: int = 128,
        rbf_dmax: float = 1.25,
        rbf_min: float = 0.03,
        out_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__(
            num_rbf=num_rbf,
            rbf_dmax=rbf_dmax,
            rbf_min=rbf_min,
            out_dim=out_dim,
            dropout=dropout,
            trainable=True,
        )


def _mic_max_distance(box_size: float) -> float:
    return math.sqrt(3.0) / 2.0 * float(box_size)


class MICDisplacementFourierEmbedding(nn.Module):
    """Integer Fourier features of minimum-image displacements on a torus.

    For each Cartesian component and frequency ``k = 1..max_freq`` emits
    ``sin(2π k Δx / L)`` and ``cos(2π k Δx / L)``, then projects to ``out_dim``.
    Expects MIC displacement vectors of shape ``[..., 3]``.
    """

    expects_displacement = True

    def __init__(
        self,
        box_size: float | list[float],
        max_freq: int = 4,
        out_dim: int = 64,
        dropout: float = 0.0,
        include_distance: bool = False,
    ):
        super().__init__()
        box = torch.as_tensor(box_size, dtype=torch.float32)
        if box.ndim == 0:
            box = box.repeat(3)
        if box.shape != (3,) or torch.any(box <= 0.0):
            raise ValueError("box_size must be a positive scalar or length-3 vector")
        if max_freq < 1:
            raise ValueError("max_freq must be at least 1")
        self.register_buffer("box_size", box, persistent=False)
        self.max_freq = int(max_freq)
        self.include_distance = bool(include_distance)
        self.out_dim = int(out_dim)
        freqs = torch.arange(1, self.max_freq + 1, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = 6 * self.max_freq + (1 if self.include_distance else 0)
        self.projection = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, displacements: torch.Tensor) -> torch.Tensor:
        if displacements.shape[-1] != 3:
            raise ValueError(
                f"Expected displacements [..., 3], got {tuple(displacements.shape)}"
            )
        flat = displacements.reshape(-1, 3)
        # (N, 3, K)
        # ``flatten`` retains the known feature width for an empty edge set;
        # reshape(0, -1) is ambiguous and used to break empty generated graphs.
        feats = _fourier_features_fused(
            flat, self.freqs.to(flat.dtype), self.box_size
        )
        if self.include_distance:
            dist = flat.norm(dim=-1, keepdim=True)
            feats = torch.cat([feats, dist], dim=-1)
        out = self.projection(feats)
        return out.reshape(*displacements.shape[:-1], self.out_dim)


class MICDisplacementMLPEmbedding(nn.Module):
    """Project raw MIC displacements (optional distance) with a small MLP."""

    expects_displacement = True

    def __init__(
        self,
        out_dim: int = 64,
        include_distance: bool = True,
        dropout: float = 0.0,
        distance_floor: float = 1e-3,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.include_distance = bool(include_distance)
        self.distance_floor = float(distance_floor)
        in_dim = 3 + (1 if self.include_distance else 0)
        self.projection = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, displacements: torch.Tensor) -> torch.Tensor:
        if displacements.shape[-1] != 3:
            raise ValueError(
                f"Expected displacements [..., 3], got {tuple(displacements.shape)}"
            )
        flat = displacements.reshape(-1, 3)
        if self.include_distance:
            dist = flat.norm(dim=-1, keepdim=True).clamp_min(self.distance_floor)
            feats = torch.cat([flat, dist], dim=-1)
        else:
            feats = flat
        out = self.projection(feats)
        return out.reshape(*displacements.shape[:-1], self.out_dim)


class RandomFourierDistanceEmbedding(nn.Module):
    """Random Fourier features of scalar pairwise distances."""

    expects_displacement = False

    def __init__(
        self,
        num_features: int = 64,
        lengthscale: float = 1.0,
        out_dim: int = 64,
        dropout: float = 0.0,
        trainable_scale: bool = False,
        seed: int = 0,
        num_rbf: int | None = None,
        rbf_dmax: float | None = None,
        trainable: bool | None = None,
    ):
        super().__init__()
        if num_features < 1:
            raise ValueError("num_features must be positive")
        if lengthscale <= 0.0:
            raise ValueError("lengthscale must be positive")
        self.out_dim = int(out_dim)
        generator = torch.Generator().manual_seed(int(seed))
        omega = torch.randn(num_features, generator=generator) / float(lengthscale)
        phase = (
            2.0
            * math.pi
            * torch.rand(num_features, generator=generator)
        )
        self.register_buffer("omega", omega, persistent=False)
        self.register_buffer("phase", phase, persistent=False)
        scale = torch.tensor(math.sqrt(2.0 / num_features))
        if trainable_scale:
            self.scale = nn.Parameter(scale)
        else:
            self.register_buffer("scale", scale, persistent=False)
        self.projection = nn.Sequential(
            nn.Linear(num_features, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        flat = distances.reshape(-1)
        feats = _random_fourier_features_fused(
            flat,
            self.omega.to(flat.dtype),
            self.phase.to(flat.dtype),
            self.scale.to(flat.dtype),
        )
        out = self.projection(feats)
        return out.reshape(*distances.shape, self.out_dim)


class TorusFourierPositionEmbedding(nn.Module):
    """Absolute torus Fourier features of coordinates, projected to ``out_dim``."""

    def __init__(
        self,
        box_size: float | list[float],
        max_freq: int = 4,
        out_dim: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        box = torch.as_tensor(box_size, dtype=torch.float32)
        if box.ndim == 0:
            box = box.repeat(3)
        if box.shape != (3,) or torch.any(box <= 0.0):
            raise ValueError("box_size must be a positive scalar or length-3 vector")
        if max_freq < 1:
            raise ValueError("max_freq must be at least 1")
        self.register_buffer("box_size", box, persistent=False)
        self.max_freq = int(max_freq)
        self.out_dim = int(out_dim)
        freqs = torch.arange(1, self.max_freq + 1, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = 6 * self.max_freq
        self.projection = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        if positions.shape[-1] != 3:
            raise ValueError(
                f"Expected positions [..., 3], got {tuple(positions.shape)}"
            )
        flat = positions.reshape(-1, 3)
        phase = (
            2.0
            * math.pi
            * flat.unsqueeze(-1)
            * self.freqs.to(flat.dtype).view(1, 1, -1)
            / self.box_size.view(1, -1, 1)
        )
        feats = torch.cat([phase.sin(), phase.cos()], dim=-1).reshape(
            flat.shape[0], 6 * self.max_freq
        )
        out = self.projection(feats)
        return out.reshape(*positions.shape[:-1], self.out_dim)
