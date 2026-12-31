"""Four signed harmonic pairs sampled over one cycle."""

from typing import Optional, Tuple

import numpy as np

from .core import E8Structure


def _reflection(v):
    return np.eye(8) - 2 * np.outer(v, v) / np.dot(v, v)


_PREMIX = (_reflection([2, -3, -1, -2, -5, 1, 2, 4])
           @ _reflection([-2, -6, -3, 5, 3, -4, 2, -5]))


def _signatures(coefficients):
    z = coefficients[..., ::2] + 1j * coefficients[..., 1::2]
    return z, np.abs(z) ** 2, z[..., 0] ** 2 * z[..., 1].conj()


def _real_array(values, width: int) -> np.ndarray:
    array = np.asarray(values)
    if array.shape[-1:] != (width,) or array.dtype.kind not in "iuf":
        raise ValueError(f"Expected real data with final dimension {width}")
    array = array.astype(float, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Expected finite data")
    return array


class HarmonicTransform:
    """Map 8D vectors to real samples using cosine then sine for k=1..4.

    A complete cycle with N > 8 samples preserves inner products up to a
    factor N. Smaller grids are available for studying sampling collisions.
    Opt into premixing at both ends for unknown-start root matching.
    """

    def __init__(self, samples_per_cycle: int = 16, e8: Optional[E8Structure] = None,
                 *, premix: bool = False):
        if (not isinstance(samples_per_cycle, (int, np.integer))
                or isinstance(samples_per_cycle, bool) or samples_per_cycle < 1):
            raise ValueError("samples_per_cycle must be a positive integer")
        self.e8 = e8 if e8 is not None else E8Structure()
        n = int(samples_per_cycle)
        phase = (2 * np.pi / n) * np.outer(np.arange(n), np.arange(1, 5))
        pairs = np.stack([np.cos(phase), np.sin(phase)], axis=-1)
        if not isinstance(premix, bool):
            raise ValueError("premix must be a bool")
        self._harmonics = np.sqrt(2) * pairs.reshape(n, 8)
        self._premix = premix
        self.basis = self._harmonics @ _PREMIX.T if premix else self._harmonics
        self.basis.setflags(write=False)

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Synthesize one cycle per vector along the last axis."""
        return _real_array(vectors, 8) @ self.basis.T

    def decode(self, packets: np.ndarray) -> np.ndarray:
        """Project complete, aligned cycles onto the eight signed coefficients."""
        n = len(self.basis)
        if n < 9:
            raise ValueError("The four harmonic pairs need at least 9 samples per cycle")
        return _real_array(packets, n) @ self.basis / n

    def match_shifted_root(self, packet: np.ndarray) -> Tuple[np.ndarray, float]:
        """Recover one premixed root and its rightward cyclic delay in samples.

        Requires a complete, noiseless cycle with known gain and sample rate.
        Reject ambiguous signatures and sample errors above 1e-9.
        """
        n = len(self.basis)
        if not self._premix or n < 9:
            raise ValueError("Use premix=True and at least 9 samples per cycle")
        values = _real_array(packet, n)
        if values.ndim != 1 or np.max(np.abs(values)) > 4 + 1e-9:
            # Every row of the basis has norm sqrt(8), every root norm sqrt(2).
            raise ValueError("Expected one unit-gain root packet")
        z, power, invariant = _signatures(values @ self._harmonics / n)
        roots = self.e8.root_lattice
        catalog, powers, invariants = _signatures(roots @ _PREMIX)
        # Powers identify the antipodal pair. The cubic term changes sign.
        matches = np.flatnonzero((np.max(abs(powers - power), axis=1) <= 1e-9)
                                 & (abs(invariants - invariant) <= 1e-9))
        if matches.size != 1:
            raise ValueError("Expected one matching root signature")
        i = matches[0]
        reference = catalog[i]
        angle = np.angle(z[0] * reference[0].conj())
        shifted = reference * np.exp(1j * angle * np.arange(1, 5))
        predicted = self._harmonics @ np.column_stack([shifted.real, shifted.imag]).ravel()
        if np.max(abs(values - predicted)) > 1e-9:
            raise ValueError("Full cycle does not match a shifted root")
        delay = float(angle * n / (2 * np.pi)) % n
        return roots[i].copy(), 0.0 if min(delay, n - delay) < 1e-10 else delay

    def nearest_roots(self, readings, indices) -> Tuple[np.ndarray, float]:
        """Return all nearest root vectors and their minimum sample distance.

        Supply one packet's readings and their zero-based positions. Distances
        within 1e-9 of the minimum count as ties. A nearest match alone cannot
        establish that the input came from the root catalog.
        """
        positions = np.asarray(indices)
        if (positions.ndim != 1 or not positions.size or positions.dtype.kind not in "iu"
                or positions.min() < 0 or positions.max() >= len(self.basis)
                or np.unique(positions).size != positions.size):
            raise ValueError("Expected distinct integer positions within one cycle")
        values = _real_array(readings, len(positions))
        if values.ndim != 1:
            raise ValueError("Supply readings from a single packet")
        roots = self.e8.root_lattice
        predictions = roots @ self.basis[positions].T
        distances = np.linalg.norm(predictions - values, axis=1)
        minimum = float(distances.min())
        return roots[distances <= minimum + 1e-9], minimum
