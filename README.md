# E8-Aligned Modular Transform

A mathematical innovation framework that maps complex functions onto the E8 root lattice to reveal hidden symmetries.

[Research index and symmetry checks](RESEARCH-INDEX.md) · Compare all eight reflections and two ways to project the same 240 roots.

## The Innovation

**Core Insight:** Functions that appear chaotic in standard complex coordinates reveal latent geometric structure when mapped onto the exceptional Lie group E8.

## Installation

```bash
cd /root/advanced-geometry
python3 -m pip install numpy
python3 demo.py
```

## Quick Start

```python
from e8_transform import E8Transform, SymmetryAnalyzer
import numpy as np

transform = E8Transform()
analyzer = SymmetryAnalyzer()

domain = [complex(x, y) for x in range(-5, 6) for y in range(-5, 6)]
e8_points = transform.align_function(lambda z: z**2, domain)

report = analyzer.analyze(e8_points)
print(f"Dominant symmetry: {report.dominant_symmetry}")
```

## Recovering all eight coordinates from a sampled cycle

The [Sounds to Matter experiment, revision 82](https://github.com/kaibuzz0/the-sound-of-creation/blob/854f928fbebbf41911f12e5c5340209b769c5da9/sounds-to-matter.json)
uses four cosine/sine pairs to represent a vector. Each pair holds two
signed coordinates. With 16 samples per cycle and a 108 Hz fundamental,
the frequencies are 108, 216, 324 and 432 Hz at 1,728 samples per second.
Rescaling both rates together gives the same samples.

```python
import numpy as np
from e8_transform import HarmonicTransform

transform = HarmonicTransform()
roots = transform.e8.root_lattice
packets = transform.encode(roots)  # (240, 16)
np.testing.assert_allclose(transform.decode(packets), roots, rtol=0, atol=1e-14)

positions = [1, 2, 7]  # zero-based, measured from the known start
matches, distance = transform.nearest_roots(packets[0, positions], positions)
np.testing.assert_array_equal(matches, roots[:1])
```

For a complete cycle of N ≥ 9 samples the basis V satisfies VᵀV = N I.
At N = 8 the fourth sine vanishes at every sample, leaving 14 pairs of
roots indistinguishable. Decoding requires the original time origin.
A shifted packet can fit a different root exactly.

For the 16-sample grid, 288 of 560 three-position choices separate all
240 roots in noiseless data. Positions 1, 2 and 7 give a minimum separation
of 0.248679, compared with 0.068722 for positions 0, 1 and 2. Three readings
still leave five unconstrained dimensions for an arbitrary vector.
`nearest_roots` returns all tied vectors and the smallest Euclidean distance
in sample space. The package and archive enumerate the roots in different
orders, so compare coordinates across projects.

The last two simple roots have changed. Reflecting in the previous
eight vectors generated only 112 roots. The revised basis generates
the full 240-row catalog, whose coordinates and order stay unchanged.

Run `python -m pytest -q` with NumPy and pytest installed to reproduce the
geometry checks for PKT-01 and PKT-03 through PKT-05.

### Follow-up experiment with an unknown cyclic start

With `premix=True` at both ends, the same four harmonics can identify
a root and a fractional delay without a fifth timing tone. This extension
uses a different encoding from revision 82. It requires a complete
noiseless cycle, N ≥ 9, known gain and matched sampling rates.

```python
import numpy as np
from e8_transform import HarmonicTransform

mixed = HarmonicTransform(premix=True)
root = mixed.e8.root_lattice[0]
packet = mixed.encode(root)
found, delay = mixed.match_shifted_root(np.roll(packet, 3))
np.testing.assert_array_equal(found, root)
assert abs(delay - 3) < 1e-10  # rightward delay in samples, modulo N
```

Each row x becomes x H(u) H(w), where H(v) = I − 2vvᵀ/(vᵀv),
u = (2, −3, −1, −2, −5, 1, 2, 4) and w = (−2, −6, −3, 5, 3, −4, 2, −5).
These reflections preserve inner products. Pair the resulting coefficients
as zₖ = cosine + i sine. A delay rotates zₖ by k times the fundamental
phase. The four powers |zₖ|² give 120 distinct signatures, one per
antipodal pair. The product z₁² conjugate(z₂) cancels the delay, changes
sign between antipodes and never vanishes for this catalog. The first
harmonic then gives the delay. The matcher checks every reconstructed
sample and raises `ValueError` for a nonunique signature or a maximum
sample error above 10⁻⁹. This test covers synthetic cycles only.

## Project Structure

```
e8_transform/
├── __init__.py
├── core.py          # E8Structure, E8Transform
├── harmonics.py     # HarmonicTransform
└── analyzer.py      # SymmetryAnalyzer

demo.py              # Working demonstration
README.md            # Documentation
```

## Mathematical Background

E8 exceptional Lie group:
- **Rank**: 8
- **Dimension**: 248
- **Weyl Group**: 696,729,600 symmetries
- **Roots**: 240 vectors

## License

MIT
