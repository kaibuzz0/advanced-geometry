# Research index for E8 geometry

**The choice of projection matters.** The package’s default complex view sends 240 roots to 13 points. A second plane constructed from the simple reflections separates all 240 into eight rings of 30. The distinction matters whenever a plot is used to argue that roots coincide.

## What is implemented

The [a23ae0c baseline](https://github.com/kaibuzz0/advanced-geometry/tree/a23ae0c4fdd0dd6d2b9c169c761894627f2bfbd9) passed 31 tests. The [symmetry checks](tests/test_symmetry_audit.py) and [graph checks](tests/test_graph_audit.py) bring the suite to 37 tests. Run `python3 -m pytest -q` with NumPy and pytest installed.

Run `python3 -B audit_symmetry.py` from the repository root to repeat both comparisons. The [read-only audit](audit_symmetry.py) prints JSON with the first failed reflection, counts for every generator and distances in the Coxeter plane. It traces cycles by exact coordinate lookup before counting projected positions and radii rounded to nine decimals.

| Entry point | Evidence and limitations |
|---|---|
| [E8Structure](e8_transform/core.py) | The 240 rows are the norm-squared-two roots of the infinite lattice. The revised simple reflections generate the whole set. The [older basis](https://github.com/kaibuzz0/advanced-geometry/blob/cc547ab775b5061d4603c6a493a3803f4a9be9a6/e8_transform/core.py) generated only 112 roots, split evenly between integer and half-integer coordinates. The separately enumerated 240 rows stayed intact. |
| [E8Transform](e8_transform/core.py) | The complex mapping uses the first two coordinates. On the README’s 121-point square grid for `z²`, the aligned array has rank 2 and six zero columns. The eight-dimensional covariance score is zero even though the two-coordinate round trip is accurate. |
| [SymmetryAnalyzer](e8_transform/analyzer.py) | Uses a distance threshold and samples up to 100 points under the first four simple reflections. Its group labels are hypotheses. A counterexample appears below. |
| [HarmonicTransform](e8_transform/harmonics.py) | Signed coefficients recover coordinates over a full aligned cycle with at least nine samples. The optional premix handles unknown ideal circular delays. [Tests](tests/test_harmonics.py) and the [independent integer check](https://github.com/kaibuzz0/e8-mathematical-engine/blob/a785980757d9b3b2434ed2491ef424300d89c9ba/e8_timing.py) cover the finite catalog. The [historical experiment](https://github.com/kaibuzz0/the-sound-of-creation/blob/854f928fbebbf41911f12e5c5340209b769c5da9/sounds-to-matter.json) used the unmixed basis. |

## Check the root graph against Sounds to Matter

Run `python3 -B audit_graph.py` for a local JSON report. The [graph audit](audit_graph.py) doubles the package coordinates, joins vertices at squared distance eight on that scale and counts walks using integer matrix powers. Only opposite roots require three steps. Each of the 240 starting roots has **56 shortest routes** to its opposite. An independent breadth-first traversal checks every start.

With a local copy of [revision 83](https://github.com/kaibuzz0/the-sound-of-creation/blob/8eabb832f6f5f948815076de1483749d755bd43e/sounds-to-matter.json), run `python3 -B audit_graph.py --archive /path/to/sounds-to-matter.json`. All ten result dictionaries from [NBR-01 through NBR-10](https://github.com/kaibuzz0/the-sound-of-creation/blob/8eabb832f6f5f948815076de1483749d755bd43e/studies/geometry.py) matched. The comparison uses coordinate sets and record IDs because the two catalogues order their roots differently. The counts describe the complete unweighted graph.

## Reproduce the projection comparison

[Richter’s paper on E8 coordinates](https://arxiv.org/abs/0704.3091) describes the 30-fold symmetry. Here the product of eight reflections gives a Coxeter element. Its eigenvector for one thirtieth of a turn supplies two real projection axes. Scaling by √2 normalizes them. This is an experimental view built from the existing API.

```python
from collections import Counter
import numpy as np
from e8_transform import E8Structure, E8Transform, SymmetryAnalyzer

e = E8Structure()
X = e.root_lattice
view = E8Transform(e)
flat = Counter(map(view.e8_to_complex, X))
assert len(flat) == 13 and flat[0j] == 60

C = np.eye(8)
for a in e.simple_roots:
    C = C @ (np.eye(8) - np.outer(a, a))
assert next(n for n in range(1, 31)
            if np.array_equal(np.linalg.matrix_power(C, n), np.eye(8))) == 30
w, V = np.linalg.eig(C)
turn = np.exp(2j * np.pi / 30)
axis = np.sqrt(2) * V[:, np.argmin(abs(w - turn))]
z = X @ axis
assert np.max(abs((X @ C) @ axis - turn * z)) < 1e-12
assert len(set(z.round(9))) == 240
assert sorted(Counter(abs(z).round(9)).values()) == [30] * 8
```

The smallest projected distance was approximately **0.049805** for roots of length √2. An eigenvector’s phase can rotate the picture without changing its distances. Distinct points here establish separation only for this finite set. Projection from eight real dimensions onto two still discards six dimensions.

## Reproduce a false positive

Continue in the same session. The 112 integer roots alone score 1.0 for sampled Weyl invariance and receive the E8 label. The eighth simple reflection sends 56 of them outside this subset. The full catalog stays closed under all eight reflections.

```python
def retained(points):
    rows = set(map(tuple, points))
    return [len(rows.intersection(map(tuple, points - np.outer(points @ a, a))))
            for a in e.simple_roots]

integers = X[np.all(X == np.floor(X), axis=1)]
report = SymmetryAnalyzer(e).analyze(integers)
print(report.dominant_symmetry, report.weyl_invariance)
assert retained(integers) == [112] * 7 + [56]
assert retained(X) == [240] * 8
```

For a finite, exact coordinate set, test every generator before accepting a symmetry claim. The [type E reference](https://doc.sagemath.org/html/en/reference/combinat/sage/combinat/root_system/type_E.html) provides an independent convention for simple roots. Compare generated coordinate sets or orbit sizes when generator order differs.
