# Working on the geometry experiments

Start at [README.md](README.md). [core.py](e8_transform/core.py) owns the root set and coordinate transforms. [analyzer.py](e8_transform/analyzer.py) computes the summaries. Use [test_core.py](tests/test_core.py) for representation changes and [test_analyzer.py](tests/test_analyzer.py) for changes to reported scores. Keep the public imports in [__init__.py](e8_transform/__init__.py) usable by the README example.

## Make an experiment repeatable

State the question and the exact input domain, order, coordinate convention and numerical tolerance. For random inputs record the generator and seed. When comparing a transform, run the same inputs, precision and budget through a simple baseline, record both outputs, and retain cases where the expected effect disappears. Separate exact mathematical statements, finite numerical observations and conjectures in exported summaries. A label assigned by the analyzer is an output of the implementation and needs an independent check before being described as a mathematical symmetry.

## Check a change

Use an isolated Python environment with NumPy from [requirements.txt](requirements.txt) and pytest for the tests. Run the suite from the checkout root.

```sh
python -m pytest -q tests/test_core.py tests/test_analyzer.py
```

For a quick check of the root representation after a checkout or installation, run this in Python.

```python
import numpy as np
from e8_transform import E8Structure

roots = np.asarray(E8Structure().root_lattice)
assert roots.shape == (240, 8)
assert len(np.unique(roots, axis=0)) == 240
assert np.allclose((roots * roots).sum(axis=1), 2, rtol=0, atol=1e-10)
```

A plot or HIVE study that consumes a result should cite this repository's revision, entry point, inputs, baseline and units. Keep visual layout choices separate from calculated distances. In the handoff, provide the command another agent can repeat, what changed against the baseline, and any check that failed or still needs to run.

## ESCAPE handoff

Apply ESCAPE Genesis Gateway V11.1 and ESCAPE Genesis Harmonic Engine to the checks below. For a geometric measurement, pin the root ordering, input, units and numerical tolerance. Run the same summary on a stated control. Preserve both results, including a null result, so the next worker can distinguish a plotting change from a change in the calculation.
