"""Compare the sampled heuristic with all generators on two exact root sets."""

import json
from collections import Counter

import numpy as np

from e8_transform import E8Structure, E8Transform, SymmetryAnalyzer


def check_generators(points, e8):
    """Check each norm-squared-two simple reflection on distinct catalogue rows."""
    report = SymmetryAnalyzer(e8).analyze(points)
    rows = set(map(tuple, points))
    retained = []
    witness = None
    for number, a in enumerate(e8.simple_roots, start=1):
        # Integer and half-integer coordinates are exact in binary.
        images = points - np.outer(points @ a, a)
        outside = [i for i, image in enumerate(images) if tuple(image) not in rows]
        retained.append(len(points) - len(outside))
        if outside and witness is None:
            i = outside[0]
            witness = {"generator": number, "input": points[i].tolist(),
                       "image": images[i].tolist()}
    return {
        "roots": len(points),
        "sampled_label": report.dominant_symmetry,
        "sampled_invariance": report.weyl_invariance,
        "retained_per_generator": retained,
        "closed": witness is None,
        "first_failure": witness,
    }


def compare_projections(e8):
    roots = e8.root_lattice
    flat = Counter(map(E8Transform(e8).e8_to_complex, roots))
    rotation = np.eye(8)
    for a in e8.simple_roots:
        rotation = rotation @ (np.eye(8) - np.outer(a, a))

    # Trace actual root permutations independently of the projected radii.
    ids = {tuple(x): i for i, x in enumerate(roots)}
    successor = [ids[tuple(x)] for x in roots @ rotation]
    remaining = set(range(len(roots)))
    cycles = []
    while remaining:
        start = i = min(remaining)
        length = 0
        while i in remaining:
            remaining.remove(i)
            length += 1
            i = successor[i]
        if i != start:
            raise ValueError("Coxeter element did not permute the roots")
        cycles.append(length)

    turn = np.exp(2j * np.pi / e8.COXETER_NUMBER)
    eigenvalues, eigenvectors = np.linalg.eig(rotation)
    axis = np.sqrt(2) * eigenvectors[:, np.argmin(abs(eigenvalues - turn))]
    z = roots @ axis
    i, j = np.triu_indices(len(roots), k=1)
    return {
        "complex_positions": len(flat),
        "complex_origin_count": flat[0j],
        "coxeter_positions": len(set(z.round(9))),
        "ring_populations": sorted(Counter(abs(z).round(9)).values()),
        "cycle_lengths": sorted(cycles),
        "minimum_distance": float(np.min(abs(z[i] - z[j]))),
        "max_rotation_error": float(np.max(abs(z[successor] - turn * z))),
    }


def audit():
    e8 = E8Structure()
    roots = e8.root_lattice
    integers = roots[np.all(roots == np.floor(roots), axis=1)]
    return {
        "integer_subset": check_generators(integers, e8),
        "catalogue": check_generators(roots, e8),
        "projections": compare_projections(e8),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
