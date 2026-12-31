"""Independent matrix checks for Sounds to Matter NBR-01 through NBR-10."""

import argparse
import json
from pathlib import Path

import numpy as np

from e8_transform import E8Structure


def _uniform(values):
    """Require the same exact count for every selected vertex or pair."""
    counts = np.unique(values)
    if len(counts) != 1:
        raise ValueError("Expected a uniform count")
    return int(counts[0])


def _triangles(matrix):
    # Each triangle has three starting positions and two orientations.
    return int(((matrix @ matrix) * matrix).sum()) // 6


def _pairs(n):
    return int((n * (n - 1) // 2).sum())


def _rounded(x):
    return float(f"{x:.8g}")


def audit(roots):
    """Compute the ten result dictionaries without reading the archive."""
    # Double the coordinates to make all counting independent of roundoff.
    v = (2 * roots).astype(np.int64)
    if (v.shape != (240, 8) or not np.array_equal(v, 2 * roots)
            or len(np.unique(v, axis=0)) != 240 or not np.all((v*v).sum(axis=1) == 8)):
        raise ValueError("Expected 240 distinct roots with squared length two")
    n = len(v)
    diff = v[:, None, :] - v[None, :, :]
    adj = ((diff * diff).sum(axis=2) == 8).astype(np.int64)
    degree = _uniform(adj.sum(axis=1))
    gram = v @ v.T

    # The first positive walk count gives distance and shortest-path count.
    two = adj @ adj
    three = two @ adj
    distance = np.select([np.eye(n, dtype=bool), adj > 0, two > 0, three > 0],
                         [0, 1, 2, 3], default=-1)
    if not np.array_equal(distance == 3, gram == -8) or np.any(distance < 0):
        raise ValueError("Expected exactly the antipodes at distance three")
    routes = _uniform(three[distance == 3])
    overlaps = [_uniform(two[gram == 4*d]) for d in (1, 0, -1)]

    # Split triangular walks into two homogeneous and two mixed families.
    whole = np.all(v % 2 == 0, axis=1)
    ii, hh, ih = adj[whole][:, whole], adj[~whole][:, ~whole], adj[whole][:, ~whole]
    triangles = [_triangles(hh), int(((ih.T @ ih) * hh).sum()) // 2,
                 int(((ih @ ih.T) * ii).sum()) // 2, _triangles(ii)]

    # In a vertex's local graph, each edge defines a triangle with that vertex.
    # Its common neighbors are precisely the fourth vertices extending it.
    extensions = []
    for neighbors in adj.astype(bool):
        local = adj[neighbors][:, neighbors]
        extensions.append(_uniform((local @ local)[local == 1]))
    fourth = _uniform(extensions)
    tetra = sum(triangles) * fourth // 4

    # Choose two common neighbors of a nonedge. Remove choices joined by
    # a chord, counted via edges after subtracting six per complete K4.
    diagonals = two[np.triu((adj == 0) & (two >= 2), 1)]
    chords = _pairs(two[np.triu(adj == 1, 1)]) - 6 * tetra
    squares = (_pairs(diagonals) - chords) // 2

    a, b = _uniform(ii.sum(axis=1)), _uniform(ih.sum(axis=0))
    factors = []
    for field in (v, v*v - 1):
        smoothed = adj @ field
        gain = _uniform(smoothed[field != 0] // field[field != 0])
        if not np.array_equal(smoothed, gain * field):
            raise ValueError("Neighbor sums failed the eigenvector check")
        factors.append(gain)

    # One representative per line. The signed triangle sum is positive
    # count minus negative count, while absolute edges give their sum.
    lines = v[v[np.arange(n), np.argmax(v != 0, axis=1)] > 0]
    signed = (lines @ lines.T) // 4
    np.fill_diagonal(signed, 0)
    total, balance = _triangles(abs(signed)), _triangles(signed)

    # Pair neighbor y of x with x-y by exact coordinate lookup.
    lookup = {tuple(x): i for i, x in enumerate(v)}
    center, neighbor = np.nonzero(adj)
    partner = np.array([lookup[tuple(x)] for x in diff[center, neighbor]])
    if np.any(partner == neighbor) or not np.all(adj[center, partner]):
        raise ValueError("Invalid midpoint pairing")

    return {
        "NBR-01": {"ordered_pairs_by_distance": np.bincount(distance.ravel()).tolist()},
        "NBR-02": {"dot": [1, 0, -1], "common": overlaps},
        "NBR-03": {"routes": routes, "probability": _rounded(routes / degree**3)},
        "NBR-04": {"triangles_by_integer_count": triangles},
        "NBR-05": {"extensions_per_triangle": fourth, "tetrahedra": tetra},
        "NBR-06": {"squares": squares, "diagonal_pairs": len(diagonals)},
        "NBR-07": {"integer_neighbors": [a, b], "transition_contrast": _rounded((a-b)/degree)},
        "NBR-08": {"neighbor_sum_factors": factors, "degree": degree},
        "NBR-09": {"positive": (total + balance)//2, "negative": (total - balance)//2},
        "NBR-10": {"pairs_per_center": degree//2, "pairings": len(partner)//2},
    }


def verify(archive, roots, results):
    """Match coordinate sets and record IDs regardless of their storage order."""
    source = archive["e8_reproduction"]["roots"]
    if len(source) != len(roots) or set(map(tuple, source)) != set(map(tuple, roots)):
        raise ValueError("Catalogue coordinates differ")
    rows = archive["e8_graph_geometry"]
    by_id = {r["id"]: r["results"] for r in rows}
    if len(rows) != len(results) or by_id.keys() != results.keys():
        raise ValueError("Expected exactly NBR-01 through NBR-10")
    for key in results:
        if results[key] != by_id[key]:
            raise ValueError(f"Result mismatch in {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Compare a local sounds-to-matter.json")
    args = parser.parse_args()
    roots = E8Structure().root_lattice
    results = audit(roots)
    report = {"roots": len(roots), "results": results}
    if args.archive:
        try:
            data = json.loads(args.archive.read_text(encoding="utf-8"))
            verify(data, roots, results)
            report.update(revision=data["revision"], matched=len(results))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
