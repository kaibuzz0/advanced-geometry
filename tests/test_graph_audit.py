"""Independent traversal and regression checks for the graph audit."""

import json
import subprocess
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pytest

from audit_graph import audit, verify
from e8_transform import E8Structure


@pytest.fixture(scope="module")
def roots():
    return E8Structure().root_lattice


@pytest.fixture(scope="module")
def results(roots):
    return audit(roots)


def test_breadth_first_paths_to_every_antipode(roots, results):
    adj = [set(np.flatnonzero(row == 1)) for row in roots @ roots.T]
    distances = Counter()
    for i, x in enumerate(roots):
        depth, ways, pending = {i: 0}, {i: 1}, deque([i])
        while pending:
            j = pending.popleft()
            for k in adj[j]:
                if k not in depth:
                    depth[k] = depth[j] + 1
                    ways[k] = 0
                    pending.append(k)
                if depth[k] == depth[j] + 1:
                    ways[k] += ways[j]
        end, = np.flatnonzero(np.all(roots == -x, axis=1))
        assert depth[end] == 3 and ways[end] == results["NBR-03"]["routes"] == 56
        distances.update(depth.values())
    assert [distances[i] for i in range(4)] == results["NBR-01"]["ordered_pairs_by_distance"]
    assert results["NBR-03"]["probability"] == pytest.approx(1/56**2)


def test_local_and_quotient_counts(results):
    assert results["NBR-02"]["common"] == [27, 12, 1]
    assert results["NBR-04"]["triangles_by_integer_count"] == [7168, 26880, 21504, 4928]
    assert results["NBR-05"] == {"extensions_per_triangle": 16, "tetrahedra": 241920}
    assert results["NBR-06"] == {"squares": 45360, "diagonal_pairs": 15120}
    assert results["NBR-07"]["integer_neighbors"] == [24, 28]
    assert results["NBR-08"]["neighbor_sum_factors"] == [28, 8]
    assert results["NBR-09"] == {"positive": 30240, "negative": 1120}
    assert results["NBR-10"] == {"pairs_per_center": 28, "pairings": 6720}


def test_archive_comparison_is_order_independent(roots, results, tmp_path):
    rows = [{"id": k, "results": v} for k, v in reversed(list(results.items()))]
    archive = {"revision": 83, "e8_reproduction": {"roots": roots[::-1].tolist()},
               "e8_graph_geometry": rows}
    path = tmp_path / "archive.json"
    raw = json.dumps(archive).encode()
    path.write_bytes(raw)
    cli = Path(__file__).resolve().parents[1] / "audit_graph.py"
    cmd = [sys.executable, "-B", str(cli), "--archive", str(path)]
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    assert report["matched"] == 10 and report["results"] == results
    assert path.read_bytes() == raw
    rows[0]["results"] = {"pairings": 0}
    with pytest.raises(ValueError, match="NBR-10"):
        verify(archive, roots, results)
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="exactly"):
        verify(archive, roots, results)
    archive["e8_reproduction"]["roots"].pop()
    with pytest.raises(ValueError, match="coordinates"):
        verify(archive, roots, results)
