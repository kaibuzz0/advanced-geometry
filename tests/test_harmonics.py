"""Sounds to Matter PKT-01 and PKT-03–05, plus premixed packet tests."""

from itertools import combinations

import numpy as np
import pytest

from e8_transform import HarmonicTransform


@pytest.fixture
def transform():
    return HarmonicTransform()


def test_phase_and_coordinate_order(transform):
    # At a quarter cycle the successive harmonics are quarter turns.
    expected = np.sqrt(2) * np.array([0, 1, -1, 0, 0, -1, 1, 0])
    np.testing.assert_allclose(transform.encode(np.eye(8))[:, 4], expected, atol=1e-14)


@pytest.mark.parametrize("n", [9, 16])
def test_full_catalog_geometry(n):
    transform = HarmonicTransform(n)
    roots = transform.e8.root_lattice
    packets = transform.encode(roots)
    assert packets.shape == (240, n)
    np.testing.assert_allclose(transform.decode(packets), roots, rtol=0, atol=1e-14)
    np.testing.assert_allclose(packets @ packets.T / n, roots @ roots.T, rtol=0, atol=1e-14)


def test_eight_samples_alias_the_fourth_sine():
    transform = HarmonicTransform(8)
    packets = transform.encode(transform.e8.root_lattice)
    assert np.linalg.matrix_rank(transform.basis, tol=1e-10) == 7
    _, counts = np.unique(packets.round(9), axis=0, return_counts=True)
    assert (len(counts), sum(counts == 1), sum(counts == 2)) == (226, 212, 14)
    with pytest.raises(ValueError, match="at least 9"):
        transform.decode(packets)


def test_three_position_separation(transform):
    packets = transform.encode(transform.e8.root_lattice)
    i, j = np.triu_indices(len(packets), k=1)
    squared = (packets[i] - packets[j]) ** 2
    masks = list(combinations(range(16), 3))
    gaps = np.sqrt([squared[:, mask].sum(axis=1).min() for mask in masks])
    assert np.count_nonzero(gaps > 1e-9) == 288
    best = np.flatnonzero(gaps >= gaps.max() - 1e-9)[0]
    assert masks[best] == (1, 2, 7)
    assert gaps[best] == pytest.approx(0.248678875)
    assert gaps[0] == pytest.approx(0.0687224542)


def test_sparse_catalog_matches_do_not_determine_arbitrary_vectors(transform):
    mask = [1, 2, 7]
    for root in transform.e8.root_lattice:
        matches, error = transform.nearest_roots(transform.encode(root)[mask], mask)
        np.testing.assert_array_equal(matches, root[None, :])
        assert error < 1e-12
    projection = transform.basis[mask]
    _, _, vh = np.linalg.svd(projection)
    assert np.linalg.matrix_rank(projection) == 3
    np.testing.assert_allclose(projection @ vh[3:].T, 0, atol=1e-12)


def test_sparse_tie_returns_both_roots(transform):
    root = transform.e8.root_lattice[0]
    matches, error = transform.nearest_roots(transform.encode(root)[:2], [0, 1])
    assert len(matches) == 2 and error < 1e-12
    assert any(np.array_equal(root, match) for match in matches)


def test_invalid_data(transform):
    with pytest.raises(ValueError):
        HarmonicTransform(0)
    with pytest.raises(ValueError):
        transform.encode(np.ones(8, dtype=complex))
    with pytest.raises(ValueError):
        transform.decode(np.full(16, np.nan))
    with pytest.raises(ValueError):
        transform.decode(np.zeros(15))
    for mask in ([], [1, 1], [-1], [16], [1.5], [0]):
        with pytest.raises(ValueError):
            transform.nearest_roots([0, 0], mask)


def test_premixed_power_classes_and_geometry():
    transform = HarmonicTransform(premix=True)
    roots = transform.e8.root_lattice
    packets = transform.encode(roots)
    np.testing.assert_allclose(transform.decode(packets), roots, rtol=0, atol=1e-14)
    np.testing.assert_allclose(packets @ packets.T / 16, roots @ roots.T, rtol=0, atol=1e-14)
    z = np.fft.rfft(packets)[:, 1:5].conj() * np.sqrt(2) / 16
    assert np.min(abs(z[:, :2])) > 0.05
    _, groups = np.unique((abs(z) ** 2).round(10), axis=0, return_inverse=True)
    assert len(np.unique(groups)) == 120
    for group in range(120):
        pair = roots[groups.ravel() == group]
        assert len(pair) == 2
        np.testing.assert_array_equal(pair[0], -pair[1])


@pytest.mark.parametrize("n", [9, 16])
def test_shifted_roots(n):
    transform = HarmonicTransform(n, premix=True)
    roots = transform.e8.root_lattice
    spectra = np.fft.rfft(transform.encode(roots))
    for shift in [*range(n), 2.375, -0.125]:
        phase = np.exp(-2j * np.pi * np.fft.rfftfreq(n) * shift)
        packets = np.fft.irfft(spectra * phase, n=n)
        for packet, root in zip(packets, roots):
            match, delay = transform.match_shifted_root(packet)
            np.testing.assert_array_equal(match, root)
            assert 0 <= delay < n
            assert abs(delay - shift % n) < 1e-10


def test_shifted_root_rejections(transform):
    mixed = HarmonicTransform(premix=True)
    packet = mixed.encode(mixed.e8.root_lattice[0])
    with pytest.raises(ValueError, match="premix=True"):
        transform.match_shifted_root(packet)
    with pytest.raises(ValueError, match="at least 9"):
        HarmonicTransform(8, premix=True).match_shifted_root(packet[:8])
    for invalid in [np.zeros(16), packet * 0.9, packet[:-1], packet[None, :]]:
        with pytest.raises(ValueError):
            mixed.match_shifted_root(invalid)
    # Both changes preserve the power and cubic signatures.
    spectrum = np.fft.rfft(packet)
    spectrum[3] *= 1j
    for invalid in [packet + 0.01, np.fft.irfft(spectrum)]:
        with pytest.raises(ValueError, match="Full cycle"):
            mixed.match_shifted_root(invalid)
