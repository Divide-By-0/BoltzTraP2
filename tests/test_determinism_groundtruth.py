# -*- coding: utf-8 -*
#    BoltzTraP2, a program for interpolating band structures and calculating
#                semi-classical transport coefficients.
#
#    Ground-truth fail->pass regression tests for two audit findings:
#
#      1. Non-deterministic symmetry-star ordering in
#         BoltzTraP2.sphere.get_equivalences.  The C++/spglib backend emits the
#         SKW interpolation-basis stars in an order that depends on the spglib
#         version and the platform.  fite.fitde3D() assumes equivalences[0] is
#         the Gamma star (rhoi[0] == 0) and normalizes its roughness penalty by
#         R[1]; saved interpolation coefficients are only meaningful paired with
#         the exact star order they were fit in.  Without a canonical ordering,
#         saved coefficients (one platform's order) silently mispair with
#         freshly recomputed equivalences (another platform's order), shifting
#         interpolated bands by ~0.6 eV in the worst case and DOS bin counts by
#         a couple of bins.  The fix sorts stars into a platform-independent
#         canonical order (Gamma first, ascending |R|, lexicographic ties).
#
#      2. _suggest_nbins / BTPDOS raises OverflowError on a flat / degenerate
#         band (IQR == 0 -> Freedman-Diaconis bin width 0 -> inf bins).  The fix
#         drops the FD term in that degenerate case, mirroring numpy's own
#         "auto" criterion.
#
#    These tests are deterministic on any single machine: they drive the real
#    library code path while simulating *different backend emission orders* by
#    monkeypatching calc_sphere_quotient_set to return permuted copies of the
#    genuine backend output.  On the ORIGINAL (unsorted) code the permuted
#    orders propagate, Gamma is no longer first, and the physics diverges -> the
#    asserts fail.  On the FIXED (sorted) code every permutation collapses to
#    the same canonical order -> the asserts pass.

import os
import os.path
import random

import numpy as np
import pytest

import BoltzTraP2.dft
import BoltzTraP2.sphere
import BoltzTraP2.fite
import BoltzTraP2.bandlib

TEST_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(os.path.dirname(TEST_DIR), "data")

# Si is the real material the existing suite loads; it is small enough to fit
# twice quickly.  Bi2Te3 (a real commercial thermoelectric) is also present in
# data/ and is exercised by the fast ordering-only check below, but a full
# fitde3D on it takes ~30 s, too slow to fit twice in a unit test.
SI_DIR = os.path.join(DATA_DIR, "Si")
BI2TE3_DIR = os.path.join(DATA_DIR, "Bi2Te3")


def _stars_equal(a, b):
    """True if two equivalence lists contain the same stars in the same order."""
    if len(a) != len(b):
        return False
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def _equivalences_for_emission_order(atoms, magmom, nkpt, *, seed=None, reverse=False):
    """Run the REAL get_equivalences while forcing the backend to emit its
    stars in a permuted order, simulating a different spglib version/platform.

    We monkeypatch calc_sphere_quotient_set (the C++ entry point) so the genuine
    backend output is computed and then permuted with a FIXED seed before
    get_equivalences gets to (optionally) canonicalize it.  This means the
    library's own ordering logic -- present in the fixed code, absent in the
    original -- is what determines the result, which is exactly what we want to
    pin down.
    """
    real = BoltzTraP2.sphere.calc_sphere_quotient_set

    def patched(a, m, radius, bounds):
        out = list(real(a, m, radius, bounds))
        if reverse:
            out = list(reversed(out))
        if seed is not None:
            random.Random(seed).shuffle(out)
        return out

    BoltzTraP2.sphere.calc_sphere_quotient_set = patched
    try:
        return BoltzTraP2.sphere.get_equivalences(atoms, magmom, nkpt)
    finally:
        # REASON: get_equivalences resolves calc_sphere_quotient_set as a module
        # global, so we must restore it even if the call raises, or later tests
        # silently keep the permuting backend.
        BoltzTraP2.sphere.calc_sphere_quotient_set = real


@pytest.fixture()
def si_data():
    data = BoltzTraP2.dft.DFTData(SI_DIR)
    return data


def test_get_equivalences_canonical_order_is_permutation_invariant(si_data):
    """get_equivalences must yield ONE canonical order regardless of the order
    the backend happened to emit the stars in, with the Gamma star first.

    Fails on the original code: a reversed/shuffled backend emission propagates
    straight through, so the lists differ and Gamma is no longer first.
    """
    nkpt = 2 * len(si_data.kpoints)

    eq_identity = _equivalences_for_emission_order(
        si_data.atoms, si_data.magmom, nkpt
    )
    eq_reversed = _equivalences_for_emission_order(
        si_data.atoms, si_data.magmom, nkpt, reverse=True
    )
    eq_shuffled = _equivalences_for_emission_order(
        si_data.atoms, si_data.magmom, nkpt, seed=20260613
    )

    # The Gamma star (all-zero representative) must come first -- fitde3D relies
    # on equivalences[0] being Gamma.
    assert (eq_identity[0] == 0).all()
    assert (eq_reversed[0] == 0).all()
    assert (eq_shuffled[0] == 0).all()

    # All three backend emission orders must canonicalize to the SAME order.
    assert _stars_equal(eq_identity, eq_reversed)
    assert _stars_equal(eq_identity, eq_shuffled)

    # |R| must be (weakly) ascending -- the contract fitde3D's roughness
    # normalization by R[1] depends on.
    lattvec = si_data.atoms.get_cell().T
    norms = []
    for star in eq_identity:
        rep = min(map(tuple, star.tolist()))
        r = lattvec @ np.array(rep, dtype=float)
        norms.append(r @ r)
    assert np.all(np.diff(norms) >= -1e-8)


def test_physics_invariant_to_backend_emission_order(si_data):
    """The interpolated bands and DOS must be identical no matter what order the
    backend emitted the stars in.

    This is the real-world reproducibility hazard: coefficients fit on one
    platform's star order, evaluated against another platform's order.  On the
    fixed code both orders canonicalize identically, so coefficients pair with
    the right basis stars and the physics is bit-for-bit invariant.  On the
    original code the orders differ -> Gamma not first / coefficients mispaired
    -> bands shift by hundreds of meV and the assert fails.
    """
    nkpt = 2 * len(si_data.kpoints)
    lattvec = si_data.atoms.get_cell().T

    eq_a = _equivalences_for_emission_order(
        si_data.atoms, si_data.magmom, nkpt
    )
    eq_b = _equivalences_for_emission_order(
        si_data.atoms, si_data.magmom, nkpt, reverse=True
    )

    coeffs_a = BoltzTraP2.fite.fitde3D(si_data, eq_a)
    coeffs_b = BoltzTraP2.fite.fitde3D(si_data, eq_b)

    # Bands reconstructed from "platform A" coefficients, evaluated against both
    # the matching basis and "platform B"'s basis.  On the fixed code eq_a and
    # eq_b are identical so this is trivially exact; on the original code eq_b
    # is a different star order and the coefficients are mispaired.
    eband_a = BoltzTraP2.fite.getBTPbands(eq_a, coeffs_a, lattvec)[0]
    eband_b = BoltzTraP2.fite.getBTPbands(eq_b, coeffs_a, lattvec)[0]
    np.testing.assert_allclose(eband_a, eband_b, atol=1e-10, rtol=0.0)

    # Coefficient arrays themselves must agree (canonical order => identical fit).
    np.testing.assert_allclose(coeffs_a, coeffs_b, atol=1e-10, rtol=0.0)

    # And the resulting DOS must match to ~1e-10 of its peak.
    vvband_a = BoltzTraP2.fite.getBTPbands(eq_a, coeffs_a, lattvec)[1]
    vvband_b = BoltzTraP2.fite.getBTPbands(eq_b, coeffs_a, lattvec)[1]
    dose_a, dos_a, _, _ = BoltzTraP2.bandlib.BTPDOS(eband_a, vvband_a)
    dose_b, dos_b, _, _ = BoltzTraP2.bandlib.BTPDOS(eband_b, vvband_b)
    assert dos_a.shape == dos_b.shape  # identical bin count
    peak = max(dos_a.max(), 1.0)
    np.testing.assert_allclose(dos_a, dos_b, atol=1e-10 * peak, rtol=0.0)


def test_bi2te3_gamma_star_first():
    """Fast ordering-only smoke check on Bi2Te3, a real commercial thermoelectric.

    No fit (too slow on Bi2Te3); just confirms the canonical ordering puts the
    Gamma star first and is permutation-invariant on a second, larger system.
    """
    if not os.path.isdir(BI2TE3_DIR):
        pytest.skip("Bi2Te3 data not present")
    data = BoltzTraP2.dft.DFTData(BI2TE3_DIR)
    # Modest nkpt keeps the star count small and the call sub-second.
    nkpt = len(data.kpoints) // 4

    eq_identity = _equivalences_for_emission_order(
        data.atoms, data.magmom, nkpt
    )
    eq_reversed = _equivalences_for_emission_order(
        data.atoms, data.magmom, nkpt, reverse=True
    )
    assert (eq_identity[0] == 0).all()
    assert (eq_reversed[0] == 0).all()
    assert _stars_equal(eq_identity, eq_reversed)


def test_suggest_nbins_flat_band_no_overflow():
    """_suggest_nbins must return a finite bin count for a (nearly) flat band.

    A band that is constant except for two outlier k-points has IQR == 0, so the
    Freedman-Diaconis bin width is 0 and the FD bin count is inf.  The original
    code does int(np.ceil(inf)) and raises OverflowError; the fix drops the FD
    term in that degenerate case (as numpy's "auto" does).
    """
    eband = np.ones((1, 200))
    eband[0, 0] = 0.0
    eband[0, 1] = 5.0
    erange = (eband.min(), eband.max())

    nbins = BoltzTraP2.bandlib._suggest_nbins(eband, erange)
    assert np.isfinite(nbins)
    assert nbins > 0


def test_BTPDOS_flat_band_no_overflow():
    """BTPDOS must not raise OverflowError on a flat/degenerate band."""
    eband = np.ones((1, 200))
    eband[0, 0] = 0.0
    eband[0, 1] = 5.0
    # Minimal transport-DOS weighting; we only care that binning succeeds.
    vvband = np.zeros((1, 3, 3, 200))
    dose, dos, vvdos, cdos = BoltzTraP2.bandlib.BTPDOS(eband, vvband)
    assert dose.size > 0
    assert np.all(np.isfinite(dos))
