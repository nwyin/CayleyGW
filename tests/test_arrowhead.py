"""Parity, edge-case, and kernel tests for the matrix-free arrowhead eigensolver."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import sector_source
from pyscf import gto, scf

from cayleygw import (
    CayleyGW,
    Sector,
    UpfoldedDysonHamiltonian,
    ValidationError,
    diagonalize_upfolded,
    extract_ip_ea,
)


def _assert_ipea_parity(
    got,
    expected,
    *,
    energy_tol: float = 1.0e-11,
    weight_tol: float = 1.0e-10,
) -> None:
    """Assert exact index, count, energy, and weight parity between two IPEAResults."""

    assert got.chemical_potential == pytest.approx(expected.chemical_potential, abs=1.0e-14)
    assert got.minimum_weight == pytest.approx(expected.minimum_weight, abs=0.0)
    assert got.n_occupied_poles == expected.n_occupied_poles
    assert got.n_unoccupied_poles == expected.n_unoccupied_poles
    assert got.n_boundary_poles == expected.n_boundary_poles
    np.testing.assert_array_equal(got.ip_eigenvalue_indices, expected.ip_eigenvalue_indices)
    np.testing.assert_array_equal(got.ea_eigenvalue_indices, expected.ea_eigenvalue_indices)
    np.testing.assert_allclose(
        got.ionization_potentials,
        expected.ionization_potentials,
        atol=energy_tol,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        got.electron_affinities,
        expected.electron_affinities,
        atol=energy_tol,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        got.removal_pole_energies,
        expected.removal_pole_energies,
        atol=energy_tol,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        got.addition_pole_energies,
        expected.addition_pole_energies,
        atol=energy_tol,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        got.ip_physical_weights,
        expected.ip_physical_weights,
        atol=weight_tol,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        got.ea_physical_weights,
        expected.ea_physical_weights,
        atol=weight_tol,
        rtol=0.0,
    )


def _rhf_df(atom: str, basis: str = "cc-pvdz"):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis="weigend")
    mf.conv_tol = 1.0e-11
    mf.kernel()
    assert mf.converged
    return mf


def _synthetic_arrowhead(
    *,
    m_dim: int = 36,
    k_half: int = 150,
    mu: float = -0.1,
    pole_on_mu: bool = False,
    eigenvalue_on_mu: bool = False,
    satellites_in_gap: bool = False,
    seed: int = 11,
) -> UpfoldedDysonHamiltonian:
    """Build a synthetic complex Hermitian arrowhead Hamiltonian with D > 256."""

    rng = np.random.default_rng(seed)
    occ_mo = np.linspace(-2.5, mu - 0.15, m_dim // 2)
    virt_mo = np.linspace(mu + 0.15, 2.5, m_dim - m_dim // 2)
    f_mat = np.diag(np.concatenate([occ_mo, virt_mo])).astype(np.complex128)
    pert = 0.01 * (rng.standard_normal((m_dim, m_dim)) + 1j * rng.standard_normal((m_dim, m_dim)))
    f_mat = 0.5 * (f_mat + pert + (f_mat + pert).conj().T)

    d_hole = -np.linspace(0.5, 4.0, k_half) + mu
    d_part = np.linspace(0.5, 4.0, k_half) + mu
    w_hole = 0.02 * (
        rng.standard_normal((m_dim, k_half)) + 1j * rng.standard_normal((m_dim, k_half))
    )
    w_part = 0.02 * (
        rng.standard_normal((m_dim, k_half)) + 1j * rng.standard_normal((m_dim, k_half))
    )

    if satellites_in_gap:
        # Place 8 weakly-coupled bath poles inside the gap so low-weight satellites
        # lie closer to mu than the true quasiparticles.
        d_hole[:4] = mu - np.array([0.02, 0.04, 0.06, 0.08])
        d_part[:4] = mu + np.array([0.02, 0.04, 0.06, 0.08])
        w_hole[:, :4] *= 0.05
        w_part[:, :4] *= 0.05

    if pole_on_mu:
        d_hole[0] = mu

    if eigenvalue_on_mu:
        # Decouple orbital 0 near mu (within 1e-13 < 1e-12*scale) so S(mu) triggers
        # the singularity nudge while remaining unambiguously above mu (>100 ULPs).
        f_mat[0, :] = 0.0
        f_mat[:, 0] = 0.0
        f_mat[0, 0] = mu + 1.0e-13
        w_hole[0, :] = 0.0
        w_part[0, :] = 0.0

    return UpfoldedDysonHamiltonian(
        reference_operator=f_mat,
        hole=sector_source(Sector.HOLE, d_hole, w_hole),
        particle=sector_source(Sector.PARTICLE, d_part, w_part),
    )


@pytest.mark.pyscf
@pytest.mark.parametrize(
    ("atom", "basis"),
    [
        ("O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", "cc-pvdz"),
        ("C 0 0 0; O 0 0 1.128", "cc-pvdz"),
        ("N 0 0 0; N 0 0 1.098", "cc-pvdz"),
        (
            "C 0.0000 1.3964 0.0000; C 1.2093 0.6982 0.0000; "
            "C 1.2093 -0.6982 0.0000; C 0.0000 -1.3964 0.0000; "
            "C -1.2093 -0.6982 0.0000; C -1.2093 0.6982 0.0000; "
            "H 0.0000 2.4842 0.0000; H 2.1514 1.2421 0.0000; "
            "H 2.1514 -1.2421 0.0000; H 0.0000 -2.4842 0.0000; "
            "H -2.1514 -1.2421 0.0000; H -2.1514 1.2421 0.0000",
            "cc-pvdz",
        ),
        (
            "C 0.0000 1.4046 0.0000; C 0.0000 -1.4046 0.0000; "
            "C 1.2164 0.7023 0.0000; C 1.2164 -0.7023 0.0000; "
            "C -1.2164 0.7023 0.0000; C -1.2164 -0.7023 0.0000; "
            "C 2.4328 1.4046 0.0000; C 2.4328 -1.4046 0.0000; "
            "C 3.6492 0.7023 0.0000; C 3.6492 -0.7023 0.0000; "
            "H 0.0000 2.4900 0.0000; H 0.0000 -2.4900 0.0000; "
            "H -2.1564 1.2450 0.0000; H -2.1564 -1.2450 0.0000; "
            "H 2.4328 2.4900 0.0000; H 2.4328 -2.4900 0.0000; "
            "H 4.5892 1.2450 0.0000; H 4.5892 -1.2450 0.0000",
            "cc-pvdz",
        ),
    ],
    ids=["H2O", "CO", "N2", "benzene", "naphthalene"],
)
def test_molecular_frontier_ip_ea_parity(atom: str, basis: str) -> None:
    mf = _rhf_df(atom, basis)
    gw_dense = CayleyGW(mf, verbose=0)
    expected = gw_dense.kernel(3, n_ip=3, n_ea=3, diagonalize_method="dense")
    assert gw_dense.spectrum is not None

    gw_arrow = CayleyGW(mf, verbose=0)
    got = gw_arrow.kernel(3, n_ip=3, n_ea=3, diagonalize_method="arrowhead")
    assert gw_arrow.spectrum is None
    _assert_ipea_parity(got, expected)

    # Also test direct Hamiltonian call splitting degenerate states when present.
    expected_2 = extract_ip_ea(gw_dense.spectrum, n_ip=2, n_ea=2, verbose=0)
    got_2 = gw_arrow.hamiltonian.frontier_ip_ea(n_ip=2, n_ea=2, verbose=0)
    _assert_ipea_parity(got_2, expected_2)


def test_synthetic_arrowhead_edge_cases() -> None:
    mu = -0.1
    for kwargs in (
        dict(),
        dict(pole_on_mu=True),
        dict(eigenvalue_on_mu=True),
        dict(satellites_in_gap=True),
    ):
        ham = _synthetic_arrowhead(mu=mu, **kwargs)
        assert ham.dimension == 336
        dense = extract_ip_ea(
            diagonalize_upfolded(ham, verbose=0),
            n_ip=4,
            n_ea=4,
            chemical_potential=mu,
            minimum_weight=0.1,
            verbose=0,
        )
        arrow = ham.frontier_ip_ea(
            n_ip=4,
            n_ea=4,
            chemical_potential=mu,
            minimum_weight=0.1,
            verbose=0,
        )
        _assert_ipea_parity(arrow, dense)

    # Zero counts and zero minimum_weight.
    ham = _synthetic_arrowhead(mu=mu, satellites_in_gap=True)
    spectrum = diagonalize_upfolded(ham, verbose=0)
    for n_ip, n_ea, mw in ((0, 3, 0.1), (3, 0, 0.1), (2, 2, 0.0), (2, 2, 0.5)):
        expected = extract_ip_ea(
            spectrum,
            n_ip=n_ip,
            n_ea=n_ea,
            chemical_potential=mu,
            minimum_weight=mw,
            verbose=0,
        )
        got = ham.frontier_ip_ea(
            n_ip=n_ip,
            n_ea=n_ea,
            chemical_potential=mu,
            minimum_weight=mw,
            verbose=0,
        )
        _assert_ipea_parity(got, expected)


def test_arrowhead_empty_sector_and_validation(h2_rhf) -> None:
    m_dim = 280
    f_mat = np.diag(np.linspace(-1.0, 1.0, m_dim)).astype(np.complex128)
    ham_empty = UpfoldedDysonHamiltonian(
        reference_operator=f_mat,
        hole=sector_source(Sector.HOLE, np.empty(0), np.empty((m_dim, 0))),
        particle=sector_source(Sector.PARTICLE, np.empty(0), np.empty((m_dim, 0))),
    )
    expected = extract_ip_ea(
        diagonalize_upfolded(ham_empty, verbose=0),
        n_ip=3,
        n_ea=3,
        chemical_potential=0.0,
        verbose=0,
    )
    got = ham_empty.frontier_ip_ea(n_ip=3, n_ea=3, chemical_potential=0.0, verbose=0)
    _assert_ipea_parity(got, expected)

    with pytest.raises(ValidationError, match="diagonalize_method"):
        CayleyGW(h2_rhf, n_q=16, verbose=0).kernel(
            1, diagonalize_method="invalid"  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError, match="n_ip"):
        ham_empty.frontier_ip_ea(n_ip=-1, chemical_potential=0.0, verbose=0)
    with pytest.raises(ValidationError, match="minimum_weight"):
        ham_empty.frontier_ip_ea(minimum_weight=-0.1, chemical_potential=0.0, verbose=0)
    with pytest.raises(ValidationError, match="chemical_potential"):
        ham_empty.frontier_ip_ea(verbose=0)
