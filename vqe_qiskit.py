"""Variational Quantum Eigensolver with the Qiskit stack (qiskit-nature + qiskit-algorithms).

Usage:
    python vqe_qiskit.py h2 | lih | h2o | tfim | h2-curve | path/to/hamiltonian.txt
"""
import sys
import warnings
from functools import partial

import numpy as np
from pyscf import gto, mcscf, scf
from qiskit import transpile
from qiskit.circuit.library import efficient_su2
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from scipy.optimize import minimize
from scipy.sparse import SparseEfficiencyWarning

warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)  # raised inside qiskit-nature, harmless
CHEM_ACC = 1.6e-3  # Ha
SEED = 7
OPTIMIZER = partial(minimize, method="L-BFGS-B")  # same optimizer and settings as vqe_numpy.py
# name: (geometry in Angstrom, active electrons, active spatial orbitals)
MOLECULES = {
    "h2": ("H 0 0 0; H 0 0 0.74", 2, 2),
    "lih": ("Li 0 0 0; H 0 0 1.6", 2, 5),  # full valence; (2e,3o) holds only 1 mHa of correlation
    "h2o": ("O 0 0 0; H 0 0.7572 0.5865; H 0 -0.7572 0.5865", 4, 4),
}


def solve_molecule(atom, nelec, norb):
    problem = ActiveSpaceTransformer(nelec, norb).transform(PySCFDriver(atom=atom, basis="sto3g").run())
    mapper = JordanWignerMapper()
    norb, npart = problem.num_spatial_orbitals, problem.num_particles
    ansatz = UCCSD(norb, npart, mapper, initial_state=HartreeFock(norb, npart, mapper))
    # Synthesize the PauliEvolutionGates once; otherwise every energy evaluation redoes it (~19x slower for H2O).
    ansatz = transpile(ansatz, basis_gates=["rz", "sx", "x", "cx"], optimization_level=0)
    vqe = VQE(StatevectorEstimator(), ansatz, OPTIMIZER, initial_point=np.zeros(ansatz.num_parameters))
    e_vqe = GroundStateEigensolver(mapper, vqe).solve(problem).total_energies[0]
    numpy_solver = NumPyMinimumEigensolver(filter_criterion=problem.get_default_filter_criterion())
    exact = GroundStateEigensolver(mapper, numpy_solver).solve(problem).total_energies[0]

    # Check the Hamiltonian qiskit-nature built against PySCF's own exact active-space energy.
    mf = scf.RHF(gto.M(atom=atom, basis="sto-3g", verbose=0)).run()
    e_casci = mcscf.CASCI(mf, norb, nelec).kernel()[0]
    assert abs(exact - e_casci) < 1e-6, f"Hamiltonian is wrong: exact {exact} vs PySCF CASCI {e_casci}"
    return e_vqe, exact, mf.e_tot, ansatz.num_qubits, ansatz.num_parameters


def solve_pauli(op):
    n = op.num_qubits
    ansatz = efficient_su2(n, reps=n, entanglement="linear")
    x0 = np.random.default_rng(SEED).normal(0, 0.1, ansatz.num_parameters)
    res = VQE(StatevectorEstimator(), ansatz, OPTIMIZER, initial_point=x0).compute_minimum_eigenvalue(op)
    exact = NumPyMinimumEigensolver().compute_minimum_eigenvalue(op).eigenvalue
    return res.eigenvalue.real, exact.real, n, ansatz.num_parameters


def tfim(n=6, J=1.0, h=1.0):
    """H = -J sum Z_i Z_{i+1} - h sum X_i, open boundaries."""
    terms = [("ZZ", [i, i + 1], -J) for i in range(n - 1)] + [("X", [i], -h) for i in range(n)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def read_hamiltonian(path):
    terms = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2 or set(parts[1]) - set("IXYZ"):
                raise ValueError(f"{path}:{lineno}: expected 'coeff PAULISTRING', got {line!r}")
            terms.append((parts[1], float(parts[0])))
    if not terms or len({len(label) for label, _ in terms}) != 1:
        raise ValueError(f"{path}: need at least one term, all Pauli strings the same length")
    return SparsePauliOp.from_list(terms).simplify()  # Qiskit labels: rightmost character is qubit 0


def report(name, e_vqe, exact, nq, nparams, check=True):
    err = abs(e_vqe - exact)
    print(f"{name}: {nq} qubits, {nparams} parameters")
    print(f"  VQE energy   {e_vqe:.8f}\n  exact energy {exact:.8f}\n  error        {err:.2e}")
    if check:
        assert err < CHEM_ACC, f"{name}: VQE error {err:.2e} is not below {CHEM_ACC}"


def h2_curve(out="h2_curve_qiskit.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rs = np.round(np.arange(0.3, 2.51, 0.1), 2)
    rows = []
    for r in rs:
        e_vqe, exact, hf, nq, npar = solve_molecule(f"H 0 0 0; H 0 0 {r}", 2, 2)
        report(f"h2 @ {r} A", e_vqe, exact, nq, npar)
        rows.append((e_vqe, exact, hf))
    vqe, exact, hf = np.array(rows).T
    plot_curve(plt, rs, vqe, exact, hf, "H₂ dissociation, STO-3G (Qiskit VQE)", out)
    print(f"saved {out}")


def plot_curve(plt, rs, vqe, exact, hf, title, out):
    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.plot(rs, exact, color="#f47230", lw=2, label="Exact (CASCI)")
    ax.plot(rs, hf, color="#00b894", lw=2, ls="--", label="Hartree-Fock")
    ax.plot(rs, vqe, "o", color="#257de0", ms=5, mec="white", mew=1, label="VQE (UCCSD)")
    ax.annotate("Hartree-Fock", (rs[-1], hf[-1]), xytext=(-4, 8), textcoords="offset points",
                ha="right", color=ink2, fontsize=9)
    ax.annotate("Exact = VQE", (rs[-1], exact[-1]), xytext=(-4, -14), textcoords="offset points",
                ha="right", color=ink2, fontsize=9)
    ax.set_title(title, color=ink, fontsize=11, loc="left")
    ax.set_xlabel("H–H distance (Å)", color=ink2)
    ax.set_ylabel("Energy (Ha)", color=ink2)
    ax.grid(color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.tick_params(colors=ink2)
    ax.legend(frameon=False, labelcolor=ink2)
    fig.tight_layout()
    fig.savefig(out)


def main(arg):
    if arg in MOLECULES:
        e_vqe, exact, _, nq, npar = solve_molecule(*MOLECULES[arg])
        report(arg, e_vqe, exact, nq, npar)
    elif arg == "tfim":
        report("tfim", *solve_pauli(tfim()))
    elif arg == "h2-curve":
        h2_curve()
    else:
        report(arg, *solve_pauli(read_hamiltonian(arg)), check=False)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
