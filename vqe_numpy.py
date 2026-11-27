"""Variational Quantum Eigensolver from scratch: numpy statevector, own Jordan-Wigner, own UCCSD.

PySCF is used only for molecular integrals. Usage:
    python vqe_numpy.py h2 | lih | h2o | tfim | h2-curve | path/to/hamiltonian.txt
"""
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf
from scipy.optimize import minimize

CHEM_ACC = 1.6e-3  # Ha
SEED = 7
# name: (geometry in Angstrom, active electrons, active spatial orbitals)
MOLECULES = {
    "h2": ("H 0 0 0; H 0 0 0.74", 2, 2),
    "lih": ("Li 0 0 0; H 0 0 1.6", 2, 5),  # full valence; (2e,3o) holds only 1 mHa of correlation
    "h2o": ("O 0 0 0; H 0 0.7572 0.5865; H 0 -0.7572 0.5865", 4, 4),
}

# ---------- Pauli algebra: an operator is {label: coeff}, label[-1] is qubit 0 (Qiskit order) ----------

_MUL = {}
for _p in "IXYZ":
    _MUL["I", _p] = _MUL[_p, "I"] = (1, _p)
    _MUL[_p, _p] = (1, "I")
for _a, _b, _c in ("XYZ", "YZX", "ZXY"):
    _MUL[_a, _b], _MUL[_b, _a] = (1j, _c), (-1j, _c)


def mul(A, B):
    out = defaultdict(complex)
    for a, ca in A.items():
        for b, cb in B.items():
            phase, label = 1, []
            for x, y in zip(a, b):
                ph, p = _MUL[x, y]
                phase *= ph
                label.append(p)
            out["".join(label)] += phase * ca * cb
    return out


def ladder(j, nq, dagger):
    """Jordan-Wigner a_j / a_j^dagger = Z...Z (X +- iY)/2 on qubit j."""
    def label(p):
        s = ["I"] * (nq - 1 - j) + [p] + ["Z"] * j
        return "".join(s)
    return {label("X"): 0.5, label("Y"): -0.5j if dagger else 0.5j}


def real_op(A, what):
    for label, c in A.items():
        assert abs(c.imag) < 1e-10, f"{what} has complex coefficient on {label}"
    return {label: c.real for label, c in A.items() if abs(c) > 1e-10}


def molecular_hamiltonian(h1, eri, ecore, n):
    """Spin-orbital order is blocked: alpha orbitals are qubits 0..n-1, beta are n..2n-1."""
    nq = 2 * n
    cr = [ladder(j, nq, True) for j in range(nq)]
    an = [ladder(j, nq, False) for j in range(nq)]
    H = defaultdict(complex, {"I" * nq: ecore})

    def add(term, c):
        for k, v in term.items():
            H[k] += c * v

    for s in (0, 1):
        for p in range(n):
            for q in range(n):
                if abs(h1[p, q]) > 1e-12:
                    add(mul(cr[p + s * n], an[q + s * n]), h1[p, q])
    # 1/2 sum (pq|rs) a+_{p s} a+_{r t} a_{s t} a_{q s}, chemist-notation integrals
    for s in (0, 1):
        for t in (0, 1):
            for p in range(n):
                for q in range(n):
                    for r in range(n):
                        for u in range(n):
                            v = eri[p, q, r, u]
                            P, Q, R, U = p + s * n, q + s * n, r + t * n, u + t * n
                            if abs(v) < 1e-12 or P == R or Q == U:
                                continue
                            add(mul(mul(mul(cr[P], cr[R]), an[U]), an[Q]), 0.5 * v)
    return real_op(H, "Hamiltonian")


# ---------- Statevector simulation (bit k of the index is qubit k) ----------

@lru_cache(maxsize=None)
def _pauli_action(label):
    """P|b> = i^ny (-1)^popcount(b & z) |b ^ x>, so (P psi)[c] = factor[c] * psi[c ^ x]."""
    nq = len(label)
    x = z = ny = 0
    for k, p in enumerate(reversed(label)):
        x |= (p in "XY") << k
        z |= (p in "ZY") << k
        ny += p == "Y"
    src = np.arange(2**nq) ^ x
    factor = 1j**ny * np.where(np.bitwise_count(src & z) & 1, -1.0, 1.0)
    return src, factor


def apply_pauli(label, psi):
    src, factor = _pauli_action(label)
    return factor * psi[src]


def pauli_rotation(psi, label, phi):
    """exp(-i phi P) psi = cos(phi) psi - i sin(phi) P psi, since P^2 = I."""
    return np.cos(phi) * psi - 1j * np.sin(phi) * apply_pauli(label, psi)


def cnot(psi, control, target):
    idx = np.arange(len(psi))
    return psi[idx ^ (((idx >> control) & 1) << target)]


def energy(H, psi):
    return sum(c * np.vdot(psi, apply_pauli(label, psi)).real for label, c in H.items())


def dense_matrix(H, nq):
    M = np.zeros((2**nq, 2**nq), complex)
    rows = np.arange(2**nq)
    for label, c in H.items():
        src, factor = _pauli_action(label)
        M[rows, src] += c * factor
    return M


# ---------- Ansatze ----------

def commute(a, b):
    return sum(x != "I" and y != "I" and x != y for x, y in zip(a, b)) % 2 == 0


def uccsd_generators(n, na, nb):
    """For each excitation T, the Hermitian G = i(T - T^dagger) so that exp(theta(T - T^dagger)) = exp(-i theta G)."""
    nq = 2 * n
    oa, va = range(na), range(na, n)
    ob, vb = range(n, n + nb), range(n + nb, nq)
    singles = [((i,), (a,)) for occ, vir in ((oa, va), (ob, vb)) for i in occ for a in vir]
    doubles = [((i, j), (a, b)) for occ, vir in ((oa, va), (ob, vb))
               for i in occ for j in occ if i < j for a in vir for b in vir if a < b]
    doubles += [((i, j), (a, b)) for i in oa for j in ob for a in va for b in vb]
    gens = []
    for occ, vir in singles + doubles:
        T = {"I" * nq: 1}
        for a in vir:
            T = mul(T, ladder(a, nq, True))
        for i in reversed(occ):
            T = mul(T, ladder(i, nq, False))
        G = real_op({k: 1j * (c - c.conjugate()) for k, c in T.items()}, "UCCSD generator")
        labels = list(G)
        # The terms of one excitation commute, so exp(-i theta G) is exactly a product of Pauli rotations.
        assert all(commute(a, b) for a in labels for b in labels)
        gens.append(list(G.items()))
    return gens


def uccsd_state(theta, gens, hf_index, nq):
    psi = np.zeros(2**nq, complex)
    psi[hf_index] = 1
    for t, gen in zip(theta, gens):
        for label, g in gen:
            psi = pauli_rotation(psi, label, t * g)
    return psi


def single(q, p, nq):
    return "I" * (nq - 1 - q) + p + "I" * q


def hea_state(theta, nq, reps):
    """Same layout as Qiskit's efficient_su2(entanglement='linear'): RY layer, RZ layer, CNOT ladder, repeat."""
    psi = np.zeros(2**nq, complex)
    psi[0] = 1
    it = iter(theta)
    for layer in range(reps + 1):
        if layer:
            for q in range(nq - 1):
                psi = cnot(psi, q, q + 1)
        for p in "YZ":
            for q in range(nq):
                psi = pauli_rotation(psi, single(q, p, nq), next(it) / 2)
    return psi


def run_vqe(H, prepare, x0):
    return minimize(lambda th: energy(H, prepare(th)), x0, method="L-BFGS-B")


# ---------- Problems ----------

def solve_molecule(atom, nelec, norb):
    mf = scf.RHF(gto.M(atom=atom, basis="sto-3g", verbose=0)).run()
    cas = mcscf.CASCI(mf, norb, nelec)
    e_casci = cas.kernel()[0]
    h1, ecore = cas.get_h1eff()
    eri = ao2mo.restore(1, cas.get_h2eff(), norb)
    H = molecular_hamiltonian(h1, eri, ecore, norb)
    nq, na, nb = 2 * norb, nelec // 2, nelec // 2

    # Exact reference: lowest eigenvalue with the right alpha/beta electron counts.
    idx = np.arange(2**nq)
    alpha, beta = (1 << norb) - 1, ((1 << norb) - 1) << norb
    sector = idx[(np.bitwise_count(idx & alpha) == na) & (np.bitwise_count(idx & beta) == nb)]
    exact = np.linalg.eigvalsh(dense_matrix(H, nq)[np.ix_(sector, sector)])[0]
    assert abs(exact - e_casci) < 1e-6, f"Hamiltonian is wrong: exact {exact} vs PySCF CASCI {e_casci}"

    gens = uccsd_generators(norb, na, nb)
    hf_index = (1 << na) - 1 | ((1 << nb) - 1) << norb
    res = run_vqe(H, lambda th: uccsd_state(th, gens, hf_index, nq), np.zeros(len(gens)))
    return res.fun, exact, mf.e_tot, nq, len(gens)


def solve_pauli(H):
    nq = len(next(iter(H)))
    x0 = np.random.default_rng(SEED).normal(0, 0.1, 2 * nq * (nq + 1))
    res = run_vqe(H, lambda th: hea_state(th, nq, nq), x0)
    exact = np.linalg.eigvalsh(dense_matrix(H, nq))[0]
    return res.fun, exact, nq, len(x0)


def tfim(n=6, J=1.0, h=1.0):
    """H = -J sum Z_i Z_{i+1} - h sum X_i, open boundaries."""
    H = {}
    for i in range(n - 1):
        H["I" * (n - 2 - i) + "ZZ" + "I" * i] = -J
    for i in range(n):
        H[single(i, "X", n)] = -h
    return H


def read_hamiltonian(path):
    H = defaultdict(float)
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2 or set(parts[1]) - set("IXYZ"):
                raise ValueError(f"{path}:{lineno}: expected 'coeff PAULISTRING', got {line!r}")
            H[parts[1]] += float(parts[0])
    if not H or len({len(k) for k in H}) != 1:
        raise ValueError(f"{path}: need at least one term, all Pauli strings the same length")
    return dict(H)


def report(name, e_vqe, exact, nq, nparams, check=True):
    err = abs(e_vqe - exact)
    print(f"{name}: {nq} qubits, {nparams} parameters")
    print(f"  VQE energy   {e_vqe:.8f}\n  exact energy {exact:.8f}\n  error        {err:.2e}")
    if check:
        assert err < CHEM_ACC, f"{name}: VQE error {err:.2e} is not below {CHEM_ACC}"


def h2_curve(out="h2_curve_numpy.png"):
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
    plot_curve(plt, rs, vqe, exact, hf, "H₂ dissociation, STO-3G (numpy VQE)", out)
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
