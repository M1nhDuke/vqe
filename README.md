# Variational Quantum Eigensolver, two ways

Two independent implementations of the Variational Quantum Eigensolver (VQE). Both find ground-state energies on an exact statevector simulator:

- **`vqe_numpy.py`**: written from scratch. It has its own statevector simulator, Pauli algebra, Jordan-Wigner mapping, UCCSD ansatz and term-by-term energy calculation. PySCF supplies only the molecular integrals.
- **`vqe_qiskit.py`**: uses the Qiskit stack. qiskit-nature builds the problem (`PySCFDriver`, `ActiveSpaceTransformer`, `JordanWignerMapper`, `UCCSD`, `HartreeFock`), and qiskit-algorithms runs the `VQE` with Qiskit's `StatevectorEstimator`.

Both scripts make the same modelling choices: problem definitions, qubit mapping, qubit ordering, ansatz, optimizer and random seed. Their results can therefore be compared directly.

## Results

| Problem | Qubits | Parameters | Exact energy | numpy VQE error | Qiskit VQE error | numpy time | Qiskit time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h2` | 4 | 3 | −1.13728383 Ha | 2.2e-15 | 1.8e-15 | 2 s | 5 s |
| `lih` | 10 | 24 | −7.88209660 Ha | 5.9e-10 | 2.9e-12 | 3 s | 87 s |
| `h2o` | 8 | 26 | −74.97045438 Ha | 3.3e-07 | 2.9e-07 | 2 s | 141 s |
| `tfim` | 6 | 84 | −7.29622981 J | 7.0e-05 | 7.1e-05 | 26 s | 279 s |
| `example_hamiltonian.txt` | 2 | 12 | −1.85727503 | 3.2e-12 | 3.4e-12 | 2 s | 6 s |

- Errors are |E_VQE − E_exact|. Every built-in problem must have an error below 1.6 mHa (chemical accuracy), or the script fails.
- Times are wall-clock times for one run on a single desktop machine, including imports and PySCF. They vary from run to run.
- The Qiskit version is slower because each energy evaluation goes through circuit parameter binding and the Estimator primitive. For `tfim` that costs about 11 ms per evaluation, against 1.4 ms in the numpy version.

<p>
  <img src="h2_curve_numpy.png" width="49%" alt="H2 dissociation curve from the numpy VQE: VQE points lie on the exact curve from 0.3 to 2.5 Å, while Hartree-Fock rises above it as the bond stretches">
  <img src="h2_curve_qiskit.png" width="49%" alt="H2 dissociation curve from the Qiskit VQE, identical to the numpy one">
</p>

On both curves, VQE follows the exact energy across the whole range (largest error about 4e-11 Ha). Hartree-Fock fails as the bond stretches because a single determinant cannot describe two separated hydrogen atoms.

## Run it

```
uv venv --python 3.13 .venv
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python vqe_numpy.py h2        # or: lih | h2o | tfim | h2-curve | path\to\hamiltonian.txt
.venv\Scripts\python vqe_qiskit.py h2
```

Each run prints the VQE energy, the exact energy and the error. `h2-curve` also writes `h2_curve_numpy.png` or `h2_curve_qiskit.png`.

## Problems

| Name | Definition | Ansatz |
|---|---|---|
| `h2` | H₂ at 0.74 Å, STO-3G basis, 2 electrons in 2 orbitals (the full space) | UCCSD starting from Hartree-Fock |
| `lih` | LiH at 1.6 Å, STO-3G, Li 1s core frozen, 2 electrons in 5 orbitals (full valence) | UCCSD starting from Hartree-Fock |
| `h2o` | H₂O, O–H 0.958 Å, angle 104.5°, STO-3G, 4 electrons in 4 orbitals | UCCSD starting from Hartree-Fock |
| `tfim` | H = −J Σ ZᵢZᵢ₊₁ − h Σ Xᵢ, N = 6, open boundaries, J = h = 1 (the critical point) | hardware-efficient |
| file | any Pauli-sum Hamiltonian (format below) | hardware-efficient |
| `h2-curve` | `h2` from 0.3 to 2.5 Å in steps of 0.1 Å | UCCSD starting from Hartree-Fock |

The molecule energies are exact *within the active space* (CASCI), not full-basis results. The active orbitals are the ones around the highest occupied orbital, with the orbitals below them frozen. This is the default in both PySCF's `CASCI` and qiskit-nature's `ActiveSpaceTransformer`, so both versions solve the same Hamiltonian. Each active space captures this much correlation energy below Hartree-Fock: 20.5 mHa for H₂, 20.2 mHa for LiH and 7.4 mHa for H₂O. All three are larger than the 1.6 mHa threshold, so Hartree-Fock alone would fail every check.

## Shared design

- **Mapping.** Jordan-Wigner, with spin orbitals in blocked order: alpha orbitals are qubits 0…n−1 and beta orbitals are n…2n−1. There is no qubit tapering.
- **Qubit order.** Qiskit's convention, where the rightmost character of a Pauli string is qubit 0.
- **UCCSD.** All spin-preserving single and double excitations, with one Trotter step. It starts from all-zero parameters, which is exactly the Hartree-Fock state. In the numpy version, each excitation's Jordan-Wigner terms commute with each other (the code asserts this), so exp(θ(T − T†)) is exactly a product of Pauli rotations.
- **Hardware-efficient ansatz.** Each layer is RY on every qubit, then RZ on every qubit, then a linear CNOT ladder. The number of layers equals the number of qubits. This matches Qiskit's `efficient_su2(n, reps=n, entanglement="linear")`. It starts from parameters drawn from N(0, 0.1²) with seed 7.
- **Optimizer.** `scipy.optimize.minimize(method="L-BFGS-B")` with finite-difference gradients. The Qiskit version passes the same function to `VQE` as its optimizer.

## Correctness checks (both scripts)

1. **VQE against exact diagonalization.** For built-in problems, the run fails if the error is 1.6 mHa or more. For a Hamiltonian read from a file, the error is only printed, because an arbitrary Hamiltonian may be beyond what this ansatz can represent.
2. **The Hamiltonian against PySCF.** For molecules, the exact energy of the qubit Hamiltonian must match PySCF's CASCI energy to within 1e-6 Ha. This catches mapping bugs that check 1 cannot: a wrong Hamiltonian still has a ground state that VQE can find.
3. **The exact reference uses the right electron count.** The full qubit Hamiltonian also contains states with other electron counts, and some have lower energy. UCCSD keeps the electron count fixed, so it can never reach them, and comparing against them would be wrong.

## Hamiltonian file format

One term per line: a real coefficient, then a Pauli string. The rightmost character is qubit 0. Text after `#` is a comment. Repeated strings are added together.

```
# 2-qubit H2 at 0.735 Å (parity mapping), electronic energy only
-1.052373245772859  II
 0.39793742484318045 IZ
```

## Notes

- **`tfim` hits the optimizer's evaluation limit.** Its 84 parameters cost 85 evaluations per finite-difference gradient. L-BFGS-B therefore stops at scipy's default limit of 15,000 function evaluations (about 170 iterations), not at convergence. The error is still about 20 times below the threshold. Both versions use the same default settings, so they stop at the same point.
- **Statevector only.** There is no shot noise, noise model or real hardware, so errors reflect only the ansatz and the optimizer.
- **Transpiled UCCSD.** The Qiskit version transpiles the UCCSD circuit once before running VQE. Without that, `StatevectorEstimator` re-synthesizes every `PauliEvolutionGate` on each energy evaluation, which made H₂O about 19× slower.
- **Qiskit 3.0.** qiskit-nature 0.8 is community-maintained and relies on circuit classes that Qiskit 2.1 deprecated and Qiskit 3.0 will remove. It pins `qiskit<3`.
- **h5py pin.** `h5py` is held below 3.16 because Windows Smart App Control blocks one of 3.16's compiled modules (`_npystrings`), and PySCF needs h5py to import.
