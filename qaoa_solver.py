"""
qaoa_solver.py
--------------
Builds the QAOA variational circuit and runs a multi-restart classical
optimisation to find the minimum-energy configuration of the cost Hamiltonian.

Architecture
------------
The QAOA ansatz consists of p alternating layers:
  1. Hadamard initialisation — puts all qubits into a uniform superposition.
  2. Cost unitary   U_C(γ_ℓ) — applies exp(-iγ·H) for each Pauli term in H.
  3. Mixer unitary  U_M(β_ℓ) — applies Rx(2β) to every qubit.

Optimisation uses COBYLA over the 2p parameters [γ_0…γ_{p-1}, β_0…β_{p-1}].
Multiple random restarts help escape poor local minima.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from qiskit.circuit import QuantumCircuit, ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.optimize import minimize, OptimizeResult

logger = logging.getLogger(__name__)

# Direction decoding table

DIRECTION_MAP: dict[str, str] = {
    "11": "d0 (+x+y+z)",
    "10": "d1 (+x-y-z)",
    "01": "d2 (-x+y-z)",
    "00": "d3 (-x-y+z)",
}


@dataclass
class RestartResult:
    """Outcome from a single classical optimisation restart."""
    restart_index: int
    energy:        float
    parameters:    np.ndarray
    converged:     bool
    n_evaluations: int


@dataclass
class QAOAResult:
    """Aggregated results from all restarts."""
    best_energy:     float
    best_parameters: np.ndarray
    best_restart:    int
    all_restarts:    list[RestartResult] = field(default_factory=list)
    # (bitstring, probability) pairs sorted by probability descending
    top_bitstrings:  list[tuple[str, float]] = field(default_factory=list)


class QAOASolver:
    """
    Builds and optimises a QAOA circuit for a given cost Hamiltonian.

    Parameters
    ----------
    hamiltonian : SparsePauliOp
        The cost Hamiltonian to minimise.
    p : int
        Number of QAOA layers (circuit depth).  Larger p → more expressive
        ansatz, but also slower to simulate and harder to optimise.
    n_restarts : int
        Number of random initial-parameter restarts.  More restarts reduce
        the chance of getting stuck in a poor local minimum.
    max_iter : int
        Maximum COBYLA function evaluations per restart.
    seed : int or None
        Random seed for reproducibility.  Pass ``None`` for non-deterministic
        behaviour.
    """

    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        p:           int           = 20,
        n_restarts:  int           = 5,
        max_iter:    int           = 500,
        seed:        Optional[int] = None,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.p           = p
        self.n_restarts  = n_restarts
        self.max_iter    = max_iter
        self.num_qubits  = hamiltonian.num_qubits
        self.rng         = np.random.default_rng(seed)

        # Populated by _build_circuit() during run()
        self._circuit: Optional[QuantumCircuit]   = None
        self._gammas:  Optional[ParameterVector]  = None
        self._betas:   Optional[ParameterVector]  = None


    def run(self) -> QAOAResult:
        """
        Build the circuit and run multi-restart QAOA optimisation.

        Logs per-restart progress to INFO level, and debug details about the
        circuit structure.

        Returns
        -------
        QAOAResult
            Contains the best parameters found, the energy achieved, per-
            restart details, and the top-probability measurement outcomes.
        """
        logger.info(
            f"Building QAOA circuit  (p={self.p}, qubits={self.num_qubits}) …"
        )
        self._circuit, self._gammas, self._betas = self._build_circuit()
        logger.info(
            f"  Circuit depth: {self._circuit.depth()},  "
            f"  parameters: {self._circuit.num_parameters}"
        )

        best_energy  = np.inf
        best_params: Optional[np.ndarray] = None
        best_restart = -1
        all_restarts: list[RestartResult] = []

        for i in range(self.n_restarts):
            logger.info(f"  Restart {i + 1}/{self.n_restarts} …")
            x0         = self.rng.uniform(0.0, 2 * np.pi, size=2 * self.p)
            opt_result = self._optimise(x0)

            restart = RestartResult(
                restart_index = i + 1,
                energy        = float(opt_result.fun),
                parameters    = opt_result.x,
                converged     = bool(opt_result.success),
                n_evaluations = int(opt_result.get("nfev", -1)),
            )
            all_restarts.append(restart)

            status = "converged" if restart.converged else "not converged"
            logger.info(
                f"    → energy = {restart.energy:.6f}  ({status})"
            )

            if restart.energy < best_energy:
                best_energy  = restart.energy
                best_params  = restart.parameters
                best_restart = i + 1

        logger.info(
            f"Best energy: {best_energy:.6f}  (restart {best_restart})"
        )

        top_bitstrings = self._sample_top_states(best_params)  # type: ignore[arg-type]
        return QAOAResult(
            best_energy     = best_energy,
            best_parameters = best_params,  # type: ignore[arg-type]
            best_restart    = best_restart,
            all_restarts    = all_restarts,
            top_bitstrings  = top_bitstrings,
        )

    def decode(self, result: QAOAResult, top_k: int = 10) -> list[dict]:
        """
        Translate the top measurement outcomes into human-readable conformations.

        Each returned entry is a dict with keys:
          - ``bitstring``  : the full qubit measurement string
          - ``probability``: probability of measuring this state
          - ``turns``      : list of per-turn dicts (turn index, 2-bit code, direction label)
          - ``valid``      : True if no consecutive turns share the same direction

        Parameters
        ----------
        result : QAOAResult
        top_k  : int
            How many of the highest-probability states to decode.
        """
        num_turns = self.num_qubits // 2
        decoded: list[dict] = []

        for bitstring, prob in result.top_bitstrings[:top_k]:
            turns = []
            for t in range(num_turns):
                # In Qiskit's big-endian bitstring, the first (leftmost) bits
                # correspond to the highest-index qubits.
                start    = self.num_qubits - 2 - 2 * t
                two_bits = bitstring[start: start + 2]
                turns.append({
                    "turn":      t,
                    "bits":      two_bits,
                    "direction": DIRECTION_MAP.get(two_bits, "??"),
                })

            # A valid conformation has no two consecutive turns with the same
            # direction (no backtracking on the tetrahedral lattice).
            valid = all(
                turns[t]["bits"] != turns[t + 1]["bits"]
                for t in range(num_turns - 1)
            )
            decoded.append({
                "bitstring":   bitstring,
                "probability": prob,
                "turns":       turns,
                "valid":       valid,
            })

        return decoded

    def _build_circuit(
        self,
    ) -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
        """
        Construct the parameterised QAOA ansatz circuit.

        Layout per layer ℓ:
          U_C(γ_ℓ): for each Pauli term h = c · P in H,
                    apply exp(-iγ·c·P) via a CX-ladder + Rz gate.
          U_M(β_ℓ): Rx(2β_ℓ) on every qubit.
        """
        n      = self.num_qubits
        gammas = ParameterVector("γ", self.p)
        betas  = ParameterVector("β", self.p)

        qc = QuantumCircuit(n)
        qc.h(range(n))

        for layer in range(self.p):
            # Cost unitary
            for pauli, coeff in zip(self.hamiltonian.paulis, self.hamiltonian.coeffs):
                pauli_str = pauli.to_label()
                angle     = 2 * gammas[layer] * float(np.real(coeff))

                # Collect the qubit indices where this Pauli acts as Z.
                # Qiskit Pauli strings are big-endian: index 0 in the string
                # is the highest-index qubit.
                z_qubits = [
                    n - 1 - idx
                    for idx, char in enumerate(pauli_str)
                    if char == "Z"
                ]
                if not z_qubits:
                    continue  # global phase — skip

                if len(z_qubits) == 1:
                    qc.rz(angle, z_qubits[0])
                else:
                    # Parity chain: CX cascade → Rz on last qubit → CX reversed
                    for k in range(len(z_qubits) - 1):
                        qc.cx(z_qubits[k], z_qubits[k + 1])
                    qc.rz(angle, z_qubits[-1])
                    for k in reversed(range(len(z_qubits) - 1)):
                        qc.cx(z_qubits[k], z_qubits[k + 1])

            qc.barrier()

            # Mixer unitary
            for qubit in range(n):
                qc.rx(2 * betas[layer], qubit)

            qc.barrier()

        return qc, gammas, betas

    # Optimisation helpers

    def _cost_function(self, params: np.ndarray) -> float:
        """
        Evaluate ⟨ψ(γ, β) | H | ψ(γ, β)⟩ for a flat parameter vector.

        The parameter vector is arranged as:
            [γ_0, γ_1, …, γ_{p-1},  β_0, β_1, …, β_{p-1}]
        """
        gamma_vals = params[: self.p]
        beta_vals  = params[self.p :]

        param_dict = {self._gammas[i]: gamma_vals[i] for i in range(self.p)}
        param_dict.update(
            {self._betas[i]: beta_vals[i] for i in range(self.p)}
        )

        bound_qc = self._circuit.assign_parameters(param_dict)  # type: ignore[union-attr]
        sv       = Statevector(bound_qc)
        return float(sv.expectation_value(self.hamiltonian).real)

    def _optimise(self, x0: np.ndarray) -> OptimizeResult:
        """
        Run a single COBYLA minimisation from the initial point ``x0``.

        COBYLA is derivative-free, which suits the noisy landscape of
        quantum circuits simulated classically.
        """
        min_required = 2 * self.p + 2          # COBYLA's hard lower bound
        safe_maxiter = max(self.max_iter, min_required)
        if safe_maxiter > self.max_iter:
            logger.debug(
                f"max_iter={self.max_iter} is below COBYLA's minimum "
                f"({min_required} for p={self.p}); raised to {safe_maxiter}."
            )
        return minimize(
            fun     = self._cost_function,
            x0      = x0,
            method  = "COBYLA",
            options = {"maxiter": safe_maxiter, "rhobeg": 0.5},
        )

    def _sample_top_states(
        self,
        params: np.ndarray,
        top_k:  int = 10,
    ) -> list[tuple[str, float]]:
        """
        Return the ``top_k`` measurement outcomes sorted by probability.

        Uses the statevector computed from the best parameters found.
        """
        gamma_vals = params[: self.p]
        beta_vals  = params[self.p :]
        param_dict = {self._gammas[i]: gamma_vals[i] for i in range(self.p)}
        param_dict.update(
            {self._betas[i]: beta_vals[i] for i in range(self.p)}
        )

        bound_qc = self._circuit.assign_parameters(param_dict)  # type: ignore[union-attr]
        sv       = Statevector(bound_qc)
        probs    = sv.probabilities_dict()
        return sorted(probs.items(), key=lambda x: -x[1])[:top_k]
