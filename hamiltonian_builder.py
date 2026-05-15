"""
hamiltonian_builder.py
----------------------
Constructs the QAOA cost Hamiltonian for protein folding on a tetrahedral
lattice, following the Babbush–Aspuru-Guzik HP-model formulation.

The cost Hamiltonian is composed of four penalty/reward terms:

    H_total = κ_bt · H_back
            + μ_oh · H_geom
            + κ_d  · H_overlap
            + κ_i  · H_interact

where:
    H_back      — penalises consecutive turns sharing the same direction
                  (i.e., a 180° U-turn that backtracks on itself)
    H_geom      — enforces that each turn takes exactly one of the four
                  allowed tetrahedral directions
    H_overlap   — penalises two residues occupying the same lattice site
    H_interact  — rewards energetically favourable pairwise contacts
                  (weighted by the Miyazawa-Jernigan energy matrix)

Encoding
--------
Each "turn" between two adjacent residues is encoded by two qubits:
  qubit 2t  and qubit 2t+1  → one of four directions (d = 0 … 3)

This gives num_qubits = 2 * (num_residues - 1) total qubits.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from qiskit.quantum_info import SparsePauliOp

logger = logging.getLogger(__name__)

# Lattice constants

# Four tetrahedral directions encoded as (Δx, Δy, Δz) displacement components.
# Each component is the cumulative sum of ±1 contributions from qubit pairs.
DIRECTION_VECTORS: dict[int, np.ndarray] = {
    0: np.array([ 1,  1,  1]),
    1: np.array([ 1, -1, -1]),
    2: np.array([-1,  1, -1]),
    3: np.array([-1, -1,  1]),
}


class HamiltonianBuilder:
    """
    Assembles the full QAOA cost Hamiltonian for a protein of N residues.

    Parameters
    ----------
    num_amino_acids : int
        Number of residues in the chain.  Must be ≥ 2.
    kappa_bt : float
        Penalty weight for backtracking (H_back).
    mu_oh : float
        Penalty weight for geometry violations (H_geom).
    kappa_d : float
        Penalty weight for lattice site overlaps (H_overlap).
    kappa_i : float
        Scale factor applied to pairwise interaction energies (H_interact).
    """

    def __init__(
        self,
        num_amino_acids: int,
        kappa_bt: float = 10.0,
        mu_oh:    float =  5.0,
        kappa_d:  float = 10.0,
        kappa_i:  float =  1.0,
    ) -> None:
        if num_amino_acids < 2:
            raise ValueError(
                f"Need at least 2 residues; got {num_amino_acids}."
            )

        self.num_amino_acids = num_amino_acids
        self.num_turns       = num_amino_acids - 1
        self.num_qubits      = 2 * self.num_turns

        self.kappa_bt = kappa_bt
        self.mu_oh    = mu_oh
        self.kappa_d  = kappa_d
        self.kappa_i  = kappa_i

        # Pre-built identity and zero operators reused throughout construction.
        self._I    = SparsePauliOp("I" * self.num_qubits)
        self._zero = SparsePauliOp.from_list([("I" * self.num_qubits, 0.0)])


    # Public interface
    def build(self, mj_matrix: Optional[np.ndarray] = None) -> SparsePauliOp:
        """
        Assemble and return the full cost Hamiltonian.

        Parameters
        ----------
        mj_matrix : (N, N) ndarray or None
            Pairwise contact energies indexed by residue.  If ``None``, the
            interaction term H_interact is omitted — useful for smoke-testing
            the constraint terms in isolation.

        Returns
        -------
        SparsePauliOp
            The combined Hamiltonian ready for use with a QAOA circuit.
        """
        logger.info("  Building H_back   (backtracking penalty) …")
        H_back = self._h_back()

        logger.info("  Building H_geom   (geometry constraint) …")
        H_geom = self._h_geom()

        logger.info("  Building H_overlap (lattice overlap penalty) …")
        H_overlap = self._h_overlap()

        if mj_matrix is not None:
            logger.info("  Building H_interact (pairwise contact energies) …")
            H_interact = self._h_interact(mj_matrix)
            H_total = (
                  self.kappa_bt * H_back
                + self.mu_oh    * H_geom
                + self.kappa_d  * H_overlap
                + self.kappa_i  * H_interact
            ).simplify()
        else:
            logger.warning("  No MJ matrix supplied — skipping H_interact.")
            H_total = (
                  self.kappa_bt * H_back
                + self.mu_oh    * H_geom
                + self.kappa_d  * H_overlap
            ).simplify()

        logger.info(
            f"  Hamiltonian assembled: {H_total.num_qubits} qubits, "
            f"{len(H_total.paulis)} Pauli terms."
        )
        return H_total

    # Individual Hamiltonian terms
    def _h_back(self) -> SparsePauliOp:
        """
        Penalise U-turns: consecutive turns that pick the same direction.

            H_back = Σ_{t=0}^{T-2}  Σ_{d=0}^{3}  P(t, d) · P(t+1, d)
        """
        Hc = self._zero
        for t in range(self.num_turns - 1):
            for d in range(4):
                proj_t   = self._build_turn_projector(t,     d)
                proj_t1  = self._build_turn_projector(t + 1, d)
                Hc = (Hc + proj_t @ proj_t1).simplify()
        return Hc

    def _h_geom(self) -> SparsePauliOp:
        """
        Enforce that each turn takes exactly one of the four directions.

            H_geom = Σ_t  (I - Σ_d P(t, d))²
        """
        Hg = self._zero
        for t in range(self.num_turns):
            sum_proj  = sum(
                self._build_turn_projector(t, d) for d in range(4)
            ).simplify()
            deviation = (self._I - sum_proj).simplify()
            Hg = (Hg + deviation @ deviation).simplify()
        return Hg

    def _h_overlap(self) -> SparsePauliOp:
        """
        Penalise pairs of non-adjacent residues occupying the same site.

            H_overlap = Σ_{i < j-1}  P_overlap(i, j)
        """
        Hd   = self._zero
        pairs = [
            (i, j)
            for i in range(self.num_amino_acids)
            for j in range(i + 2, self.num_amino_acids)
        ]
        total = len(pairs)

        for idx, (i, j) in enumerate(pairs):
            Hd = (Hd + self._build_overlap_projector(i, j)).simplify()
            if (idx + 1) % max(1, total // 5) == 0:
                logger.debug(f"    H_overlap: {idx+1}/{total} pairs done")

        return Hd

    def _h_interact(self, mj_matrix: np.ndarray) -> SparsePauliOp:
        """
        Reward energetically favourable nearest-neighbour contacts.

            H_interact = Σ_{i < j-1}  e_ij  Σ_{d*}  P_contact(i, j, d*)
        """
        Hi = self._zero
        for i in range(self.num_amino_acids):
            for j in range(i + 2, self.num_amino_acids):
                e_ij = float(mj_matrix[i][j])
                if e_ij == 0.0:
                    continue
                for d_star in range(4):
                    proj = self._build_contact_projector(i, j, d_star)
                    Hi   = (Hi + e_ij * proj).simplify()
        return Hi

    # Low-level projector building blocks
    def _z_on(self, qubit: int) -> SparsePauliOp:
        """
        Return a single-qubit Z operator acting on ``qubit``.

        Qiskit uses little-endian ordering for Pauli strings, so qubit 0 maps
        to the rightmost character.
        """
        pauli       = ["I"] * self.num_qubits
        pauli[self.num_qubits - 1 - qubit] = "Z"
        return SparsePauliOp("".join(pauli))

    def _build_turn_projector(self, turn: int, direction: int) -> SparsePauliOp:
        """
        Projector onto the two-qubit state that encodes ``direction`` at ``turn``.

        Qubits q0 = 2*turn and q1 = 2*turn+1 store the two binary digits of
        direction d:  d0 = (d >> 1) & 1,  d1 = d & 1.

        The projector is built as:
            P = (I + s0·Z_{q0}) / 2  ⊗  (I + s1·Z_{q1}) / 2
        where s_k = +1 if the k-th digit is 1, else -1.
        """
        q0 = 2 * turn
        q1 = 2 * turn + 1
        d0 = (direction >> 1) & 1
        d1 = (direction     ) & 1
        s0 = 1 if d0 else -1
        s1 = 1 if d1 else -1

        factor0 = (self._I + s0 * self._z_on(q0))
        factor1 = (self._I + s1 * self._z_on(q1))
        return (0.25 * (factor0 @ factor1)).simplify()

    def _projector_onto_sum(
        self,
        ops:    list[SparsePauliOp],
        target: int,
    ) -> SparsePauliOp:
        """
        Build a projector onto the subspace where the sum of the eigenvalues
        of ``ops`` (each ±1) equals ``target``.

        This uses dynamic programming over partial sums, accumulating the
        joint projector P_{sum=s} for each reachable partial sum s.

        Parameters
        ----------
        ops : list of SparsePauliOp
            Commuting operators with eigenvalues ±1.
        target : int
            Desired eigenvalue sum.
        """
        # dp maps: partial_sum -> projector onto states with that partial sum
        dp: dict[int, SparsePauliOp] = {0: self._I}

        for op in ops:
            P_plus  = ((self._I + op) * 0.5).simplify()   # eigenvalue +1
            P_minus = ((self._I - op) * 0.5).simplify()   # eigenvalue -1
            new_dp: dict[int, SparsePauliOp] = {}

            for s, P_s in dp.items():
                for delta, P_dir in [(+1, P_plus), (-1, P_minus)]:
                    key  = s + delta
                    term = (P_s @ P_dir).simplify()
                    if key in new_dp:
                        new_dp[key] = (new_dp[key] + term).simplify()
                    else:
                        new_dp[key] = term
            dp = new_dp

        return dp.get(target, self._zero)

    def _displacement_ops(
        self, i: int, j: int
    ) -> tuple[list[SparsePauliOp], list[SparsePauliOp], list[SparsePauliOp]]:
        """
        Return the (Zx, Zy, Zz) operator lists that encode the three components
        of the displacement vector from residue i to residue j.

        On the tetrahedral lattice:
          Δx encodes via Z_{2t}
          Δy encodes via Z_{2t+1}
          Δz encodes via Z_{2t} ⊗ Z_{2t+1}
        """
        Zx = [self._z_on(2 * t)     for t in range(i, j)]
        Zy = [self._z_on(2 * t + 1) for t in range(i, j)]
        Zz = [
            (self._z_on(2 * t) @ self._z_on(2 * t + 1)).simplify()
            for t in range(i, j)
        ]
        return Zx, Zy, Zz

    def _build_contact_projector(
        self, i: int, j: int, d_star: int
    ) -> SparsePauliOp:
        """
        Projector for residues i and j being in contact along direction ``d_star``.

        Factored as P_x · P_y · P_z using the commuting displacement operators.
        """
        vx, vy, vz = DIRECTION_VECTORS[d_star]
        Zx, Zy, Zz = self._displacement_ops(i, j)

        Px = self._projector_onto_sum(Zx, int(vx))
        Py = self._projector_onto_sum(Zy, int(vy))
        Pz = self._projector_onto_sum(Zz, int(vz))

        return (Px @ Py @ Pz).simplify()

    def _build_overlap_projector(self, i: int, j: int) -> SparsePauliOp:
        """
        Projector for residues i and j occupying the same lattice site (Δr = 0).
        """
        Zx, Zy, Zz = self._displacement_ops(i, j)

        Px = self._projector_onto_sum(Zx, 0)
        Py = self._projector_onto_sum(Zy, 0)
        Pz = self._projector_onto_sum(Zz, 0)

        return (Px @ Py @ Pz).simplify()
