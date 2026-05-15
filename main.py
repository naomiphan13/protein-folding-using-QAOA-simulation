"""
main.py
-------
Entry point for the QAOA protein-structure prediction pipeline.

Run from the terminal with:
    python main.py

What the pipeline does
----------------------
  1. Download (or load from cache) the PDB structure for the target protein.
  2. Extract Cα coordinates and the amino-acid sequence for the chosen chain.
  3. Build a Miyazawa-Jernigan contact-energy matrix for the sequence.
  4. Assemble the full QAOA cost Hamiltonian from four physical penalty terms.
  5. Run multi-restart QAOA optimisation on a statevector simulator.
  6. Print a readable summary: per-restart progress, top predicted
     conformations, and overall timing.

Configuration
-------------
Adjust the constants under "Simulation settings" below to change the protein,
the QAOA depth, or the penalty weights.  For a quick smoke-test, set
QAOA_LAYERS = 1 and N_RESTARTS = 2.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Optional

import numpy as np

from compare_structures import StructureComparator
from hamiltonian_builder import HamiltonianBuilder
from protein_loader import ProteinLoader
from qaoa_solver import QAOAResult, QAOASolver, RestartResult


logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt = "%H:%M:%S",
    stream  = sys.stdout,
)
logger = logging.getLogger(__name__)

# Simulation settings  (edit these to change the experiment)

PROTEIN_ID = "1AB9"   # PDB identifier
CHAIN_ID   = "D"      # Chain to fold
DATA_DIR   = "./data" # Local cache for PDB files

# QAOA circuit depth.  Larger p → richer ansatz, but much slower to simulate.
# Use p = 1 or 2 for a quick test; the original paper used p = 200.
QAOA_LAYERS  = 20

# Number of random restarts for the classical COBYLA optimiser.
N_RESTARTS   = 5

# Maximum COBYLA function evaluations per restart.
MAX_ITER     = max(1000, 5 * QAOA_LAYERS)

# Fix the random seed for reproducibility; set to None for fresh random runs.
RANDOM_SEED: Optional[int] = 42

# Hamiltonian penalty / reward weights
KAPPA_BT = 10.0   # backtracking penalty
MU_OH    =  5.0   # geometry constraint (one direction per turn)
KAPPA_D  = 10.0   # lattice overlap penalty
KAPPA_I  =  1.0   # scale factor on pairwise interaction energies

# How many of the top-probability states to print
TOP_K = 10


# Miyazawa-Jernigan contact energy matrix

# Symmetric lookup table of pairwise contact energies in units of RT.
# Source: Miyazawa & Jernigan (1996), Table III (selected entries).
# Lower values = more energetically favourable contacts.
_MJ_TABLE: dict[frozenset, float] = {
    frozenset("CC"): -5.44,
    frozenset("CF"): -3.28,
    frozenset("CW"): -3.07,
    frozenset("CM"): -3.00,
    frozenset("CY"): -2.97,
    frozenset("IL"): -2.64,
    frozenset("IV"): -2.56,
    frozenset("LV"): -2.45,
    frozenset("WF"): -3.07,
    frozenset("YF"): -3.06,
    frozenset("HH"): -2.40,
    frozenset("FF"): -3.94,
    frozenset("MM"): -2.49,
    frozenset("LL"): -2.59,
    frozenset("VV"): -2.26,
    frozenset("II"): -2.72,
    frozenset("AA"): -1.74,
}
_MJ_DEFAULT = -1.0   # fallback energy for pairs not in the table


def build_mj_matrix(sequence: str) -> np.ndarray:
    """
    Return an (N, N) symmetric matrix of pairwise contact energies for
    ``sequence``.

    Non-adjacent residues (|i - j| < 2) are left at 0 because they are
    connected by covalent bonds and handled by the geometry constraints.

    Parameters
    ----------
    sequence : str
        One-letter amino-acid sequence of length N.

    Returns
    -------
    np.ndarray
        Shape (N, N), dtype float64.
    """
    n   = len(sequence)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 2, n):
            key       = frozenset({sequence[i], sequence[j]})
            e_ij      = _MJ_TABLE.get(key, _MJ_DEFAULT)
            mat[i, j] = e_ij
            mat[j, i] = e_ij
    return mat


def _bar(char: str = "─", width: int = 72) -> str:
    return char * width


def print_header(title: str) -> None:
    print()
    print(_bar("═"))
    print(f"  {title}")
    print(_bar("═"))


def print_section(title: str) -> None:
    print()
    print(_bar())
    print(f"  {title}")
    print(_bar())


def print_protein_summary(loader: ProteinLoader) -> None:
    print_section("PROTEIN SUMMARY")
    print(f"  ID        : {loader.protein_id}")
    print(f"  Chain     : {loader.chain_id}")
    print(f"  Residues  : {loader.num_residues}")
    print(f"  Sequence  : {loader.sequence}")
    print(f"  Cα shape  : {loader.coordinates.shape}")


def print_restart_table(restarts: list[RestartResult]) -> None:
    print_section("RESTART PROGRESS")
    header = f"  {'#':>4}  {'Energy':>14}  {'Converged':>10}  {'Evaluations':>12}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in restarts:
        print(
            f"  {r.restart_index:>4}  {r.energy:>14.6f}  "
            f"{'yes' if r.converged else 'no':>10}  {r.n_evaluations:>12}"
        )


def print_conformation_table(
    decoded:   list[dict],
    num_turns: int,
) -> None:
    print_section("TOP PREDICTED CONFORMATIONS")

    # Build column header
    col_w     = 8
    turn_hdr  = "  ".join(f"{'T'+str(t):^{col_w}}" for t in range(num_turns))
    header    = (
        f"  {'Bitstring':<{2*num_turns+3}}  {'Prob':>7}  {turn_hdr}  {'Valid':>6}"
    )
    print(header)
    print("  " + "─" * (len(header) - 2))

    for entry in decoded:
        dirs = "  ".join(
            f"{t['direction'][:4]:^{col_w}}" for t in entry["turns"]
        )
        tick = "✓" if entry["valid"] else "✗"
        print(
            f"  |{entry['bitstring']}>  "
            f"{entry['probability']:>7.4f}  "
            f"{dirs}  {tick:>6}"
        )


def print_final_summary(
    result:       QAOAResult,
    n_restarts:   int,
    elapsed:      float,
) -> None:
    print()
    print(_bar("═"))
    print(f"  Best energy  : {result.best_energy:.6f}")
    print(f"  Best restart : {result.best_restart} / {n_restarts}")
    print(f"  Total time   : {elapsed:.1f} s")
    print(_bar("═"))


def main() -> None:
    t_total = time.perf_counter()

    print_header("QAOA Protein-Folding Simulation")
    logger.info(
        f"Config — protein={PROTEIN_ID}, chain={CHAIN_ID}, "
        f"p={QAOA_LAYERS}, restarts={N_RESTARTS}, seed={RANDOM_SEED}"
    )

    # Step 1: Load protein
    logger.info("[1 / 4]  Loading protein structure …")
    loader = ProteinLoader(PROTEIN_ID, chain_id=CHAIN_ID, data_dir=DATA_DIR)
    loader.load()
    print_protein_summary(loader)

    sequence        = loader.sequence
    num_amino_acids = loader.num_residues

    # Step 2: Build MJ energy matrix
    logger.info("[2 / 4]  Building contact-energy matrix …")
    mj_matrix    = build_mj_matrix(sequence)
    n_nonzero    = int(np.count_nonzero(mj_matrix))
    min_e, max_e = float(mj_matrix.min()), float(mj_matrix.max())
    logger.info(
        f"  Matrix shape: {mj_matrix.shape},  "
        f"non-zero entries: {n_nonzero},  "
        f"energy range: [{min_e:.2f}, {max_e:.2f}]"
    )

    # Step 3: Assemble Hamiltonian
    logger.info("[3 / 4]  Assembling cost Hamiltonian …")
    t0      = time.perf_counter()
    builder = HamiltonianBuilder(
        num_amino_acids = num_amino_acids,
        kappa_bt        = KAPPA_BT,
        mu_oh           = MU_OH,
        kappa_d         = KAPPA_D,
        kappa_i         = KAPPA_I,
    )
    hamiltonian = builder.build(mj_matrix=mj_matrix)
    logger.info(f"  Hamiltonian ready in {time.perf_counter() - t0:.1f} s.")

    # Step 4: Run QAOA
    logger.info("[4 / 4]  Running QAOA optimisation …")
    t0     = time.perf_counter()
    solver = QAOASolver(
        hamiltonian = hamiltonian,
        p           = QAOA_LAYERS,
        n_restarts  = N_RESTARTS,
        max_iter    = MAX_ITER,
        seed        = RANDOM_SEED,
    )
    result = solver.run()
    logger.info(f"  QAOA completed in {time.perf_counter() - t0:.1f} s.")

    # ── Print QAOA results ──────────────────────────────────────────────────
    print_restart_table(result.all_restarts)

    decoded = solver.decode(result, top_k=TOP_K)
    print_conformation_table(decoded, num_turns=builder.num_turns)

    # ── Step 5: Compare best prediction against native structure ────────────
    logger.info("[5 / 5]  Comparing best prediction to native PDB structure …")
    best_bitstring = result.top_bitstrings[0][0]   # highest-probability state
    comparator     = StructureComparator.from_loader(loader)
    comparison     = comparator.compare(best_bitstring)
    comparator.print_report(comparison)

    print_final_summary(
        result     = result,
        n_restarts = N_RESTARTS,
        elapsed    = time.perf_counter() - t_total,
    )


if __name__ == "__main__":
    main()
