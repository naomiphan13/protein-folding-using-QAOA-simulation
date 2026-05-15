"""
compare_structures.py
---------------------
Compares a QAOA-predicted protein conformation against the experimentally
determined structure from the PDB using the Kabsch RMSD method.

Method (Option B)
-----------------
  1. Decode the QAOA bitstring into Cα positions on the tetrahedral lattice.
  2. Centre both the predicted and native structures at the origin.
  3. Find the optimal isotropic scale factor so the two clouds have the same
     root-mean-square spread (avoids penalising the lattice's fixed step size).
  4. Find the optimal rotation via SVD (Kabsch algorithm).
  5. Compute RMSD on the aligned structures.

Secondary metrics included
--------------------------
  - Per-residue distance deviation   — shows which parts of the chain are
                                       well-predicted and which are off.
  - dRMSD                            — distance-matrix RMSD; rotation-free,
                                       good sanity check alongside Kabsch RMSD.
  - Native contact recovery (F1)     — fraction of real contacts recovered,
                                       independent of coordinate-space errors.

Standalone usage
----------------
    python compare_structures.py \\
        --protein 1AB9 \\
        --chain   D \\
        --bitstring 11100100...

Integration usage (from main.py)
---------------------------------
    from compare_structures import StructureComparator
    comparator = StructureComparator.from_loader(loader)
    result     = comparator.compare(best_bitstring)
    comparator.print_report(result)
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tetrahedral lattice directions  (must match hamiltonian_builder.py)
# ---------------------------------------------------------------------------

DIRECTION_VECTORS: dict[int, np.ndarray] = {
    0: np.array([ 1.,  1.,  1.]),
    1: np.array([ 1., -1., -1.]),
    2: np.array([-1.,  1., -1.]),
    3: np.array([-1., -1.,  1.]),
}

# 2-bit code → direction index
_BITS_TO_DIR: dict[str, int] = {"11": 0, "10": 1, "01": 2, "00": 3}

# Default contact cutoffs
_PDB_CONTACT_CUTOFF_A  = 8.0   # Å  — standard Cα contact distance in PDB
_LATTICE_CONTACT_CUTOFF = 2.1  # lattice units — each step is √3 ≈ 1.73; two
                                # sites share a contact when distance ≤ √12 ≈ 3.46,
                                # but nearest-neighbour distance is exactly √3.
                                # We use 2.1 to catch only true nearest neighbours.


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ComparisonResult:
    """
    Everything computed by a single call to StructureComparator.compare().

    Attributes
    ----------
    protein_id        : PDB identifier (e.g. "1AB9").
    chain_id          : Chain used (e.g. "D").
    bitstring         : The QAOA bitstring that was decoded.
    n_residues        : Number of Cα atoms compared.
    rmsd_A            : Kabsch RMSD in Ångströms after scaling + rotation.
    drmsd_A           : Distance-matrix RMSD in Ångströms.
    scale_factor      : Isotropic scale applied to the lattice coordinates.
    per_residue_dev   : (N,) array of per-residue distances after alignment [Å].
    native_contacts   : Set of (i, j) pairs in contact in the PDB structure.
    predicted_contacts: Set of (i, j) pairs in contact in the prediction.
    precision         : Fraction of predicted contacts that are native.
    recall            : Fraction of native contacts that were recovered.
    f1_score          : Harmonic mean of precision and recall.
    pdb_coords        : (N, 3) native Cα coordinates [Å].
    lattice_coords    : (N, 3) raw lattice coordinates (unscaled).
    aligned_coords    : (N, 3) predicted coordinates after alignment [Å].
    rotation_matrix   : (3, 3) optimal rotation matrix R.
    """
    protein_id:         str
    chain_id:           str
    bitstring:          str
    n_residues:         int
    rmsd_A:             float
    drmsd_A:            float
    scale_factor:       float
    per_residue_dev:    np.ndarray
    native_contacts:    set
    predicted_contacts: set
    precision:          float
    recall:             float
    f1_score:           float
    pdb_coords:         np.ndarray
    lattice_coords:     np.ndarray
    aligned_coords:     np.ndarray
    rotation_matrix:    np.ndarray


# ---------------------------------------------------------------------------
# StructureComparator
# ---------------------------------------------------------------------------

class StructureComparator:
    """
    Compares QAOA-predicted conformations against a native PDB structure.

    Parameters
    ----------
    pdb_coords : (N, 3) ndarray
        Native Cα coordinates in Ångströms, in residue order.
    protein_id : str
        PDB identifier (used only for labelling output).
    chain_id : str
        Chain identifier (used only for labelling output).
    pdb_contact_cutoff : float
        Distance threshold in Å for declaring a native contact.

    Notes
    -----
    The number of residues N is inferred from ``pdb_coords``.  The bitstring
    passed to ``compare()`` must encode exactly N - 1 turns (i.e., have length
    2 * (N - 1) bits), matching the QAOA qubit encoding.
    """

    def __init__(
        self,
        pdb_coords:         np.ndarray,
        protein_id:         str = "UNKNOWN",
        chain_id:           str = "?",
        pdb_contact_cutoff: float = _PDB_CONTACT_CUTOFF_A,
    ) -> None:
        if pdb_coords.ndim != 2 or pdb_coords.shape[1] != 3:
            raise ValueError(
                f"pdb_coords must have shape (N, 3); got {pdb_coords.shape}."
            )
        self.pdb_coords         = pdb_coords.astype(float)
        self.protein_id         = protein_id.upper()
        self.chain_id           = chain_id
        self.pdb_contact_cutoff = pdb_contact_cutoff
        self.n_residues         = len(pdb_coords)

        # Pre-compute native contacts once — they never change
        self._native_contacts = self._get_contacts(
            self.pdb_coords, cutoff=self.pdb_contact_cutoff
        )
        logger.debug(
            f"Native contacts: {len(self._native_contacts)} pairs "
            f"(cutoff {self.pdb_contact_cutoff} Å)"
        )

    # -----------------------------------------------------------------------
    # Alternate constructors
    # -----------------------------------------------------------------------

    @classmethod
    def from_loader(cls, loader, **kwargs) -> "StructureComparator":
        """
        Build a StructureComparator directly from a ProteinLoader instance.

        Parameters
        ----------
        loader : ProteinLoader
            A loaded ProteinLoader (i.e. .load() has been called).
        **kwargs
            Forwarded to __init__ (e.g. ``pdb_contact_cutoff``).
        """
        return cls(
            pdb_coords = loader.coordinates,
            protein_id = loader.protein_id,
            chain_id   = loader.chain_id,
            **kwargs,
        )

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def compare(self, bitstring: str) -> ComparisonResult:
        """
        Decode ``bitstring``, align it to the native structure, and return
        a full ComparisonResult.

        Parameters
        ----------
        bitstring : str
            The QAOA measurement outcome, e.g. "11100110…".  Must have length
            2 * (n_residues - 1).

        Raises
        ------
        ValueError
            If the bitstring length is inconsistent with n_residues.
        """
        expected_len = 2 * (self.n_residues - 1)
        if len(bitstring) != expected_len:
            raise ValueError(
                f"Bitstring length {len(bitstring)} does not match "
                f"expected {expected_len} for {self.n_residues} residues "
                f"(2 × (N−1) = 2 × {self.n_residues - 1})."
            )

        # Step 1 — reconstruct lattice coordinates
        lattice_coords = self._bitstring_to_coords(bitstring)

        # Step 2 — Kabsch alignment (centres, scales, rotates)
        rmsd, aligned_coords, scale, R = self._kabsch_align(
            lattice_coords, self.pdb_coords
        )

        # Step 3 — secondary metrics
        drmsd          = self._drmsd(aligned_coords, self.pdb_coords)
        per_res_dev    = np.linalg.norm(aligned_coords - self.pdb_coords, axis=1)
        pred_contacts  = self._get_contacts(
            lattice_coords, cutoff=_LATTICE_CONTACT_CUTOFF
        )
        precision, recall, f1 = self._contact_scores(
            self._native_contacts, pred_contacts
        )

        return ComparisonResult(
            protein_id         = self.protein_id,
            chain_id           = self.chain_id,
            bitstring          = bitstring,
            n_residues         = self.n_residues,
            rmsd_A             = rmsd,
            drmsd_A            = drmsd,
            scale_factor       = scale,
            per_residue_dev    = per_res_dev,
            native_contacts    = self._native_contacts,
            predicted_contacts = pred_contacts,
            precision          = precision,
            recall             = recall,
            f1_score           = f1,
            pdb_coords         = self.pdb_coords,
            lattice_coords     = lattice_coords,
            aligned_coords     = aligned_coords,
            rotation_matrix    = R,
        )

    def print_report(self, result: ComparisonResult, show_per_residue: bool = True) -> None:
        """
        Print a human-readable comparison report to stdout.

        Parameters
        ----------
        result : ComparisonResult
        show_per_residue : bool
            If True, prints the per-residue deviation table.
        """
        bar  = "─" * 68
        dbar = "═" * 68

        print()
        print(dbar)
        print(f"  STRUCTURE COMPARISON — {result.protein_id}  chain {result.chain_id}")
        print(dbar)
        print(f"  Residues compared : {result.n_residues}")
        print(f"  Lattice scale     : {result.scale_factor:.4f} Å / lattice unit")
        print()
        print(f"  Kabsch RMSD       : {result.rmsd_A:.3f} Å")
        print(f"  dRMSD             : {result.drmsd_A:.3f} Å")
        print()
        print(f"  Native contacts   : {len(result.native_contacts)}")
        print(f"  Predicted contacts: {len(result.predicted_contacts)}")
        print(f"  Shared contacts   : {len(result.native_contacts & result.predicted_contacts)}")
        print(f"  Precision         : {result.precision:.3f}")
        print(f"  Recall            : {result.recall:.3f}")
        print(f"  F1 score          : {result.f1_score:.3f}")

        if show_per_residue and result.n_residues <= 50:
            print()
            print(bar)
            print("  PER-RESIDUE DEVIATION")
            print(bar)
            print(f"  {'Residue':>8}  {'Dev (Å)':>10}  {'Bar':}")
            print(f"  {'-------':>8}  {'-------':>10}")
            max_dev = max(result.per_residue_dev)
            for i, dev in enumerate(result.per_residue_dev):
                bar_len = int(30 * dev / max(max_dev, 1e-9))
                bar_str = "█" * bar_len
                flag    = "  ← worst" if dev == max_dev else ""
                print(f"  {i:>8}  {dev:>10.3f}  {bar_str}{flag}")

        print()
        print(dbar)
        quality = _rmsd_quality_label(result.rmsd_A)
        print(f"  Overall quality   : {quality}")
        print(dbar)
        print()

    # -----------------------------------------------------------------------
    # Core maths
    # -----------------------------------------------------------------------

    @staticmethod
    def _bitstring_to_coords(bitstring: str) -> np.ndarray:
        """
        Decode a QAOA bitstring into Cα lattice coordinates.

        The bitstring uses Qiskit's big-endian convention: the first two
        characters encode the *highest-index* turn, so we read turns in
        reverse order (from right to left in the bitstring).

        Returns an (N, 3) array starting at the origin.
        """
        n_qubits = len(bitstring)
        n_turns  = n_qubits // 2
        coords   = [np.zeros(3)]

        for t in range(n_turns):
            # Turn t occupies qubits 2t and 2t+1 (little-endian qubit indices).
            # In the big-endian bitstring those sit at positions:
            #   start = n_qubits - 2 - 2*t
            start    = n_qubits - 2 - 2 * t
            two_bits = bitstring[start: start + 2]
            direction = _BITS_TO_DIR.get(two_bits, 0)
            coords.append(coords[-1] + DIRECTION_VECTORS[direction])

        return np.array(coords)

    @staticmethod
    def _kabsch_align(
        P: np.ndarray,
        Q: np.ndarray,
    ) -> tuple[float, np.ndarray, float, np.ndarray]:
        """
        Align point cloud P onto Q using the Kabsch algorithm.

        Steps:
          1. Centre both clouds at the origin.
          2. Find the optimal isotropic scale s* = ||Q_c||_F / ||P_c||_F
             that minimises the scaled RMSD without distorting P's shape.
          3. Find the optimal rotation R via SVD of the cross-covariance
             matrix H = (s·P_c)ᵀ Q_c, handling reflections with the
             sign-determinant trick.
          4. Apply: P_aligned = s · P_c · Rᵀ + Q_mean
          5. Compute RMSD between P_aligned and Q.

        Parameters
        ----------
        P : (N, 3) predicted coordinates (lattice, arbitrary scale).
        Q : (N, 3) reference coordinates (PDB, Å).

        Returns
        -------
        rmsd    : float   — RMSD in the same units as Q (Å).
        P_out   : (N, 3)  — aligned predicted coordinates.
        scale   : float   — isotropic scale factor applied to P.
        R       : (3, 3)  — rotation matrix.
        """
        P_mean = P.mean(axis=0)
        Q_mean = Q.mean(axis=0)
        P_c    = P - P_mean
        Q_c    = Q - Q_mean

        # Optimal isotropic scale: match the Frobenius norms of the clouds
        norm_P = np.linalg.norm(P_c)
        norm_Q = np.linalg.norm(Q_c)
        scale  = norm_Q / norm_P if norm_P > 1e-12 else 1.0
        P_s    = P_c * scale

        # Kabsch rotation via SVD
        H          = P_s.T @ Q_c
        U, _, Vt   = np.linalg.svd(H)
        d          = np.linalg.det(Vt.T @ U.T)   # +1 or -1 (handles reflections)
        D          = np.diag([1.0, 1.0, d])
        R          = (Vt.T @ D @ U.T)

        P_aligned  = (P_s @ R.T) + Q_mean
        diffs      = P_aligned - Q
        rmsd       = float(np.sqrt(np.mean(np.sum(diffs ** 2, axis=1))))

        return rmsd, P_aligned, scale, R

    @staticmethod
    def _drmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
        """
        Compute the distance-matrix RMSD (dRMSD) between two coordinate sets.

        dRMSD = sqrt( mean_{i<j} (d_ij^a - d_ij^b)² )

        This metric is rotation- and translation-invariant and serves as a
        sanity check alongside the Kabsch RMSD.
        """
        n    = len(coords_a)
        sq   = 0.0
        cnt  = 0
        for i in range(n):
            for j in range(i + 1, n):
                d_a  = np.linalg.norm(coords_a[i] - coords_a[j])
                d_b  = np.linalg.norm(coords_b[i] - coords_b[j])
                sq  += (d_a - d_b) ** 2
                cnt += 1
        return float(np.sqrt(sq / cnt)) if cnt else 0.0

    @staticmethod
    def _get_contacts(
        coords: np.ndarray,
        cutoff: float,
    ) -> set[tuple[int, int]]:
        """
        Return all non-adjacent (i, j) residue pairs within ``cutoff`` distance.
        """
        contacts = set()
        n = len(coords)
        for i in range(n):
            for j in range(i + 2, n):
                if np.linalg.norm(coords[i] - coords[j]) <= cutoff:
                    contacts.add((i, j))
        return contacts

    @staticmethod
    def _contact_scores(
        native:    set[tuple[int, int]],
        predicted: set[tuple[int, int]],
    ) -> tuple[float, float, float]:
        """Return (precision, recall, F1) for contact set recovery."""
        shared    = len(native & predicted)
        precision = shared / len(predicted) if predicted else 0.0
        recall    = shared / len(native)    if native    else 0.0
        f1        = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
        return precision, recall, f1


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _rmsd_quality_label(rmsd: float) -> str:
    """Translate an RMSD value into a plain-language quality label."""
    if rmsd < 1.0:
        return f"{rmsd:.3f} Å  ✓  Excellent  (< 1 Å)"
    elif rmsd < 2.0:
        return f"{rmsd:.3f} Å  ✓  Good       (< 2 Å)"
    elif rmsd < 4.0:
        return f"{rmsd:.3f} Å  ~  Moderate   (2–4 Å)"
    elif rmsd < 8.0:
        return f"{rmsd:.3f} Å  ✗  Poor       (4–8 Å)"
    else:
        return f"{rmsd:.3f} Å  ✗  Very poor  (> 8 Å)"


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Compare a QAOA-predicted protein conformation to its native "
            "PDB structure using Kabsch RMSD alignment."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Compare the best bitstring from a QAOA run on 1AB9 chain D:
  python compare_structures.py --protein 1AB9 --chain D --bitstring 11100110...

  # Use a different Cα contact cutoff:
  python compare_structures.py --protein 2HHB --chain A --bitstring 01... --cutoff 7.5
        """,
    )
    p.add_argument("--protein",   required=True,  help="PDB identifier, e.g. 1AB9")
    p.add_argument("--chain",     required=True,  help="Chain ID, e.g. D")
    p.add_argument("--bitstring", required=True,  help="QAOA output bitstring")
    p.add_argument("--data-dir",  default="./data", help="Local PDB cache directory")
    p.add_argument(
        "--cutoff",
        type=float,
        default=_PDB_CONTACT_CUTOFF_A,
        help=f"Cα contact cutoff in Å (default: {_PDB_CONTACT_CUTOFF_A})",
    )
    p.add_argument(
        "--no-per-residue",
        action="store_true",
        help="Suppress the per-residue deviation table",
    )
    return p


def main() -> None:
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt = "%H:%M:%S",
        stream  = sys.stdout,
    )

    args = _build_arg_parser().parse_args()

    # Import here so the module is usable without BioPython if only doing maths
    from protein_loader import ProteinLoader

    logger.info(f"Loading {args.protein} chain {args.chain} …")
    loader = ProteinLoader(
        protein_id = args.protein,
        chain_id   = args.chain,
        data_dir   = args.data_dir,
    )
    loader.load()

    comparator = StructureComparator.from_loader(
        loader,
        pdb_contact_cutoff=args.cutoff,
    )

    logger.info("Running comparison …")
    result = comparator.compare(args.bitstring)
    comparator.print_report(result, show_per_residue=not args.no_per_residue)


if __name__ == "__main__":
    main()
