"""
protein_loader.py
-----------------
Handles downloading and parsing PDB files from the RCSB Protein Data Bank.

Typical usage
-------------
    loader = ProteinLoader("1AB9", chain_id="D", data_dir="./data")
    loader.load()

    coords   = loader.coordinates   # (N, 3) numpy array of Cα positions
    sequence = loader.sequence      # one-letter string of length N
"""

from __future__ import annotations

import logging
import os
import urllib.request
from typing import Optional

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import PPBuilder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Standard three-to-one letter amino acid code mapping.
# Used as a fallback when BioPython's PPBuilder cannot build a peptide chain.
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# URL template for downloading PDB files from the RCSB.
RCSB_URL_TEMPLATE = "https://files.rcsb.org/download/{protein_id}.pdb"


# ---------------------------------------------------------------------------
# ProteinLoader
# ---------------------------------------------------------------------------

class ProteinLoader:
    """
    Downloads and parses a PDB structure, exposing the Cα backbone coordinates
    and the amino-acid sequence for a specific chain.

    The PDB file is cached locally so repeated runs don't hit the network.

    Parameters
    ----------
    protein_id : str
        Four-character PDB identifier (e.g. "1AB9").  Case-insensitive.
    chain_id : str
        Single-letter chain identifier within the structure (e.g. "D").
    data_dir : str
        Local directory where PDB files are stored.  Created if it doesn't
        exist yet.
    """

    def __init__(
        self,
        protein_id: str,
        chain_id: str = "A",
        data_dir: str = "./data",
    ) -> None:
        self.protein_id = protein_id.upper()
        self.chain_id   = chain_id
        self.data_dir   = data_dir

        # Set after .load() is called
        self._structure          = None
        self._coordinates: Optional[np.ndarray] = None
        self._sequence:    Optional[str]         = None

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def load(self) -> None:
        """
        Download (if needed) and parse the PDB file.

        After this call, ``coordinates`` and ``sequence`` are available.

        Raises
        ------
        RuntimeError
            If the PDB file cannot be downloaded.
        ValueError
            If the requested chain is not present, or no Cα atoms are found.
        """
        pdb_path = self._local_pdb_path()

        if not os.path.exists(pdb_path):
            logger.info(f"Downloading {self.protein_id} from RCSB …")
            self._download_pdb(pdb_path)
        else:
            logger.info(f"Found cached PDB file: {pdb_path}")

        logger.info("Parsing structure …")
        parser = PDBParser(QUIET=True)
        self._structure   = parser.get_structure(self.protein_id, pdb_path)
        self._coordinates = self._extract_ca_coords()
        self._sequence    = self._extract_sequence()

        logger.info(
            f"Loaded {self.num_residues} residues from "
            f"{self.protein_id} chain '{self.chain_id}'."
        )

    @property
    def coordinates(self) -> np.ndarray:
        """(N, 3) array of Cα coordinates in Ångströms."""
        self._assert_loaded()
        return self._coordinates  # type: ignore[return-value]

    @property
    def sequence(self) -> str:
        """One-letter amino-acid sequence."""
        self._assert_loaded()
        return self._sequence  # type: ignore[return-value]

    @property
    def num_residues(self) -> int:
        """Number of residues in the loaded chain."""
        return len(self.sequence)

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _local_pdb_path(self) -> str:
        os.makedirs(self.data_dir, exist_ok=True)
        return os.path.join(self.data_dir, f"{self.protein_id}.pdb")

    def _download_pdb(self, save_path: str) -> None:
        url = RCSB_URL_TEMPLATE.format(protein_id=self.protein_id)
        try:
            urllib.request.urlretrieve(url, save_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download {url}: {exc}"
            ) from exc

    def _extract_ca_coords(self) -> np.ndarray:
        """Return an (N, 3) array of Cα positions for the target chain."""
        model = self._structure[0]  # type: ignore[index]

        available = [c.id for c in model]
        if self.chain_id not in available:
            raise ValueError(
                f"Chain '{self.chain_id}' not found in {self.protein_id}.  "
                f"Available chains: {available}"
            )

        coords = [
            residue["CA"].coord
            for residue in model[self.chain_id]
            if "CA" in residue
        ]
        if not coords:
            raise ValueError(
                f"No Cα atoms found in chain '{self.chain_id}' "
                f"of {self.protein_id}."
            )
        return np.array(coords)

    def _extract_sequence(self) -> str:
        """
        Return the one-letter sequence via PPBuilder, with a manual fallback.

        PPBuilder can fail on non-standard residues or chain breaks; in that
        case we map each residue name individually using THREE_TO_ONE.
        """
        ppb = PPBuilder()
        model = self._structure[0]  # type: ignore[index]

        for chain in model:
            if chain.id == self.chain_id:
                peptides = ppb.build_peptides(chain)
                if peptides:
                    return str(peptides[0].get_sequence())

        # Fallback path — less accurate but always works
        logger.warning(
            "PPBuilder returned no peptides — using residue-by-residue mapping."
        )
        seq = ""
        for residue in model[self.chain_id]:
            resname = residue.get_resname().strip()
            seq += THREE_TO_ONE.get(resname, "X")
        return seq

    def _assert_loaded(self) -> None:
        if self._structure is None:
            raise RuntimeError(
                "Protein data is not loaded yet.  Call .load() first."
            )
