# Protein Folding using QAOA Simulation

A simulation of quantum protein structure prediction using the Quantum Approximate Optimization Algorithm (QAOA) on a tetrahedral lattice. This project implements the framework described in:

> **A Quantum Framework for Protein Binding-Site Structure Prediction on Utility-Level Quantum Processors**

---

## Overview

This project encodes protein backbone conformations as quantum bitstrings on a tetrahedral lattice and uses QAOA to minimize a physically motivated cost Hamiltonian. The lowest-energy bitstrings are decoded into 3D coordinates and compared to native PDB crystal structures via Kabsch RMSD alignment.

**Pipeline:**
1. Load a protein structure from the RCSB Protein Data Bank (PDB)
2. Extract Cα coordinates and amino acid sequence
3. Build the cost Hamiltonian from four physical constraint terms
4. Run QAOA with multi-restart COBYLA optimization
5. Decode top bitstrings and compare to the native structure

---

## Qubit Encoding

Each inter-residue turn (bond direction) is encoded by **2 qubits**, selecting one of four tetrahedral lattice directions:

| Value (2-bit) | Direction Vector |
|:---:|:---:|
| `11` | `[+1, +1, +1]` |
| `10` | `[+1, −1, −1]` |
| `01` | `[−1, +1, −1]` |
| `00` | `[−1, −1, +1]` |

For a protein of N residues, there are N − 1 turns, requiring **2(N − 1) qubits** total.

---

## Hamiltonian Cost Function

The total cost Hamiltonian is a weighted sum of four terms encoding physical constraints and energetics:

$$H_{\text{total}} = \kappa_{\text{bt}} \cdot H_{\text{back}} + \mu_{\text{oh}} \cdot H_{\text{geom}} + \kappa_d \cdot H_{\text{overlap}} + \kappa_i \cdot H_{\text{interact}}$$

### 1. Backtracking Penalty — $H_{\text{back}}$

Penalizes consecutive turns that share the same direction (i.e., a 180° U-turn on the lattice):

$$H_{\text{back}} = \sum_{t=0}^{T-2} \sum_{d=0}^{3} P(t, d) \cdot P(t+1, d)$$

where $P(t, d)$ is the projector onto turn $t$ having direction $d$, and $T = N - 1$ is the number of turns. Default weight: $\kappa_{\text{bt}} = 10$.

### 2. Geometry Constraint — $H_{\text{geom}}$

Enforces that each turn selects **exactly one** of the four valid tetrahedral directions (penalizes superpositions and invalid qubit states):

$$H_{\text{geom}} = \sum_{t=0}^{T-1} \left( I - \sum_{d=0}^{3} P(t, d) \right)^2$$

Default weight: $\mu_{\text{oh}} = 5$.

### 3. Lattice Overlap Penalty — $H_{\text{overlap}}$

Penalizes non-adjacent residues $i$ and $j$ (with $j > i + 1$) that occupy the same lattice site, encoding steric exclusion:

$$H_{\text{overlap}} = \sum_{i < j-1} P_{\text{overlap}}(i, j)$$

where $P_{\text{overlap}}(i, j)$ is a projector detecting when the sum of displacement vectors from residue $i$ to $j$ equals zero. Default weight: $\kappa_d = 10$.

### 4. Pairwise Contact Energies — $H_{\text{interact}}$

Rewards energetically favorable residue contacts using the **Miyazawa-Jernigan (MJ) statistical potential** [1]:

$$H_{\text{interact}} = \sum_{i < j-1} e_{ij} \sum_{d^{\ast}} P_{\text{contact}}(i, j, d^{\ast})$$

where $e_{ij}$ is the MJ contact energy for the amino acid pair $(i, j)$, and the inner sum is over displacement configurations $d^*$ corresponding to lattice-adjacent (but non-bonded) positions. Default weight: $\kappa_i = 1$.

### Default Penalty Weights

| Parameter | Symbol | Default Value |
|:---|:---:|:---:|
| Backtracking penalty | $\kappa_{\text{bt}}$ | 10.0 |
| Geometry constraint | $\mu_{\text{oh}}$ | 5.0 |
| Overlap penalty | $\kappa_d$ | 10.0 |
| Contact energy | $\kappa_i$ | 1.0 |

---

## QAOA Circuit

The QAOA ansatz applies $p$ alternating layers of:

- **Cost unitary:** $U_C(\gamma) = e^{-i\gamma H_{\text{total}}}$, implemented as parity chains of CX gates followed by $R_z$ rotations
- **Mixer unitary:** $U_M(\beta) = \bigotimes_k R_x(2\beta_k)$ applied independently to each qubit

Parameters $\{\gamma_k, \beta_k\}_{k=1}^p$ are optimized by COBYLA (derivative-free) with multiple random restarts from the initial Hadamard state $|+\rangle^{\otimes n}$.

---

## Analysis: Pentapeptide 1AB9 (TPGVY)

The pipeline was tested on **PDB entry 1AB9**, chain D — a pentapeptide fragment extracted from the crystal structure of bovine gamma-chymotrypsin complex (resolution: 1.60 Å).

| Property | Value |
|:---|:---|
| PDB ID | 1AB9 |
| Chain | D |
| Sequence | TPGVY (Thr-Pro-Gly-Val-Tyr) |
| Residues | 5 |
| Qubits required | 8 (4 turns × 2 qubits) |
| QAOA layers (p) | 20 |
| Random restarts | 5 |

**Configuration:**

```python
PROTEIN_ID   = "1AB9"
CHAIN_ID     = "D"
P_LAYERS     = 20
NUM_RESTARTS = 5
SEED         = 42
```

**Output metrics:**
- Top predicted bitstrings are decoded into 3D lattice coordinates
- Aligned to the native Cα trace using the **Kabsch algorithm** (SVD-based optimal rotation)
- Evaluated by Kabsch RMSD (Å), distance-matrix RMSD (dRMSD), per-residue deviation, and native contact precision/recall/F1

| RMSD (Å) | Quality |
|:---:|:---|
| < 1 | Excellent |
| 1 – 2 | Good |
| 2 – 4 | Moderate |
| 4 – 8 | Poor |
| > 8 | Very poor |

> **Note:** The original paper used $p = 200$ QAOA layers. The default here is $p = 20$ for feasibility on classical simulators; $p = 1$–$2$ is recommended for quick tests.

---

## Project Structure

```
protein-folding-using-QAOA-simulation/
├── main.py                # Entry point: pipeline orchestration and configuration
├── protein_loader.py      # PDB download, Cα extraction, sequence parsing
├── hamiltonian_builder.py # Cost Hamiltonian construction (SparsePauliOp)
├── qaoa_solver.py         # QAOA circuit, COBYLA optimization, result decoding
├── compare_structures.py  # Kabsch alignment, RMSD, contact recovery metrics
└── data/
    └── 1AB9.pdb           # Cached PDB structure (1.60 Å resolution)
```

---

## Requirements

- Python 3.9+
- [Qiskit](https://qiskit.org/) (`qiskit`, `qiskit-aer`)
- [BioPython](https://biopython.org/) (`biopython`)
- NumPy, SciPy

Install dependencies:

```bash
pip install qiskit qiskit-aer biopython numpy scipy
```

---

## Usage

```bash
python main.py
```

To test a different protein, edit the configuration block in `main.py`:

```python
PROTEIN_ID   = "YOUR_PDB_ID"
CHAIN_ID     = "A"
P_LAYERS     = 20
NUM_RESTARTS = 5
```

---

## Future Work

- **Test on additional sequences:** The current analysis covers a single 5-residue fragment (1AB9 TPGVY). Future work will extend the evaluation to longer and more structurally diverse peptides, including sequences with known secondary structure motifs (alpha-helices, beta-turns) and larger PDB entries.
- **Scale QAOA depth:** Run at $p = 200$ layers as described in the original paper to assess convergence on real or simulated quantum hardware.
- **Hardware execution:** Transpile and execute circuits on utility-scale quantum processors to benchmark quantum vs. classical performance.
- **Expanded contact energy model:** Incorporate the full 20×20 Miyazawa-Jernigan matrix rather than the current subset of 17 hydrophobic pairs.

---

## References

[1] Miyazawa, S. & Jernigan, R. L. (1996). Residue-residue potentials with a favorable contact pair term and an unfavorable high packing density term, for simulation and threading. *Journal of Molecular Biology*, 256(3), 623–644.

[2] **A Quantum Framework for Protein Binding-Site Structure Prediction on Utility-Level Quantum Processors.** *(Original paper implementing the QAOA-based protein folding framework reproduced in this project.)*
