# Modular Assembly of High-Performance Logical Blocks from the Lorentzian Causal Diamond
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19484043.svg)](https://doi.org/10.5281/zenodo.19484043) 
[![Code License: Apache 2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](LICENSE)
[![Doc License: CC BY 4.0](https://img.shields.io/badge/Doc_License-CC_BY_4.0-green.svg)](LICENSE-CC-BY.txt)

**Paper:** *Modular Assembly of High-Performance Logical Blocks from the Lorentzian Causal Diamond: Pareto-Optimal Finite-Block Codes, Asymmetric Distance Families, and an E₈ Structural Obstruction*  
**Author:** Yannick Schmitt  
**Date:** April 2026  
**DOI:** [10.5281/zenodo.19484043](https://doi.org/10.5281/zenodo.19484043)  

## What this repository contains

```text
paper/
  Modular_Assembly_of_High_Performance_Logical_Blocks.tex   # full LaTeX source
  Modular_Assembly_of_High_Performance_Logical_Blocks.pdf   # compiled paper

script/
  verification_modular_assembly.py   # unified verification and construction script
```


## Overview

Starting from the discrete Lorentzian causal diamond $\mathcal{D}$ (whose 12-qubit incidence structure encodes four small CSS codes), this work systematically explores geometric scaling strategies for Quantum LDPC codes: algebraic amplification (Hypergraph Product), geometric tessellation (1D chains and 2D tori), and lattice enrichment ($E_8$ Lorentzian structures). 

The central breakthrough is the discovery of the **Augmented-Seed Code Family**. By identifying one of 64 specific weight-3 rows outside the causal diamond's plaquette space, the classical seed distance is raised from 4 to 6. This breaks the previous $d=4$ distance ceiling, generating a Pareto-optimal frontier of finite-block CSS codes perfectly suited to the near-term $N \sim 100\text{--}200$ regime (e.g., neutral-atom and trapped-ion hardware).

## Key Codes & Results

| Code | $N$ | $k$ | $d$ | Rate | Highlights |
|---|---|---|---|---|---|
| **Augmented F₆** | 112 | 4 | (6, 6) | 0.036 | Best FOM at $N \sim 100$ ($kd^2/N \approx 1.29$) |
| **Augmented Z-Bias** | 176 | 32 | (3, 6) | 0.182 | Asymmetric distances tailored for Z-biased noise |
| **Augmented Self-HGP**| 208 | 16 | (6, 6) | 0.077 | $d=6$ proven algebraically; $kd^2/N \approx 2.77$ |
| **D4 HGP (Corrected)**| 193 | 25 | (4, 6) | 0.130 | Exact ILP distance (retracts sampled $d \ge 67$) |

### Methodological & Structural Discoveries verified by the script:
1. **The Sampling Blindness Warning:** BP-style random sampling fails to find minimum-weight coset representatives in high-dimensional kernels. (The earlier $d \ge 67$ bound for the `[[193, 25]]` code is retracted; exact ILP proves $d_X = 4$).
2. **Integer Linear Program (ILP) Distance Oracle:** An exact integer slack-variable formulation to compute exact logical weights bridging GF(2) and ILP arithmetic under 100ms per operator.
3. **$E_8$ Lorentzian Obstruction:** Puncturing the 28-qubit $E_8$ Lorentzian lattice structurally fails. The 7-disconnected-4-cycle geometry guarantees $d_Z = 1$ after *any* single row drop.
4. **Naïve CSS Lift Obstruction:** Setting $H_X = \ker(H_Z)$ definitionally forces $k=0$, regardless of chain/torus topology.

## Running the verification script

The entire computational component of the paper is self-contained in a single verification script. It constructs the seed matrices, builds the augmented HGP families, runs the ILP distance oracles, and proves the $E_8$ structural obstructions. 

### Dependencies
The script relies only on standard scientific Python libraries:
```bash
pip install numpy scipy
```
*(Note: `scipy.optimize.milp` is used heavily for the exact distance ILP oracle).*

### Execution
```bash
# Run the full verification suite
python3 script/verification_modular_assembly.py
```
The script will sequentially step through the geometric constructions, apply the bug fixes discussed in Section 3.2, run the ILP optimizations, and print `PASS / FAIL` for the paper's specific theorems and distance claims.

## Citation

If you use this work, the code geometries, or the ILP distance oracle formulation, please cite it as:

```bibtex
@misc{schmitt2026modular,
  author    = {Yannick Schmitt},
  title     = {Modular Assembly of High-Performance Logical Blocks from the 
               Lorentzian Causal Diamond: Pareto-Optimal Finite-Block Codes, 
               Asymmetric Distance Families, and an E8 Structural Obstruction},
  year      = {2026},
  doi       = {10.5281/zenodo.19484043},
  url       = {https://doi.org/10.5281/zenodo.19484043}
}
```

> Yannick Schmitt. (2026). Modular Assembly of High-Performance Logical Blocks from the Lorentzian Causal Diamond. Zenodo. https://doi.org/10.5281/zenodo.19484043

## License
* The single-file verification suite (`verification_modular_assembly.py`) is licensed under the [Apache License 2.0](LICENSE).
* The documentation, LaTeX source files, and PDF paper are licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](LICENSE-CC-BY.txt).
