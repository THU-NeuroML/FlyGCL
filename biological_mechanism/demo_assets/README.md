# FlyWire connection statistics for the CPU demo

`flywire_counts.csv` contains the complete observed integer synapse-count histograms and matrix sparsity needed by the demo. These aggregate counts come from the FlyWire tables `classification.csv`, `consolidated_cell_types.csv`, and `connections_princeton.csv`. This repository provides the extraction rules for [ORN–PN connections](../flymodel/baseline/data.py) and [PN–KC connections](../flymodel/baseline/prepare_connectome.py). The notebook reads only the bundled CSV, so it does not require those raw tables.

| Projection | Observed nonzero edges | Synapse-count bins |
|---|---:|---:|
| ORN–PN, within matched glomeruli | 9,754 | 5–334 |
| PN–KC | 19,800 | 5–79 |

The source PN–KC matrix has 50 × 4,660 entries, including 213,200 zeros. The demo uses its observed density (19,800 / 233,000) and nonzero weight distribution to sample a 50 × 2,000 projection, repairs empty KC columns, and divides weights by the source nonzero RMS. ORN–PN weights are sampled empirically and normalized within each 26-ORN group. These are connectome-informed synthetic projections, not a reconstruction of individual neurons. Reconstructing the PN–KC sampling vector from histogram counts preserves its empirical distribution, but not the original vector order or the exact matrix drawn in a formal run.

Source: [FlyWire Codex](https://codex.flywire.ai/), described by [Dorkenwald et al., *Neuronal wiring diagram of an adult brain*, Nature (2024)](https://www.nature.com/articles/s41586-024-07558-y).
