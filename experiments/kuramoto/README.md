# Kuramoto oscillator networks

The native sampler targets the determinant-corrected phase
distribution modulo a common rotation. The hot rung is uniform on the
phase torus, with known normalizing constant. The finite-scale count
uses isotropic Gaussian noise in the zero-sum frequency subspace.

Run from the repository root with pyTEMPEH installed. The independent
cycle and spanning-tree references compile small C++17 kernels on
first use with `CXX` or the default `c++` compiler.

| Case | Command | Outputs |
| --- | --- | --- |
| 21-oscillator winding check | `sh experiments/kuramoto/paper.sh paired runs/kuramoto_pair` | Counts and winding distributions from PT-MAKLA and an independent unicyclic census at scales .05 and .12 |
| 25- and 41-oscillator mesh cohorts | `sh experiments/kuramoto/paper.sh mesh runs/kuramoto_mesh` | Degree-matched lattice and rewired counts, paired intervals, and same-ladder slope checks |
| Independent warm mesh checks | `sh experiments/kuramoto/paper.sh warm runs/kuramoto_mesh` | Spanning-tree importance reference and pinning checks. Run after `mesh` in the same output directory. |
| Fixed-pair noise series | `sh experiments/kuramoto/paper.sh noise runs/kuramoto_noise` | Estimates at five noise scales with frequencies and network pair fixed |
| 51-oscillator stable class | `sh experiments/kuramoto/paper.sh stable runs/kuramoto_stable` | Star and path cactus counts, phase-fibre estimates of stability, and independent residual-displacement references |

Use `WORKERS` to limit concurrent ensembles. The two tracked model
fixtures specify the fixed 21-oscillator pair. Independent references
and raw sampling results are generated in the output directory.
