# Moving features at equal numbers of unknowns

This page, the [table of the rows](ode_features_rows.md) and the
[records](../assets/ode_features.tsv) are written by `scripts/ode_benchmark_features.jl`, which
holds all settings. The question is whether a step whose features move with the solution has a
smaller error than a polynomial or fixed features with the same number of unknowns.

**The rows.** `polynomial`, `frozen`, `root_k`, `fitted`, `moving` and `uniform` are one Galerkin
step (`scripts/ode_features.jl`) with one solver, one tolerance (a relative residual of 32 eps) and
at least 32 nodes; only the trial functions differ. `N` is the number of unknowns of the curve per
degree of freedom. A feature is `τ(1 - τ)σ(wz + b)` with the local time `τ` of the step and
`z = 2τ - 1`, so it vanishes at both ends. `polynomial` has the degree `N` and no feature. Beside
its features another row holds the polynomials up to the degree 3. Only `root_k` differs: one sine
and one cosine at the known frequency √K, with the same factor `τ(1 - τ)`, join the polynomials up
to the degree `N - 2`. `moving` with `S` features has `N = 3 + 3S`, `frozen` and `fitted` have three
plus the number of their features. The slopes and biases of `frozen` are drawn once from a seed,
those of `fitted` are fitted before each step and then held. `gauss`, `reversible` and `freeknot`
are methods of the packages with solvers and tolerances of their own, so a difference between them
and the other rows has more than one cause. For `gauss`, `N` is the number of stages. `reversible`
has 8 nodes, 4 mirrored neurons and a shift of 1e-5 of the Newton matrix.

**What was known before.** The factor three, the problems and the rule were fixed after measurements
of single steps and short runs on the pendulum, Hénon–Heiles, Kepler's problem and the spring
pendulum. There the best approximation of one step with moving `sin` features had less than a third
of the error of the frozen features and the polynomial on the spring pendulum with `h = 0.6` for
`N = 9` and `12`, and on Kepler's problem with `h = 0.1` for `N = 12`. It had more than a third on
Kepler's problem with `h = 0.1`, on Hénon–Heiles with `h = 2` and on the pendulum with `h = 2`, each
for `N = 9`. None of these comparisons of single steps had `root_k` among its rows. In runs of
Kepler's problem one case reached the factor three, with 22 to 24 of 63 steps that did not converge.
Two more kinds of runs were known: the spring pendulum with `h = 0.3` for `N = 6` and `9`, with a
row at √K, and methods of the packages on the pendulum with `h = 1` and `2`. Many moving steps were
known not to converge. The settings of this page were fixed before its first run. Of the held-out
initial states only the references and running times were known.

**What the comparison does not say.** The unknowns are equal and the cost is not. The order of a
polynomial grows with `N`, so equal unknowns are not equal order. Two seeds and two initial states
are no sample. A row with a step that did not converge goes on from the last iterate of that step.
A method that holds sin(√K t) itself is not among the rivals of the spring pendulum.

**Conditions.** `commit: 707edc5b4ed6`; `julia: 1.13.5`; `geometric_integrators: 0.22.0`; `geometric_integrators_base: 0.8.6`; `geometric_solvers: 0.1.10`; `processor: cortex-x925`; `architecture: aarch64`; `blas_threads: 1`; `load: 22.5 to 31.9`. `Float64`.

## The rule

At one step size, `e` is the largest error of the two moving rows, `r` the smallest error of the
rivals with the same `N`, and `δ` the difference of two references. The rivals are the polynomial,
the frozen features of both activations and seeds, and `root_k`. The case holds at the step size
when `3(e + δ) ≤ r - δ` and `r > δ`. The source is `run` where every step of both moving rows
converged and the run of at least one rival reached the final time, and else `approximation`: the
best approximation of the exact curve, for moving features the best of 16 fits in
each step. The error of a run is the largest one of `q` over the steps and coordinates, each over
its amplitude. The amplitude of a coordinate is half its range on the grid of the reference, with
all steps of the reference and not only those of size `h`. The error of an approximation is the
largest L² error of `dq/dτ` over the steps, over the largest amplitude. A rival keeps the error of
its run where some of its steps did not converge, and has the error ∞ where its run ended early;
`rivals converged` says for how many of them every step did. A case holds when it does so at two
neighbouring step sizes. The state `catalogue` decides; `held_out` is a second look.

On the state `catalogue` the condition of the rule holds for none of the 5 problems.

On the state `held_out` the condition of the rule holds for none of the 5 problems.

| problem | state | σ | S | h | source | rivals converged | e | r | δ | holds at h | case holds |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `pendulum` | `catalogue` | tanh | 1 | 0.5 | `approximation` | 5 of 5 | 2.7e-07 | 1.0e-07 | 2.1e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 1 | 1.0 | `approximation` | 5 of 5 | 1.6e-05 | 1.2e-05 | 3.5e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 1 | 2.0 | `approximation` | 5 of 5 | 8.9e-04 | 8.4e-04 | 5.7e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 2 | 0.5 | `approximation` | 5 of 5 | 2.3e-10 | 3.6e-11 | 2.1e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 2 | 1.0 | `approximation` | 5 of 5 | 3.8e-08 | 2.4e-08 | 3.5e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 2 | 2.0 | `approximation` | 5 of 5 | 6.5e-06 | 4.7e-06 | 5.7e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 3 | 0.5 | `run` | 5 of 5 | 9.7e-14 | 7.5e-14 | 5.9e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 3 | 1.0 | `approximation` | 5 of 5 | 1.3e-09 | 1.0e-10 | 3.5e-14 | no | no |
| `pendulum` | `catalogue` | tanh | 3 | 2.0 | `approximation` | 5 of 5 | 1.7e-07 | 1.3e-07 | 5.7e-14 | no | no |
| `pendulum` | `catalogue` | sin | 1 | 0.5 | `approximation` | 5 of 5 | 2.7e-07 | 1.0e-07 | 2.1e-14 | no | no |
| `pendulum` | `catalogue` | sin | 1 | 1.0 | `approximation` | 5 of 5 | 1.6e-05 | 1.2e-05 | 3.5e-14 | no | no |
| `pendulum` | `catalogue` | sin | 1 | 2.0 | `approximation` | 5 of 5 | 8.9e-04 | 8.4e-04 | 5.7e-14 | no | no |
| `pendulum` | `catalogue` | sin | 2 | 0.5 | `approximation` | 5 of 5 | 2.1e-10 | 3.6e-11 | 2.1e-14 | no | no |
| `pendulum` | `catalogue` | sin | 2 | 1.0 | `approximation` | 5 of 5 | 4.1e-08 | 2.4e-08 | 3.5e-14 | no | no |
| `pendulum` | `catalogue` | sin | 2 | 2.0 | `approximation` | 5 of 5 | 1.2e-05 | 4.7e-06 | 5.7e-14 | no | no |
| `pendulum` | `catalogue` | sin | 3 | 0.5 | `approximation` | 5 of 5 | 1.1e-11 | 1.5e-14 | 2.1e-14 | no | no |
| `pendulum` | `catalogue` | sin | 3 | 1.0 | `approximation` | 5 of 5 | 1.2e-09 | 1.0e-10 | 3.5e-14 | no | no |
| `pendulum` | `catalogue` | sin | 3 | 2.0 | `approximation` | 5 of 5 | 2.8e-07 | 1.3e-07 | 5.7e-14 | no | no |
| `pendulum` | `held_out` | tanh | 1 | 0.5 | `approximation` | 5 of 5 | 2.2e-07 | 5.5e-08 | 1.3e-14 | no | no |
| `pendulum` | `held_out` | tanh | 1 | 1.0 | `approximation` | 5 of 5 | 1.9e-05 | 5.1e-06 | 2.6e-14 | no | no |
| `pendulum` | `held_out` | tanh | 1 | 2.0 | `approximation` | 5 of 5 | 1.1e-03 | 4.9e-04 | 4.7e-14 | no | no |
| `pendulum` | `held_out` | tanh | 2 | 0.5 | `approximation` | 5 of 5 | 7.2e-11 | 9.2e-12 | 1.3e-14 | no | no |
| `pendulum` | `held_out` | tanh | 2 | 1.0 | `approximation` | 5 of 5 | 2.3e-08 | 1.1e-08 | 2.6e-14 | no | no |
| `pendulum` | `held_out` | tanh | 2 | 2.0 | `approximation` | 5 of 5 | 3.9e-06 | 3.8e-06 | 4.7e-14 | no | no |
| `pendulum` | `held_out` | tanh | 3 | 0.5 | `approximation` | 5 of 5 | 4.9e-12 | 3.2e-15 | 1.3e-14 | no | no |
| `pendulum` | `held_out` | tanh | 3 | 1.0 | `approximation` | 5 of 5 | 4.7e-10 | 8.6e-12 | 2.6e-14 | no | no |
| `pendulum` | `held_out` | tanh | 3 | 2.0 | `approximation` | 5 of 5 | 9.4e-08 | 2.7e-08 | 4.7e-14 | no | no |
| `pendulum` | `held_out` | sin | 1 | 0.5 | `approximation` | 5 of 5 | 2.9e-07 | 5.5e-08 | 1.3e-14 | no | no |
| `pendulum` | `held_out` | sin | 1 | 1.0 | `approximation` | 5 of 5 | 1.9e-05 | 5.1e-06 | 2.6e-14 | no | no |
| `pendulum` | `held_out` | sin | 1 | 2.0 | `approximation` | 5 of 5 | 1.1e-03 | 4.9e-04 | 4.7e-14 | no | no |
| `pendulum` | `held_out` | sin | 2 | 0.5 | `approximation` | 5 of 5 | 4.0e-11 | 9.2e-12 | 1.3e-14 | no | no |
| `pendulum` | `held_out` | sin | 2 | 1.0 | `approximation` | 5 of 5 | 1.5e-08 | 1.1e-08 | 2.6e-14 | no | no |
| `pendulum` | `held_out` | sin | 2 | 2.0 | `approximation` | 5 of 5 | 5.1e-06 | 3.8e-06 | 4.7e-14 | no | no |
| `pendulum` | `held_out` | sin | 3 | 0.5 | `approximation` | 5 of 5 | 4.5e-12 | 3.2e-15 | 1.3e-14 | no | no |
| `pendulum` | `held_out` | sin | 3 | 1.0 | `approximation` | 5 of 5 | 2.7e-09 | 8.6e-12 | 2.6e-14 | no | no |
| `pendulum` | `held_out` | sin | 3 | 2.0 | `approximation` | 5 of 5 | 2.3e-07 | 2.7e-08 | 4.7e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 1 | 0.5 | `approximation` | 5 of 5 | 2.3e-07 | 2.5e-08 | 1.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 1 | 1.0 | `approximation` | 5 of 5 | 1.2e-05 | 3.1e-06 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 1 | 2.0 | `approximation` | 5 of 5 | 5.4e-04 | 3.2e-04 | 4.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 2 | 0.5 | `approximation` | 5 of 5 | 1.6e-10 | 1.5e-12 | 1.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 2 | 1.0 | `approximation` | 5 of 5 | 2.6e-08 | 1.5e-09 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 2 | 2.0 | `approximation` | 5 of 5 | 3.5e-06 | 1.3e-06 | 4.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 3 | 0.5 | `approximation` | 5 of 5 | 5.8e-12 | 4.1e-16 | 1.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 3 | 1.0 | `approximation` | 5 of 5 | 3.3e-10 | 4.9e-13 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | tanh | 3 | 2.0 | `approximation` | 5 of 5 | 1.6e-07 | 3.3e-09 | 4.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 1 | 0.5 | `approximation` | 5 of 5 | 2.4e-07 | 2.5e-08 | 1.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 1 | 1.0 | `approximation` | 5 of 5 | 1.3e-05 | 3.1e-06 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 1 | 2.0 | `approximation` | 5 of 5 | 6.7e-04 | 3.2e-04 | 4.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 2 | 0.5 | `approximation` | 5 of 5 | 1.6e-11 | 1.5e-12 | 1.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 2 | 1.0 | `approximation` | 5 of 5 | 2.1e-09 | 1.5e-09 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 2 | 2.0 | `approximation` | 5 of 5 | 7.2e-07 | 1.3e-06 | 4.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 3 | 0.5 | `approximation` | 5 of 5 | 5.2e-12 | 4.1e-16 | 1.3e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 3 | 1.0 | `approximation` | 5 of 5 | 1.3e-10 | 4.9e-13 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `catalogue` | sin | 3 | 2.0 | `approximation` | 5 of 5 | 3.1e-08 | 3.3e-09 | 4.3e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 1 | 0.5 | `approximation` | 5 of 5 | 2.6e-07 | 3.9e-08 | 1.2e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 1 | 1.0 | `approximation` | 5 of 5 | 1.7e-05 | 4.8e-06 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 1 | 2.0 | `approximation` | 5 of 5 | 9.3e-04 | 4.4e-04 | 4.0e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 2 | 0.5 | `approximation` | 5 of 5 | 1.9e-10 | 3.6e-12 | 1.2e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 2 | 1.0 | `approximation` | 5 of 5 | 4.6e-08 | 3.2e-09 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 2 | 2.0 | `approximation` | 5 of 5 | 3.1e-06 | 2.1e-06 | 4.0e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 3 | 0.5 | `approximation` | 5 of 5 | 6.2e-12 | 3.7e-16 | 1.2e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 3 | 1.0 | `approximation` | 5 of 5 | 5.2e-10 | 1.8e-12 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `held_out` | tanh | 3 | 2.0 | `approximation` | 5 of 5 | 6.7e-08 | 6.7e-09 | 4.0e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 1 | 0.5 | `approximation` | 5 of 5 | 2.6e-07 | 3.9e-08 | 1.2e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 1 | 1.0 | `approximation` | 5 of 5 | 1.7e-05 | 4.8e-06 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 1 | 2.0 | `approximation` | 5 of 5 | 9.3e-04 | 4.4e-04 | 4.0e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 2 | 0.5 | `approximation` | 5 of 5 | 2.6e-10 | 3.6e-12 | 1.2e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 2 | 1.0 | `approximation` | 5 of 5 | 4.1e-08 | 3.2e-09 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 2 | 2.0 | `approximation` | 5 of 5 | 3.7e-06 | 2.1e-06 | 4.0e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 3 | 0.5 | `run` | 5 of 5 | 2.6e-14 | 2.0e-14 | 3.3e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 3 | 1.0 | `approximation` | 5 of 5 | 6.9e-10 | 1.8e-12 | 2.4e-14 | no | no |
| `henon_heiles_qp` | `held_out` | sin | 3 | 2.0 | `approximation` | 5 of 5 | 3.0e-08 | 6.7e-09 | 4.0e-14 | no | no |
| `kepler_e09` | `catalogue` | tanh | 1 | 0.025 | `approximation` | 5 of 5 | 3.4e-06 | 1.4e-06 | 1.5e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 1 | 0.05 | `approximation` | 5 of 5 | 4.4e-05 | 5.6e-05 | 1.9e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 1 | 0.1 | `approximation` | 5 of 5 | 1.3e-03 | 9.5e-04 | 3.5e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 2 | 0.025 | `approximation` | 5 of 5 | 8.7e-09 | 6.9e-09 | 1.5e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 2 | 0.05 | `approximation` | 5 of 5 | 1.7e-06 | 5.5e-07 | 1.9e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 2 | 0.1 | `approximation` | 5 of 5 | 3.2e-05 | 6.1e-05 | 3.5e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 3 | 0.025 | `approximation` | 5 of 5 | 2.8e-10 | 3.6e-11 | 1.5e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 3 | 0.05 | `approximation` | 5 of 5 | 5.7e-08 | 9.8e-09 | 1.9e-13 | no | no |
| `kepler_e09` | `catalogue` | tanh | 3 | 0.1 | `approximation` | 5 of 5 | 3.8e-06 | 2.7e-06 | 3.5e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 1 | 0.025 | `approximation` | 5 of 5 | 3.5e-06 | 1.4e-06 | 1.5e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 1 | 0.05 | `approximation` | 5 of 5 | 8.0e-05 | 5.6e-05 | 1.9e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 1 | 0.1 | `approximation` | 5 of 5 | 2.2e-03 | 9.5e-04 | 3.5e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 2 | 0.025 | `approximation` | 5 of 5 | 5.6e-09 | 6.9e-09 | 1.5e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 2 | 0.05 | `approximation` | 5 of 5 | 4.0e-06 | 5.5e-07 | 1.9e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 2 | 0.1 | `approximation` | 5 of 5 | 2.0e-04 | 6.1e-05 | 3.5e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 3 | 0.025 | `approximation` | 5 of 5 | 1.1e-10 | 3.6e-11 | 1.5e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 3 | 0.05 | `approximation` | 5 of 5 | 6.6e-08 | 9.8e-09 | 1.9e-13 | no | no |
| `kepler_e09` | `catalogue` | sin | 3 | 0.1 | `approximation` | 5 of 5 | 2.7e-05 | 2.7e-06 | 3.5e-13 | no | no |
| `kepler_e09` | `held_out` | tanh | 1 | 0.025 | `approximation` | 5 of 5 | 1.5e-06 | 2.0e-06 | 6.1e-14 | no | no |
| `kepler_e09` | `held_out` | tanh | 1 | 0.05 | `approximation` | 5 of 5 | 1.9e-04 | 6.0e-05 | 1.1e-13 | no | no |
| `kepler_e09` | `held_out` | tanh | 1 | 0.1 | `approximation` | 5 of 5 | 3.1e-03 | 3.3e-03 | 1.8e-13 | no | no |
| `kepler_e09` | `held_out` | tanh | 2 | 0.025 | `approximation` | 5 of 5 | 2.0e-08 | 1.1e-08 | 6.1e-14 | no | no |
| `kepler_e09` | `held_out` | tanh | 2 | 0.05 | `approximation` | 5 of 5 | 1.9e-06 | 1.7e-06 | 1.1e-13 | no | no |
| `kepler_e09` | `held_out` | tanh | 2 | 0.1 | `approximation` | 5 of 5 | 3.4e-04 | 4.2e-04 | 1.8e-13 | no | no |
| `kepler_e09` | `held_out` | tanh | 3 | 0.025 | `approximation` | 5 of 5 | 4.9e-10 | 3.6e-11 | 6.1e-14 | no | no |
| `kepler_e09` | `held_out` | tanh | 3 | 0.05 | `approximation` | 5 of 5 | 8.8e-08 | 4.6e-08 | 1.1e-13 | no | no |
| `kepler_e09` | `held_out` | tanh | 3 | 0.1 | `approximation` | 5 of 5 | 3.5e-05 | 6.5e-05 | 1.8e-13 | no | no |
| `kepler_e09` | `held_out` | sin | 1 | 0.025 | `approximation` | 5 of 5 | 1.9e-06 | 2.0e-06 | 6.1e-14 | no | no |
| `kepler_e09` | `held_out` | sin | 1 | 0.05 | `approximation` | 5 of 5 | 2.1e-04 | 6.0e-05 | 1.1e-13 | no | no |
| `kepler_e09` | `held_out` | sin | 1 | 0.1 | `approximation` | 5 of 5 | 2.6e-03 | 3.3e-03 | 1.8e-13 | no | no |
| `kepler_e09` | `held_out` | sin | 2 | 0.025 | `approximation` | 5 of 5 | 1.5e-08 | 1.1e-08 | 6.1e-14 | no | no |
| `kepler_e09` | `held_out` | sin | 2 | 0.05 | `approximation` | 5 of 5 | 2.9e-06 | 1.7e-06 | 1.1e-13 | no | no |
| `kepler_e09` | `held_out` | sin | 2 | 0.1 | `approximation` | 5 of 5 | 1.8e-04 | 4.2e-04 | 1.8e-13 | no | no |
| `kepler_e09` | `held_out` | sin | 3 | 0.025 | `approximation` | 5 of 5 | 1.6e-10 | 3.6e-11 | 6.1e-14 | no | no |
| `kepler_e09` | `held_out` | sin | 3 | 0.05 | `approximation` | 5 of 5 | 8.5e-08 | 4.6e-08 | 1.1e-13 | no | no |
| `kepler_e09` | `held_out` | sin | 3 | 0.1 | `approximation` | 5 of 5 | 1.7e-05 | 6.5e-05 | 1.8e-13 | yes | no |
| `spring_pendulum` | `catalogue` | tanh | 1 | 0.15 | `approximation` | 6 of 6 | 8.8e-04 | 6.7e-04 | 4.7e-14 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 1 | 0.3 | `approximation` | 6 of 6 | 5.0e-02 | 5.3e-02 | 8.8e-14 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 1 | 0.6 | `approximation` | 1 of 6 | 5.4e-01 | 2.7e-01 | 1.7e-13 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 2 | 0.15 | `approximation` | 6 of 6 | 9.2e-06 | 1.8e-06 | 4.7e-14 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 2 | 0.3 | `approximation` | 6 of 6 | 8.2e-03 | 8.7e-04 | 8.8e-14 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 2 | 0.6 | `approximation` | 3 of 6 | 2.5e-01 | 1.6e-01 | 1.7e-13 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 3 | 0.15 | `approximation` | 6 of 6 | 8.7e-07 | 1.7e-08 | 4.7e-14 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 3 | 0.3 | `approximation` | 6 of 6 | 2.8e-04 | 2.3e-05 | 8.8e-14 | no | no |
| `spring_pendulum` | `catalogue` | tanh | 3 | 0.6 | `approximation` | 4 of 6 | 7.6e-02 | 1.9e-02 | 1.7e-13 | no | no |
| `spring_pendulum` | `catalogue` | sin | 1 | 0.15 | `approximation` | 6 of 6 | 4.4e-04 | 6.7e-04 | 4.7e-14 | no | no |
| `spring_pendulum` | `catalogue` | sin | 1 | 0.3 | `approximation` | 6 of 6 | 1.6e-02 | 5.3e-02 | 8.8e-14 | yes | no |
| `spring_pendulum` | `catalogue` | sin | 1 | 0.6 | `approximation` | 1 of 6 | 2.5e-01 | 2.7e-01 | 1.7e-13 | no | no |
| `spring_pendulum` | `catalogue` | sin | 2 | 0.15 | `approximation` | 6 of 6 | 1.3e-06 | 1.8e-06 | 4.7e-14 | no | no |
| `spring_pendulum` | `catalogue` | sin | 2 | 0.3 | `approximation` | 6 of 6 | 1.8e-04 | 8.7e-04 | 8.8e-14 | yes | no |
| `spring_pendulum` | `catalogue` | sin | 2 | 0.6 | `approximation` | 3 of 6 | 1.0e-01 | 1.6e-01 | 1.7e-13 | no | no |
| `spring_pendulum` | `catalogue` | sin | 3 | 0.15 | `approximation` | 6 of 6 | 1.6e-07 | 1.7e-08 | 4.7e-14 | no | no |
| `spring_pendulum` | `catalogue` | sin | 3 | 0.3 | `approximation` | 6 of 6 | 2.5e-05 | 2.3e-05 | 8.8e-14 | no | no |
| `spring_pendulum` | `catalogue` | sin | 3 | 0.6 | `approximation` | 4 of 6 | 5.1e-03 | 1.9e-02 | 1.7e-13 | yes | no |
| `spring_pendulum` | `held_out` | tanh | 1 | 0.15 | `approximation` | 6 of 6 | 6.5e-04 | 4.1e-04 | 4.0e-14 | no | no |
| `spring_pendulum` | `held_out` | tanh | 1 | 0.3 | `approximation` | 6 of 6 | 3.3e-02 | 3.8e-02 | 7.8e-14 | no | no |
| `spring_pendulum` | `held_out` | tanh | 1 | 0.6 | `approximation` | 1 of 6 | 4.0e-01 | 2.0e-01 | 1.5e-13 | no | no |
| `spring_pendulum` | `held_out` | tanh | 2 | 0.15 | `approximation` | 6 of 6 | 5.3e-06 | 1.3e-06 | 4.0e-14 | no | no |
| `spring_pendulum` | `held_out` | tanh | 2 | 0.3 | `approximation` | 6 of 6 | 3.7e-03 | 6.0e-04 | 7.8e-14 | no | no |
| `spring_pendulum` | `held_out` | tanh | 2 | 0.6 | `approximation` | 3 of 6 | 1.9e-01 | 1.2e-01 | 1.5e-13 | no | no |
| `spring_pendulum` | `held_out` | tanh | 3 | 0.15 | `approximation` | 6 of 6 | 6.6e-07 | 3.9e-09 | 4.0e-14 | no | no |
| `spring_pendulum` | `held_out` | tanh | 3 | 0.3 | `approximation` | 6 of 6 | 2.3e-04 | 9.1e-06 | 7.8e-14 | no | no |
| `spring_pendulum` | `held_out` | tanh | 3 | 0.6 | `approximation` | 6 of 6 | 4.4e-02 | 1.5e-02 | 1.5e-13 | no | no |
| `spring_pendulum` | `held_out` | sin | 1 | 0.15 | `approximation` | 6 of 6 | 1.5e-04 | 4.1e-04 | 4.0e-14 | no | no |
| `spring_pendulum` | `held_out` | sin | 1 | 0.3 | `approximation` | 6 of 6 | 8.6e-03 | 3.8e-02 | 7.8e-14 | yes | no |
| `spring_pendulum` | `held_out` | sin | 1 | 0.6 | `approximation` | 1 of 6 | 1.7e-01 | 2.0e-01 | 1.5e-13 | no | no |
| `spring_pendulum` | `held_out` | sin | 2 | 0.15 | `approximation` | 6 of 6 | 6.3e-07 | 1.3e-06 | 4.0e-14 | no | no |
| `spring_pendulum` | `held_out` | sin | 2 | 0.3 | `approximation` | 6 of 6 | 8.8e-05 | 6.0e-04 | 7.8e-14 | yes | no |
| `spring_pendulum` | `held_out` | sin | 2 | 0.6 | `approximation` | 3 of 6 | 4.8e-02 | 1.2e-01 | 1.5e-13 | no | no |
| `spring_pendulum` | `held_out` | sin | 3 | 0.15 | `approximation` | 6 of 6 | 7.7e-08 | 3.9e-09 | 4.0e-14 | no | no |
| `spring_pendulum` | `held_out` | sin | 3 | 0.3 | `approximation` | 6 of 6 | 1.9e-05 | 9.1e-06 | 7.8e-14 | no | no |
| `spring_pendulum` | `held_out` | sin | 3 | 0.6 | `approximation` | 6 of 6 | 3.3e-03 | 1.5e-02 | 1.5e-13 | yes | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 1 | 0.5 | `approximation` | 5 of 5 | 1.8e-05 | 5.6e-06 | 1.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 1 | 1.0 | `approximation` | 5 of 5 | 1.0e-03 | 5.3e-04 | 2.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 1 | 2.0 | `approximation` | 5 of 5 | 2.9e-02 | 2.4e-02 | 3.5e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 2 | 0.5 | `approximation` | 5 of 5 | 4.6e-08 | 8.2e-09 | 1.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 2 | 1.0 | `approximation` | 5 of 5 | 7.6e-06 | 2.5e-06 | 2.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 2 | 2.0 | `approximation` | 5 of 5 | 1.0e-03 | 1.3e-03 | 3.5e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 3 | 0.5 | `approximation` | 5 of 5 | 1.1e-09 | 8.0e-12 | 1.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 3 | 1.0 | `approximation` | 5 of 5 | 1.6e-07 | 2.0e-08 | 2.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | tanh | 3 | 2.0 | `approximation` | 5 of 5 | 6.1e-05 | 6.7e-05 | 3.5e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 1 | 0.5 | `approximation` | 5 of 5 | 1.8e-05 | 5.6e-06 | 1.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 1 | 1.0 | `approximation` | 5 of 5 | 1.0e-03 | 5.3e-04 | 2.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 1 | 2.0 | `approximation` | 5 of 5 | 2.9e-02 | 2.4e-02 | 3.5e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 2 | 0.5 | `approximation` | 5 of 5 | 3.6e-08 | 8.2e-09 | 1.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 2 | 1.0 | `approximation` | 5 of 5 | 9.0e-06 | 2.5e-06 | 2.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 2 | 2.0 | `approximation` | 5 of 5 | 9.9e-04 | 1.3e-03 | 3.5e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 3 | 0.5 | `approximation` | 5 of 5 | 1.7e-09 | 8.0e-12 | 1.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 3 | 1.0 | `approximation` | 5 of 5 | 1.8e-07 | 2.0e-08 | 2.3e-14 | no | no |
| `perturbed_pendulum_phase` | `catalogue` | sin | 3 | 2.0 | `approximation` | 5 of 5 | 3.4e-05 | 6.7e-05 | 3.5e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 1 | 0.5 | `approximation` | 5 of 5 | 2.0e-05 | 5.5e-06 | 3.3e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 1 | 1.0 | `approximation` | 5 of 5 | 9.9e-04 | 5.3e-04 | 6.1e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 1 | 2.0 | `approximation` | 5 of 5 | 3.0e-02 | 2.3e-02 | 1.0e-13 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 2 | 0.5 | `approximation` | 5 of 5 | 4.8e-08 | 8.0e-09 | 3.3e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 2 | 1.0 | `approximation` | 5 of 5 | 1.2e-05 | 2.4e-06 | 6.1e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 2 | 2.0 | `approximation` | 5 of 5 | 9.6e-04 | 1.3e-03 | 1.0e-13 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 3 | 0.5 | `approximation` | 5 of 5 | 8.6e-10 | 7.9e-12 | 3.3e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 3 | 1.0 | `approximation` | 5 of 5 | 2.6e-07 | 2.1e-08 | 6.1e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | tanh | 3 | 2.0 | `approximation` | 5 of 5 | 4.7e-05 | 6.9e-05 | 1.0e-13 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 1 | 0.5 | `approximation` | 5 of 5 | 2.0e-05 | 5.5e-06 | 3.3e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 1 | 1.0 | `approximation` | 5 of 5 | 9.8e-04 | 5.3e-04 | 6.1e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 1 | 2.0 | `approximation` | 5 of 5 | 3.0e-02 | 2.3e-02 | 1.0e-13 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 2 | 0.5 | `approximation` | 5 of 5 | 4.5e-08 | 8.0e-09 | 3.3e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 2 | 1.0 | `approximation` | 5 of 5 | 1.2e-05 | 2.4e-06 | 6.1e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 2 | 2.0 | `approximation` | 5 of 5 | 1.5e-03 | 1.3e-03 | 1.0e-13 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 3 | 0.5 | `approximation` | 5 of 5 | 1.8e-09 | 7.9e-12 | 3.3e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 3 | 1.0 | `approximation` | 5 of 5 | 1.4e-07 | 2.1e-08 | 6.1e-14 | no | no |
| `perturbed_pendulum_phase` | `held_out` | sin | 3 | 2.0 | `approximation` | 5 of 5 | 3.6e-05 | 6.9e-05 | 1.0e-13 | no | no |

## Free and uniform knots in one dimension

Both rows have `N` unknowns: `S` free knots, or `2S` uniform ones. A feature of `uniform` has the
factor `τ(1 - τ)`, so its curve has pieces of degree 5 and that of `freeknot` pieces of degree 3.
The solvers differ. These rows do not enter the rule. A dash means that there is no such number.

| problem | h | N | error, free | converged | error, uniform | converged |
|:--|:--|:--|:--|:--|:--|:--|
| `pendulum` | 0.5 | 5 | 2.1e-08 | 48/48 | 3.8e-07 | 48/48 |
| `pendulum` | 0.5 | 7 | 1.3e-08 | 48/48 | 5.2e-08 | 48/48 |
| `pendulum` | 0.5 | 9 | 1.4e-09 | 48/48 | 1.1e-08 | 48/48 |
| `pendulum` | 1.0 | 5 | 2.7e-05 | 24/24 | 8.5e-05 | 24/24 |
| `pendulum` | 1.0 | 7 | 2.6e-06 | 24/24 | 7.3e-06 | 24/24 |
| `pendulum` | 1.0 | 9 | 3.4e-07 | 24/24 | 1.2e-06 | 24/24 |
| `pendulum` | 2.0 | 5 | 2.8e-04 | 12/12 | 5.0e-03 | 12/12 |
| `pendulum` | 2.0 | 7 | 5.3e-05 | 12/12 | 8.6e-04 | 12/12 |
| `pendulum` | 2.0 | 9 | 1.2e-05 | 12/12 | 1.8e-04 | 12/12 |
| `perturbed_pendulum_phase` | 0.5 | 5 | 2.3e-05 | 200/200 | 1.5e-04 | 200/200 |
| `perturbed_pendulum_phase` | 0.5 | 7 | 2.3e-06 | 200/200 | 2.0e-05 | 200/200 |
| `perturbed_pendulum_phase` | 0.5 | 9 | 4.7e-07 | 200/200 | 4.3e-06 | 200/200 |
| `perturbed_pendulum_phase` | 1.0 | 5 | 9.6e-04 | 100/100 | 7.9e-03 | 100/100 |
| `perturbed_pendulum_phase` | 1.0 | 7 | 9.2e-05 | 100/100 | 1.0e-03 | 100/100 |
| `perturbed_pendulum_phase` | 1.0 | 9 | 1.8e-05 | 100/100 | 2.2e-04 | 100/100 |
| `perturbed_pendulum_phase` | 2.0 | 5 | 7.2e-02 | 50/50 | 2.2e-01 | 50/50 |
| `perturbed_pendulum_phase` | 2.0 | 7 | 5.4e-03 | 46/50 | 2.9e-02 | 50/50 |
| `perturbed_pendulum_phase` | 2.0 | 9 | ∞ | – | 5.9e-03 | 50/50 |

