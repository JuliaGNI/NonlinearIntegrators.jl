- **One step with three dictionaries of trial functions in `scripts/ode_features.jl`.** The Galerkin
  variational step takes a polynomial, a polynomial of degree 3 with frozen features, or a
  polynomial of degree 3 with features whose slopes and biases the step solves for, on a
  `LODEProblem`, with one solver and one tolerance. A fourth form fits the features before each
  step and then holds them fixed; it is not symplectic and serves as a control. The record of a
  step holds its relative residual on a second rule, with 64 nodes or more, which says whether the
  quadrature rule of the step decides its result.
  `scripts/ode_benchmark_diagnostics.jl` gains the dual residual of the curve of a step, the error
  of each coordinate over its amplitude, and a count of the evaluations of the force.
  `scripts/ode_benchmark_problems.jl` gains the stiff spring pendulum (`K = 1000`), the perturbed
  pendulum with the phase `φ₀ + Ωt`, and `with_initial_state`. No study runs them, and nothing
  public of the package changes. `test/integration/ode_features.jl` tests them.
