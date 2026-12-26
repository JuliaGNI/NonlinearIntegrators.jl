- **The scripts compute each unit Gauss rule once.** `composite_rule` of
  `scripts/ode_benchmark_diagnostics.jl` stores the rule for each number of nodes and each precision
  of `BigFloat`. A step of `fitted_galerkin` computed the 79 nodes of its trial functions again for
  each degree of freedom, which was most of its time in one degree of freedom. The results are the
  same bit for bit. The docstring of `moving_galerkin` states that a step can end without
  convergence and what does not hold for it then, with counts in K100 of `KNOWN_ISSUES.md`. The
  docstring of `feature_step` states that a step from an equilibrium away from zero can end
  `:stalled` with an exact end point.
