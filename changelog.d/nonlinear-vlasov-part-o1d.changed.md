- **The ODE benchmark takes the stiff spring pendulum and the perturbed pendulum with a phase in
  time from GeometricProblems.** The entries `:spring_pendulum` and `:perturbed_pendulum_phase` of
  `scripts/ode_benchmark_problems.jl` build their problems with `lodeproblem` of
  `GeometricProblems.SpringPendulum` and `GeometricProblems.PerturbedPendulumTimeDependent`, in
  place of copies in the script, so each problem has one definition. Their labels, step sizes,
  final times and initial states are the same. The functions ϑ, f, v̄ and H agree with those of the
  copies to round-off, below 1e-14 of the sum of the magnitudes of their terms, and the reference
  solutions to 1e-11. The parameters of the second problem have the names `ϵ` and `ϕ`, where the
  copy had `ε` and `φ₀`. The Hamiltonian of both entries returns the floating-point type of the
  state when the time argument has that type or an integer type. The environments of `scripts/` and
  `test/` require GeometricProblems 0.11.2, which needs GeometricEquations 0.21.11, so the package
  requires that release too. The study of the features did not run again, and no code of the package
  changes.
