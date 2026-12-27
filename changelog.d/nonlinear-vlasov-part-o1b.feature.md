- **A comparison of moving and fixed features at equal numbers of unknowns.**
  `scripts/ode_benchmark_features.jl` runs Galerkin steps with a polynomial, with frozen features
  and with moving features on five problems, two initial states and three step sizes, with rows of
  package methods beside them. It computes from the records whether the error of the moving features
  is at most a third of the smallest error of the others at two neighbouring step sizes, with the
  error of the reference counted against the moving features. The errors are those of the runs where
  every step of the moving features converged, and else those of the best approximation of the exact
  curve, which decides 178 of the 180 comparisons in the stored records. There the condition holds
  for none of the five problems, on either initial state. The documentation gains two pages, "Moving
  Features", with the rule, the conditions, the limits of the comparison and the rows, and the
  records in `docs/src/assets/ode_features.tsv`. `feature_study_figure` and `plot_feature_study` of
  `scripts/ode_benchmark_plots.jl` draw the errors against the work.
  `scripts/ode_benchmark.jl` holds the final times of its core study in `CORE_FINAL_TIMES`, which
  `scripts/ode_benchmark_autodiff.jl` reads too. Nothing public of the package changes.
  `test/integration/ode_benchmark_features.jl` tests the script.
