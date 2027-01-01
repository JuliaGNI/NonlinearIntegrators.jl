- **The package requires GeometricIntegratorsBase 0.9, whose splitting methods `RidgeSplitting`
  composes.** `RidgeSplitting` takes any `AbstractSplittingMethod` of GeometricIntegratorsBase.jl,
  so the package loads without GeometricIntegrators.jl; a program that also loads
  GeometricIntegrators.jl, for its integrators or for splitting methods such as `TripleJump()`,
  needs a release of it on GeometricIntegratorsBase 0.9. The weights of the stages have the real
  floating-point type of the matrix of directions, so a run in `BigFloat` with a `BigFloat` matrix
  has the precision of `BigFloat`. A matrix and an initial condition of dual numbers of
  ForwardDiff.jl give the derivative of a run with respect to the directions.
- **`RidgeSplitting` evaluates no vector field of the problem and answers `issymmetric`.** A run
  skips the extrapolation of the history and the evaluation of `v` and `f` at each step, which the
  method does not read. `issymmetric` gives the answer of the splitting method, such as `true` for
  `Strang()` and `false` for `LieA()`.
