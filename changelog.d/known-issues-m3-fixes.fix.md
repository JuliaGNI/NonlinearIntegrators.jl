- **`ShallowNet` `TrainingMethod` trains at the working element type.** `initial_params!` passes
  `eltype(network_inputs)` to `AbstractNeuralNetworks.NeuralNetwork` via `shallownet_training_fit`,
  so `Float32` runs fit a `Float32` network instead of promoting the seeding fit to `Float64`.
- **`densenet_training_fit`, `mae_loss`, and `ShallowNetAutodiff` consistency fixes.**
  `densenet_training_fit` passes the bare network `NN` rather than the `NeuralNetwork` wrapper to
  `mae_loss`, `mae_loss` removes the unused `λ` boundary-penalty keyword, and
  `ShallowNetAutodiff`'s `update_solution!` initialises its accumulator with `zero(DT)`.
- **Documentation and benchmark script fixes.** Docstrings and documentation clarify
  `TrainingMethod` early-exit behaviour in `ShallowNet` versus `DenseNet`, state that
  `SharedMirrorPairs` shares output weights only in the OGA seed while
  `ShallowNetAutodiffReversible` treats all `S` output weights as independent unknowns in the step
  solve, and describe `ShallowNetBasis(; symbolic = false)` as zero-allocation construction.
  `scripts/default_tolerance_floor.jl` builds `NestedSymbolicBasis` with flat initial weight
  vectors so its `VISE` and `VISEpert` families run, and `benchmark/compare_float16_activations.jl`
  reports its `Newton/Backtracking` strategy accurately.
