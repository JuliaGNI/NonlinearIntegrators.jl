# NonlinearIntegrators.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaGNI.github.io/NonlinearIntegrators.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaGNI.github.io/NonlinearIntegrators.jl/dev/)
[![Build Status](https://github.com/JuliaGNI/NonlinearIntegrators.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaGNI/NonlinearIntegrators.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaGNI/NonlinearIntegrators.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaGNI/NonlinearIntegrators.jl)

**NonlinearIntegrators.jl** is an affiliated package in the
[GeometricIntegrators.jl](https://github.com/JuliaGNI/GeometricIntegrators.jl) ecosystem. Built on
[GeometricIntegratorsBase.jl](https://github.com/JuliaGNI/GeometricIntegratorsBase.jl), it provides
structure-preserving variational integrators that generalise continuous Galerkin methods from
polynomial bases to nonlinear and adaptive ansatz functions for Lagrangian mechanical systems
(`AbstractProblemIODE`).

## Integrator Families

- **Neural-network variational integrators** (`NetworkIntegratorMethod <: LODEMethod`), built on
  [AbstractNeuralNetworks.jl](https://github.com/JuliaGNI/AbstractNeuralNetworks.jl),
  [SymbolicNeuralNetworks.jl](https://github.com/JuliaGNI/SymbolicNeuralNetworks.jl),
  [GeometricSolvers.jl](https://github.com/JuliaGNI/GeometricSolvers.jl), and
  [GeometricOptimizers.jl](https://github.com/JuliaGNI/GeometricOptimizers.jl):
  - Single-hidden-layer `ShallowNetMethod` variants: `ShallowNet`, `ShallowNetAutodiff`,
    `ShallowNetReversible`, and `ShallowNetAutodiffReversible` with `ShallowNetBasis`.
  - Three-layer `DenseNetMethod`: `DenseNet` with `DenseNetBasis`.
- **Orthogonal Greedy Algorithm (OGA) and parameter seeding**: integrator-agnostic greedy
  approximation (`oga_fit`, `OGA`, `OGA1d`, `OGA1dNormalized`, `OGA1dStable`, `OGA2d`, `OGASphere`,
  `OGA1dNormalEquations`) with configurable dictionaries (`BiasGrid1d`, `WeightBiasGrid2d`,
  `AngularGrid`, `Refined`), selection rules (`RawProjection`, `NormalizedProjection`,
  `OrthogonalProjection`), least-squares fits (`WeightedQR`, `IncrementalQR`, `PivotedQR`,
  `TruncatedSVD`, `NormalEquationsFit`), and symmetry options (`NoSymmetry`, `MirrorPairs`,
  `SharedMirrorPairs`), alongside `LSGD`, `TrainingMethod`, and `IntegratorExtrapolation`.
- **Symbolic-expression variational integrator (`VISE`)**: variational integration on a
  user-supplied symbolic ansatz (`NestedSymbolicBasis`) differentiated with Symbolics.jl.
- **Free-knot spline and temporal ELM variational integrators**: `FreeKnotSpline` (cubic spline
  with free interior knots per step solved by action descent and Newton's method) and `TemporalELM`
  (`TemporalELMBasis`, `TEMPORAL_ELM_FEATURES`) for symplectic variational integration on an
  orthonormalised bubble ELM feature basis.
- **Explicit splitting of a sum of ridge functions**: `RidgeSplitting` integrates an `HODEProblem`
  whose Hamiltonian is a finite sum of ridge functions, separable or not, by composing the exact
  flows of the ridges. It is explicit and symplectic.
- **Trajectory diagnostics and optional Makie plotting**: continuous inter-step trajectory
  reconstruction (`continuous_solution`, `Trajectory`, `relative_invariant_error`,
  `coarse_grid_error`, and figure naming helpers), plus the `NonlinearIntegrators.Diagnostics`
  plotting API (`plot_theme`, `plot_solution`, `plot_convergence`, `figures`) provided by the
  `NonlinearIntegratorsPlots` package extension when `Makie` is loaded.

## Installation

NonlinearIntegrators.jl requires Julia 1.13 or later. Install it from the Julia Pkg REPL:

```julia-repl
pkg> add NonlinearIntegrators
```

Or from Julia:

```julia
using Pkg
Pkg.add("NonlinearIntegrators")
```

To enable the plotting methods in `NonlinearIntegrators.Diagnostics`, load a Makie backend such as
`CairoMakie` alongside `NonlinearIntegrators`.

## Quick Start

The example below solves the harmonic oscillator `LODEProblem` from
[GeometricProblems.jl](https://github.com/JuliaGNI/GeometricProblems.jl) using `ShallowNet`.
Install the example dependencies alongside `NonlinearIntegrators`:

```julia-repl
pkg> add NonlinearIntegrators GeometricIntegrators QuadratureRules GeometricProblems
```

Then run:

```julia
using NonlinearIntegrators
using GeometricIntegrators
using QuadratureRules
using GeometricProblems.HarmonicOscillator

# Define the Lagrangian problem
prob = HarmonicOscillator.lodeproblem(
    [1.0], [0.0];
    timespan = (0.0, 10.0), timestep = 0.1)

# Build the basis and quadrature rule
relu3(x) = max(zero(x), x)^3
basis = ShallowNetBasis{Float64}(relu3, 4)
quad = GaussLegendreQuadrature(Float64, 5)

# Construct the integrator
method = ShallowNet(basis, quad;
    bias_interval = [-π, π],
    dict_amount = 400)

# Integrate
sol, _ = integrate(prob, method)
```

## Documentation and Related Packages

- **Documentation**: read the
  [stable documentation](https://JuliaGNI.github.io/NonlinearIntegrators.jl/stable/) for the latest
  release, or the [development documentation](https://JuliaGNI.github.io/NonlinearIntegrators.jl/dev/)
  for the `main` branch.
- **Related packages**:
  - [GeometricIntegrators.jl](https://github.com/JuliaGNI/GeometricIntegrators.jl)
  - [GeometricIntegratorsBase.jl](https://github.com/JuliaGNI/GeometricIntegratorsBase.jl)
  - [AbstractNeuralNetworks.jl](https://github.com/JuliaGNI/AbstractNeuralNetworks.jl)
  - [SymbolicNeuralNetworks.jl](https://github.com/JuliaGNI/SymbolicNeuralNetworks.jl)
  - [GeometricOptimizers.jl](https://github.com/JuliaGNI/GeometricOptimizers.jl)
  - [GeometricSolvers.jl](https://github.com/JuliaGNI/GeometricSolvers.jl)

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and git
hooks.
