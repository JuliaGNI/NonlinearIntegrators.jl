
# NonlinearIntegrators.jl

**NonlinearIntegrators.jl** provides structure-preserving variational integrators for
Lagrangian mechanical systems whose ansatz is a neural network rather than a polynomial.
The package is built on top of [GeometricIntegratorsBase.jl](https://github.com/JuliaGNI/GeometricIntegratorsBase.jl)
and accepts any `AbstractProblemIODE` (implicit ODE in Lagrangian form).

## Abstract type hierarchy

Every integrator is a subtype of `NetworkIntegratorMethod <: LODEMethod`. Two families
are provided:

- **`ShallowNetMethod`** — single-hidden-layer ansatz. Includes `ShallowNet`,
  `ShallowNetAutodiff`, `ShallowNetReversible`, and `ShallowNetAutodiffReversible`. All use the
  Orthogonal Greedy Algorithm to initialise the network weights at each step, configured
  through `initial_guess_method`, `OGA1d()` by default. See [`OGA`](@ref) and the *Orthogonal
  Greedy Algorithm* section of this manual for the dictionary, selection and fit variants and when
  to reach for each.

- **`DenseNetMethod`** — three-layer dense-network ansatz. The only implementation is
  `DenseNet`, which uses `LSGD` (Least Square Gradient Descent) for parameter initialisation.

The initial trajectory used to warm-start the Newton solve is controlled by
`initial_trajectory_method`: `IntegratorExtrapolation` (default — integrates a
sub-problem with `ImplicitMidpoint`), `HermiteExtrapolation`, or `NoExtrapolation`.
`HermiteExtrapolation` takes the trajectory from the initial guess of the integrator, so it needs
`initialguess = HermiteExtrapolation()` as a keyword of `integrate` or `GeometricIntegrator`, which
throws an `ArgumentError` without it.

## Getting started

For most applications, `ShallowNet` with the default settings is the best
starting point. Below is a minimal example using the built-in Harmonic Oscillator
problem from [GeometricProblems.jl](https://github.com/JuliaGNI/GeometricProblems.jl).

```julia
using NonlinearIntegrators
using GeometricIntegrators
using QuadratureRules
using GeometricProblems.HarmonicOscillator

# 1. Define the problem
prob = HarmonicOscillator.lodeproblem(
    [1.0], [0.0];
    timespan = (0.0, 10.0), timestep = 0.1)

# 2. Build the basis and quadrature rule
relu3(x) = max(zero(x), x)^3
basis  = ShallowNetBasis{Float64}(relu3, 4)
quad   = GaussLegendreQuadrature(Float64, 5)

# 3. Construct the integrator
method = ShallowNet(basis, quad;
    bias_interval = [-π, π],
    dict_amount   = 400)

# 4. Integrate
sol, _ = integrate(prob, method)
```

With a smooth activation such as `tanh`, the step solves can stop at a residual above the
tolerance, and `sol.retcode` then shows a value other than `Success`.

## API reference

```@autodocs
Modules = [NonlinearIntegrators]
```

### Plotting

The figure functions live in the `Diagnostics` submodule rather than at the top level, because
`plot_solution` and `plot_convergence` are names `GeometricProblems` already exports — see the
`NonlinearIntegrators.Diagnostics` docstring below.

The methods behind these are in the `NonlinearIntegratorsPlots` extension, and `docs/Project.toml`
carries no Makie backend, so what is rendered here is the interface each one promises.

```@autodocs
Modules = [NonlinearIntegrators.Diagnostics]
```

```@meta
CurrentModule = NonlinearIntegrators
```
