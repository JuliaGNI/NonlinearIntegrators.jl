
using GeometricIntegratorsBase: LODEMethod

"""
    NetworkIntegratorMethod <: LODEMethod

Abstract supertype for all neural-network-based variational integrators in this package.
Every concrete subtype wraps a `NetworkIntegratorCore` under the field `common` and
exposes its fields (basis, quadrature, extrapolation settings, …) via `getproperty`
forwarding, so call sites can write `method.basis`, `method.record_grid_points`, etc.
"""
abstract type NetworkIntegratorMethod <: LODEMethod end

"""
    ShallowNetMethod <: NetworkIntegratorMethod

Abstract supertype for integrators whose ansatz is a single-hidden-layer network:
`ShallowNet`, `ShallowNetAutodiff`, `ShallowNetReversible`, and
`ShallowNetAutodiffReversible`. All take an [`OGA`](@ref) seed as their
`initial_guess_method`, `OGA1d()` by default.
"""
abstract type ShallowNetMethod <: NetworkIntegratorMethod end

"""
    DenseNetMethod <: NetworkIntegratorMethod

Abstract supertype for integrators whose ansatz is a three-layer dense network:
`DenseNet`. Accepts `LSGD` (default) or `TrainingMethod` as its
`initial_guess_method`.
"""
abstract type DenseNetMethod <: NetworkIntegratorMethod end

using GeometricIntegratorsBase: Extrapolation

"""
    IntegratorExtrapolation <: Extrapolation

Initial-trajectory method that seeds the per-step Newton solve by integrating a
short sub-problem with `ImplicitMidpoint` over `extrapolation_substep` sub-steps.
This is the default `initial_trajectory_method` for all network integrators and
usually gives the best convergence.

See also: `NoExtrapolation`, `HermiteExtrapolation` (from `GeometricIntegratorsBase`).
"""
struct IntegratorExtrapolation <: Extrapolation end

"""
    InitialParametersMethod

Abstract supertype for the strategy used to initialise the network weights (parameter
vector) at the start of each time step before the Newton solve.
"""
abstract type InitialParametersMethod end

"""
    TrainingMethod <: InitialParametersMethod

Initialise network parameters by gradient descent (`GeometricOptimizers.Adam` with a
`DecayingStatic` line search) against a mean-absolute-error target built from the extrapolated
trajectory. Applies to both `ShallowNet` and `DenseNet`; controlled by the `training_epochs`
constructor keyword.

`ShallowNet` delegates the run to `GeometricOptimizers.solve!` with `max_iterations =
training_epochs` and has no early exit on the loss value. `DenseNet` runs an explicit epoch loop
of at most `training_epochs` passes and stops early once the loss drops below `5e-8`.
"""
struct TrainingMethod <: InitialParametersMethod end

"""
    LSGD <: InitialParametersMethod

Initialise dense-network parameters with a Lipschitz-SGD step (LSGD). Used as the
default `initial_guess_method` for `DenseNet`.
"""
struct LSGD <: InitialParametersMethod end

# The Orthogonal Greedy Algorithm seeds (`OGA`, its presets `OGA1d`/`OGA2d`/…, and the
# `OGA1dNormalEquations` reference) are also `InitialParametersMethod`s; they live in
# `src/oga/` because they carry a whole subsystem's worth of configuration.
