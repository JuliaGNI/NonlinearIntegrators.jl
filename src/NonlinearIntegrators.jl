module NonlinearIntegrators

using GeometricEquations
using GeometricIntegratorsBase
import GeometricEquations: problem
import GeometricIntegratorsBase: default_solver, initsolver, CacheDict,
                                 cache, default_iguess, iguess, method,
                                 nlsolution, IODEIntegratorCache, LODEMethod, HODEMethod
import GeometricBase
import GeometricBase: AbstractProblem, datatype, ntime, initialtime, timestep
using GeometricSolutions: GeometricSolution

using QuadratureRules
using CompactBasisFunctions
# `basis`, `nbasis` and `nnodes` are extended for the bases *and* for the methods, from
# several files. Import them so that a bare definition anywhere extends the one generic
# function per name rather than silently creating a shadowing NonlinearIntegrators.nbasis —
# which is what turned every internal `nbasis(method(int))` call site into a MethodError.
# `basis` and `nnodes` are declared method-free in GeometricBase and extended by both
# CompactBasisFunctions and QuadratureRules; `nbasis` belongs to CompactBasisFunctions.
import GeometricBase: basis, nnodes
import CompactBasisFunctions: nbasis
# No `using Zygote`: the one call site (the velocity of the hand-written ansatz in
# `ShallowNetAutodiff`/`ShallowNetAutodiffReversible`) was reverse-mode differentiating a
# scalar ℝ→ℝ function and has been switched to the `ForwardDiff.derivative` that was already
# defined alongside it. Zygote is still reachable transitively through the optimizer stack;
# it is just no longer a direct dependency of this package.
using Random
using Statistics
using StaticArrays
# The step solve of the network integrators and of `VISE`, which GeometricIntegratorsBase declares
# public: it solves a step with the integrator's GeometricSolvers solver and returns its status.
using GeometricIntegratorsBase: solve_step!
# `import`, not `using`: `GeometricOptimizers.Newton` is an `OptimizerMethod`, a different type
# from `GeometricSolvers.Newton`, and it is exported. A blanket `using` would put an unrelated
# `Newton` in scope. `import` introduces no name at all, so every optimizer call site says
# `GeometricOptimizers.`; `update!` is GeometricBase's generic, and the one `solve!` call is
# qualified so that it reads as the optimizer's, next to the rest of the seeding code.
import GeometricOptimizers
# `import`, for the same reason: `GeometricSolvers.Newton`, the default solver of the network
# integrators and of `VISE`, is a second `Newton`.
import GeometricSolvers
using SymbolicNeuralNetworks
using AbstractNeuralNetworks
# The parameter container lives in `NeuralNetworkParameters` as of `AbstractNeuralNetworks` 0.7,
# under the name `NetworkParameters`. `NetworkParameters` is the only name taken unqualified,
# because it appears in type annotations where a module prefix would only add noise. Everything
# else this package uses from there — `params`, and the `flatten`/`unflatten`/`unflatten!` trio
# the training loops flatten a network with — is called qualified, for the same reason `solve!`
# is above: they are names generic enough that the reader has to be told whose they are. The
# module itself is therefore listed alongside the type, since `using M: x` alone does not bind
# `M`.
using NeuralNetworkParameters: NeuralNetworkParameters, NetworkParameters
using LinearAlgebra
using ForwardDiff
# `import`, not `using`: only the splitting methods are needed, for `RidgeSplitting`, and every
# call site says `GeometricIntegrators.`, as GeometricIntegrators exports many integrator names.
import GeometricIntegrators

include("methods.jl")
export ShallowNetMethod, DenseNetMethod, NetworkIntegratorMethod
export IntegratorExtrapolation
export InitialParametersMethod, TrainingMethod, LSGD

include("nvi/utilities.jl")

# Orthogonal Greedy Algorithm. The core (dictionaries, selection rules, fits and the
# greedy loop) is integrator-agnostic and comes first; the per-integrator adapters have
# to come after the integrator definitions, since they dispatch on them.
include("oga/numerics.jl")
include("oga/fits.jl")
include("oga/selection.jl")
include("oga/dictionaries.jl")
include("oga/types.jl")
include("oga/greedy.jl")
export OGA, OGA1d, OGA1dNormalized, OGA1dStable, OGA2d, OGASphere, OGA1dNormalEquations
export OGADictionary, BiasGrid1d, WeightBiasGrid2d, AngularGrid, Refined
export OGASelection, RawProjection, NormalizedProjection, OrthogonalProjection
export OGAFit, WeightedQR, IncrementalQR, PivotedQR, TruncatedSVD, NormalEquationsFit
export OGASymmetry, NoSymmetry, MirrorPairs, SharedMirrorPairs
export oga_fit, OGAResult, oga_label

# Fields, accessors, traits, cache supertype and the shared step/solve machinery that all
# five network integrators have in common. Comes after `oga/types.jl`, whose `OGA1d()` is
# the default `initial_guess_method` in the core constructor.
include("nvi/network_integrator_core.jl")
export NetworkIntegratorCore, NetworkIntegratorCache

include("nvi/network_basis_core.jl")
export NetworkBasisCore

include("nvi/network_basis.jl")
export NetworkBasis, AbstractDenseNetBasis, AbstractShallowNetBasis
export has_symbolic_derivatives

include("nvi/densenet_basis.jl")
export DenseNetBasis

include("nvi/shallownet_basis.jl")
export ShallowNetBasis

# The Lux and vector-valued network variants, and the BSpline bases and integrators, are
# retired: they live under `obsolete/` and are not part of the package.

include("nvi/shallownet.jl")
include("nvi/densenet.jl")
export ShallowNet, DenseNet

include("nvi/shallownet_autodiff.jl")
export ShallowNetAutodiff

include("nvi/shallownet_reversible.jl")
include("nvi/shallownet_autodiff_reversible.jl")
export ShallowNetReversible, ShallowNetAutodiffReversible

# The OGA seeds for the four integrators above, plus the original-paper reference.
include("oga/adapters.jl")
include("oga/normal_equations.jl")

# Variational integrators with a symbolic expression as the ansatz.
using Symbolics
include("vise/vise_basis.jl")
include("vise/vise.jl")
export VISE, NestedSymbolicBasis

# A variational integrator on a cubic spline with free knots, solved by descent on the action.
include("free_knot/free_knot_spline.jl")
export FreeKnotSpline

# Variational ODE integrator on a fixed, orthonormalised bubble ELM feature basis.
include("elm/temporal_elm_basis.jl")
include("elm/temporal_elm.jl")
export TemporalELMBasis, TemporalELM, TEMPORAL_ELM_FEATURES

# Explicit splitting of a sum of ridge functions into their exact flows: a SympNet whose weights
# are read off from the Hamiltonian.
include("splitting/ridge_splitting.jl")
export RidgeSplitting

# The plotting API. The data layer — `continuous_solution`, `Trajectory`, the error reductions —
# and the figure naming scheme are implemented in `src/` rather than in the extension because
# neither is plotting: every caller of a network or symbolic integrator needs them, whether or not
# it goes on to draw anything, and the naming has to be reachable from both the extension that
# names a figure and the script that finds that figure's archive. The three `plot_*` stubs get
# their methods in `ext/NonlinearIntegratorsPlots.jl`, which loads together with `Makie`.
include("plots.jl")

# The linear reference integrator this package used to carry, `CGVINodal` — continuous
# Galerkin on a nodal basis — now lives in GeometricIntegrators alongside `CGVI`, which is where
# a linear variational integrator belongs (JuliaGNI/GeometricIntegrators.jl#219). Reach it as
# `GeometricIntegrators.CGVINodal`, from v0.18.3 on.
end
