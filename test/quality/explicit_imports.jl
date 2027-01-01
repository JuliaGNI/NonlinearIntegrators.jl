using CairoMakie
using ExplicitImports
using NonlinearIntegrators
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :IODEIntegratorCache,  # GeometricIntegratorsBase
    :LODEMethod,           # GeometricIntegratorsBase
    :HODEMethod,           # GeometricIntegratorsBase
    :iguess,               # GeometricIntegratorsBase
    :method               # GeometricIntegratorsBase
)

const NON_PUBLIC_QUALIFIED = (
    :CacheType,                   # GeometricIntegratorsBase
    :Integrators,                 # GeometricIntegrators
    :coefficients,                # GeometricIntegrators.Integrators
    :components!,                 # GeometricIntegratorsBase
    :default_options,             # GeometricIntegratorsBase
    :initial_guess!,              # GeometricIntegratorsBase
    :initialize!,                 # GeometricIntegratorsBase
    :isfatal,                     # GeometricIntegratorsBase
    :residual!,                   # GeometricIntegratorsBase
    :increase_iteration_number!,  # GeometricOptimizers
    :isconverged,                 # GeometricOptimizers
    :iteration_number,            # GeometricOptimizers
    :solver_step!,                # GeometricOptimizers
    :status,                      # GeometricOptimizers
    :EquationSetFunction,         # SymbolicNeuralNetworks
    :InPlaceBatchedFunction,      # SymbolicNeuralNetworks
    :Jacobian,                    # SymbolicNeuralNetworks
    :symbolic_parameter_gradient, # SymbolicNeuralNetworks
    :derivative,                  # ForwardDiff, SymbolicNeuralNetworks
    :gradient!,                   # ForwardDiff
    :hessian!,                    # ForwardDiff
    :jacobian                    # ForwardDiff
)

const PLOTS_EXT_NON_PUBLIC_IMPORTS = (
    :dimension,  # NonlinearIntegrators
)

const PLOTS_EXT_NON_PUBLIC_QUALIFIED = (
    :wong_colors,  # Makie
)

# `test_explicit_imports(NonlinearIntegrators; ...)` also walks extensions already loaded
# in the worker process, so the root call merges the extension ignore tuples.
test_explicit_imports(NonlinearIntegrators;
    # NonlinearIntegrators uses blanket `using` across its dependencies.
    no_implicit_imports = false,
    all_explicit_imports_are_public = (;
        ignore = (NON_PUBLIC_IMPORTS..., PLOTS_EXT_NON_PUBLIC_IMPORTS...)),
    all_qualified_accesses_are_public = (;
        ignore = (NON_PUBLIC_QUALIFIED..., PLOTS_EXT_NON_PUBLIC_QUALIFIED...)))

const PLOTS_EXT = Base.get_extension(NonlinearIntegrators, :NonlinearIntegratorsPlots)
@test PLOTS_EXT isa Module
test_explicit_imports(PLOTS_EXT;
    # NonlinearIntegratorsPlots uses blanket `using Makie`.
    no_implicit_imports = false,
    all_explicit_imports_are_public = (; ignore = PLOTS_EXT_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = PLOTS_EXT_NON_PUBLIC_QUALIFIED))
