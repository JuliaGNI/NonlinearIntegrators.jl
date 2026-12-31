using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "JET" include("quality/jet.jl")
    @safetestset "Interface conformance" include("quality/interface.jl")
    @safetestset "Basis smoke" include("integration/bases_smoke.jl")
    @safetestset "Method smoke" include("integration/methods_smoke.jl")
    @safetestset "Documentation example" include("integration/documentation_example.jl")
    @safetestset "Parameter flattening" include("nvi/parameter_flattening_unit.jl")
    @safetestset "DenseNet seeding loops" include("nvi/densenet.jl")
    @safetestset "OGA kernels" include("oga/oga_kernels.jl")
    @safetestset "VISE" include("vise/vise_unit.jl")
    @safetestset "NestedSymbolicBasis" include("vise/nested_symbolic_basis.jl")
    @safetestset "Scripts archives" include("integration/scripts_archives_tests.jl")
    @safetestset "Inference and allocations" include("quality/inference_and_allocations.jl")
    @safetestset "Plots" include("plots.jl")
    @safetestset "ShallowNet accuracy" include("integration/shallownet_accuracy.jl")
    @safetestset "ReLU³ CGVI collapse" include("integration/relu3_cgvi_collapse.jl")
    @safetestset "Reversible variational gradient" include("nvi/reversible_variational_gradient.jl")
    @safetestset "Sub-step predictor" include("nvi/network_integrator_core.jl")
    @safetestset "Ensemble members" include("integration/ensemble.jl")
    @safetestset "TemporalELM" include("elm/temporal_elm_unit.jl")
    @safetestset "RidgeSplitting" include("splitting/ridge_splitting_unit.jl")
end
if "slow" in GROUPS
    @safetestset "Network integrators" include("nvi/network_integrators_unit.jl")
    @safetestset "Dispatch variants" include("nvi/dispatch_variants_unit.jl")
    @safetestset "FreeKnotSpline" include("free_knot/free_knot_spline_unit.jl")
    @safetestset "Step outcome" include("integration/step_outcome.jl")
    @safetestset "ODE features" include("integration/ode_features.jl")
    @safetestset "ODE benchmark features" include("integration/ode_benchmark_features.jl")
end
