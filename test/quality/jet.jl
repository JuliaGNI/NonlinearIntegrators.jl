# JET optimisation analysis of the Newton hot path.
#
# The entry points are the six `residual!` cases (the four shallow-net cases of
# `scripts/jet_residual.jl`, `DenseNet`, and `TemporalELM`), analysed at the concrete argument types that
# `probe` builds. One line per entry point and element type that a test calls `residual!`
# with directly: only the `@allocated` and `@inferred` calls in
# `inference_and_allocations.jl`, at `Float64`. The `Float32` and `Float16` runs of
# `nvi/network_integrators_unit.jl` reach `residual!` only through `integrate`, so they get no line.

using Test
using JET
using NonlinearIntegrators
using QuadratureRules
using GeometricIntegratorsBase
using GeometricProblems.HarmonicOscillator
using GeometricIntegratorsBase: solutionstep, nlsolution, residual!, initial_guess!, current
using GeometricSolutions: timesteps

const JET_WORKS = isdefined(JET, :JET_AVAILABLE) ? JET.JET_AVAILABLE : JET.JET_LOADABLE

relu_k(k::Int = 3) = x -> max(zero(x), x)^k

function residual_types(make)
    prob = HarmonicOscillator.lodeproblem([0.5], [0.0]; timespan = (0.0, 0.2), timestep = 0.1)
    m = make()
    int = m isa TemporalELM ?
          GeometricIntegrator(prob, m; max_iterations = 100) :
          GeometricIntegrator(prob, m; regularization_factor = 1e-5, max_iterations = 100)
    sol = GeometricIntegratorsBase.GeometricSolution(prob)
    ss = solutionstep(int, sol[0])
    GeometricIntegratorsBase.reset!(ss, timesteps(sol)[1])
    s = current(ss)
    params = GeometricIntegratorsBase.parameters(prob)
    initial_guess!(s, nothing, params, int)
    x = nlsolution(int)
    return typeof.((similar(x), x, s, params, int))
end

const QUAD = QuadratureRules.GaussLegendreQuadrature(Float64, 8)
const KW = (; show_status = false, bias_interval = [-pi, pi], dict_amount = 400)

symbolic_basis() = ShallowNetBasis{Float64}(relu_k(3), 4)
autodiff_basis() = ShallowNetBasis{Float64}(relu_k(3), 4; symbolic = false)
densenet_basis() = DenseNetBasis{Float64}(tanh, 3, 3)

const CASES = [
    ("ShallowNet", () -> ShallowNet(symbolic_basis(), QUAD; KW...)),
    ("ShallowNetReversible", () -> ShallowNetReversible(symbolic_basis(), QUAD; KW...)),
    ("ShallowNetAutodiff", () -> ShallowNetAutodiff(autodiff_basis(), QUAD; KW...)),
    ("ShallowNetAutodiffReversible",
        () -> ShallowNetAutodiffReversible(autodiff_basis(), QUAD; KW...)),
    ("DenseNet", () -> DenseNet(densenet_basis(), QUAD; training_epochs = 20)),
    ("TemporalELM", () -> TemporalELM(QUAD; features = :chebykan, nfeatures = 6))
]

if !JET_WORKS
    @test_skip "JET does not work on this Julia version"  # aviatesk/JET.jl#681
else
    @testset "residual! $name" for (name, make) in CASES
        types = residual_types(make)
        tm = (NonlinearIntegrators,)
        @test isempty(JET.get_reports(JET.report_opt(residual!, types; target_modules = tm)))
    end
end
