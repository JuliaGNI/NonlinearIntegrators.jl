# The outcome of a run of the network integrators, `VISE` and `FreeKnotSpline` on the run of
# GeometricIntegratorsBase: the status of each step reaches the solution's `retcode` and `stats`,
# `on_failure` reaches the run, the stage values of each copied step are recorded before a
# caller's callback sees that step, a run of each ShallowNet family with the default options
# converges to the exact solution within the step error (`ShallowNetAutodiff` in `Float64` does
# not, K53), and `FreeKnotSpline` integrates without a solver.

using Test
using NonlinearIntegrators
include(joinpath(@__DIR__, "..", "helpers", "testsetup.jl"))
# the package's own binding: GeometricSolvers is a dependency of the package, not of the tests
import NonlinearIntegrators: GeometricSolvers

# The `VISE` of `vise/vise_unit.jl`: its ansatz spans the exact solution of the oscillator.
function vise_method(; kwargs...)
    VISE(build_vise_basis(Float64), gauss(Float64, 4),
        [Float64[0.5, sqrt(0.5), 0.0]]; kwargs...)
end

function vise_problem(nsteps)
    HarmonicOscillator.lodeproblem([0.5], [0.0]; timespan = (0.0, 0.1 * nsteps),
        timestep = 0.1, parameters = HarmonicOscillator.default_parameters(Float64))
end

# A record of `n` statuses that no step has written: each entry is `STALLED` with
# `iterations = -1`, which no solve returns, so an entry that the run does not write fails an
# assertion of `SUCCESS` with at least one iteration.
function unwritten_record(::Type{T}, n) where {T}
    S = GeometricSolvers.SolverStatus{T}
    fields = map(fieldnames(S)) do name
        name === :code ? GeometricSolvers.STALLED :
        name === :iterations ? Int32(-1) : zero(fieldtype(S, name))
    end
    fill(S(fields...), n)
end

written_success(s) = s.code == GeometricSolvers.SUCCESS && s.iterations >= 1

@testset "VISE: a converging run" begin
    record = unwritten_record(Float64, 5)
    sol, internal_values, x_list = integrate(vise_problem(5), vise_method(); record)

    @test sol.retcode == ReturnCode.Success
    @test sol.stats.naccept == 5
    @test sol.stats.nnonliniter > 0
    @test length(internal_values) == 5
    @test length(x_list) == 5
    # `record` reaches the run through `integrate` and the `integrate!` override
    @test all(written_success, record)

    # Each entry holds the values of its own step: those of step 2 equal the last entry of a run
    # of two steps, and the entries of steps 1 and 5 differ.
    _, internal_values_2, x_list_2 = integrate(vise_problem(2), vise_method())
    @test internal_values[2] == last(internal_values_2)
    @test x_list[2] == last(x_list_2)
    @test internal_values[1] != internal_values[5]
    @test x_list[1] != x_list[5]
end

@testset "VISE: a capped run" begin
    # The ansatz spans the exact solution, so one Newton step reaches a residual norm of 6e-17 at
    # most, below the default `f_abstol`: `max_iterations = 1` alone converges. With
    # `f_abstol = 0` no step reaches the tolerance, and the cap of one step ends each solve.
    capped = (; max_iterations = 1, f_abstol = 0.0)
    # under the default `on_failure = :warn`, without an exception; the helpers silence the
    # warnings of the run
    sol, internal_values, x_list = integrate(vise_problem(5), vise_method(); capped...)
    @test sol.retcode == ReturnCode.MaxIters
    @test sol.stats.nnonlinconvfail > 0
    # the run goes on under `:warn`, so every step is copied and recorded
    @test sol.stats.naccept == 5
    @test length(internal_values) == 5
    @test length(x_list) == 5

    err = try
        integrate(vise_problem(5), vise_method(); capped..., on_failure = :error)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test err isa ErrorException &&
          startswith(err.msg, "Nonlinear solver failed at timestep n=1")
end

@testset "VISE: a caller's callback sees each step recorded" begin
    steps = Int[]
    recorded = Int[]
    solutions = Int[]
    function count_calls(run, n, status)
        push!(steps, n)
        push!(recorded, length(run.callback.internal_values))
        push!(solutions, length(run.callback.each_step_solution))
    end

    sol, internal_values, x_list = integrate(vise_problem(5), vise_method();
        callback = count_calls)

    @test sol.stats.naccept == 5
    @test steps == 1:5
    @test recorded == 1:5
    @test solutions == 1:5
    @test length(internal_values) == 5
    @test length(x_list) == 5
    @test isconcretetype(eltype(internal_values))
    @test isconcretetype(eltype(x_list))
end

@testset "ShallowNet: a converging run ($T)" for T in TEST_TYPES
    row = NETWORK_INTEGRATORS[1]
    @test row.name == "ShallowNet"

    statuses = Any[]
    recorded = Int[]
    function keep_status(run, n, status)
        push!(statuses, status)
        push!(recorded, length(run.callback.internal_values))
    end

    # the default options: the default `f_abstol` of `ShallowNet` lies above the round-off floor
    # of its residual (K16), so the solve of each step converges
    sol, internal_values = integrate(ho_problem(T), row.make(T);
        regularization_factor = T(1e-5), callback = keep_status)

    @test sol.retcode == ReturnCode.Success
    @test sol.stats.naccept == 2
    @test sol.stats.nnonliniter > 0
    assert_finite_endpoint(sol, T)
    @test length(statuses) == 2
    @test all(s -> s isa GeometricSolvers.SolverStatus{T}, statuses)
    @test recorded == 1:2
    @test length(internal_values) == 2
    @test eltype(internal_values) === Matrix{T}

    # Each entry holds the values of its own step: that of step 1 equals the entry of a run of
    # step 1 alone, and the entries of steps 1 and 2 differ.
    int = GeometricIntegrator(ho_problem(T), row.make(T); regularization_factor = T(1e-5))
    _, internal_values_1 = GeometricIntegratorsBase.integrate!(
        GeometricIntegratorsBase.GeometricSolution(ho_problem(T)), int, 1, 1)
    @test internal_values[1] == only(internal_values_1)
    @test internal_values[1] != internal_values[2]
end

@testset "ShallowNet: the keywords of the run" begin
    row = NETWORK_INTEGRATORS[1]

    # `record` reaches the run through `integrate` and the `integrate!` override
    record = unwritten_record(Float64, 2)
    sol, internal_values = integrate(ho_problem(Float64), row.make(Float64); record)
    @test sol.retcode == ReturnCode.Success
    @test all(written_success, record)

    # `on_failure` reaches the run. The first Newton iterate of each step already meets the
    # default `f_abstol` of `ShallowNet`, so `max_iterations = 1` alone converges; with
    # `f_abstol = 0` no step reaches the tolerance, and the cap of one step ends each solve.
    err = try
        integrate(ho_problem(Float64), row.make(Float64);
            max_iterations = 1, f_abstol = 0.0, on_failure = :error)
        nothing
    catch e
        e
    end
    @test err isa ErrorException &&
          startswith(err.msg, "Nonlinear solver failed at timestep n=1")
    sol, internal_values = integrate(ho_problem(Float64), row.make(Float64);
        max_iterations = 1, f_abstol = 0.0)
    @test sol.retcode ∉ (ReturnCode.Success, ReturnCode.Default)
    @test length(internal_values) == 2
end

# The bound of the error after `n` steps of the step `h` on the oscillator of frequency `ω` and
# amplitude `A`, at the element type `T`. Per step: the phase error of the Galerkin variational
# integrator of degree 3, the degree of the ReLU³ activation of the test methods, whose step map
# on the oscillator is the [3/3] Padé approximant of `exp(iωh)`, `(3!)²/(6!·7!)·(ωh)⁷`; and a
# rounding error of `eps(T)`. Both scale with `A` and add up over the steps; 10 is the margin.
function step_error_bound(::Type{T}, n, h, ω, A) where {T}
    10 * n * A * (factorial(3)^2 / (factorial(6) * factorial(7)) * (ω * h)^7 + eps(T))
end

# Each ShallowNet family runs both steps with its default options, converges, and ends at the
# exact solution within `step_error_bound`. `ShallowNetAutodiff` in `Float64` keeps
# GeometricIntegratorsBase's default `f_abstol`, which lies below the level where its solve stops
# (K53): its run reports the failed line search, and its error lies above the bound.
@testset "$(row.name): a run with the default options ($T)" for row in NETWORK_INTEGRATORS[1:4],
    T in TEST_TYPES

    params = HarmonicOscillator.default_parameters(Float64)
    qref = HarmonicOscillator.exact_solution_q(0.2, 0.5, 0.0, 0.0, params)
    bound = step_error_bound(T, 2, 0.1, params.ω, 0.5)

    sol, _ = integrate(ho_problem(T), row.make(T); regularization_factor = T(1e-5))
    err = abs(Float64(collect(sol.q[:, 1])[end]) - qref)
    if row.name == "ShallowNetAutodiff" && T == Float64
        @test_broken sol.retcode == ReturnCode.Success  # issue #158, KNOWN_ISSUES.md K53
        @test_broken err < bound  # issue #158, KNOWN_ISSUES.md K53
    else
        @test sol.retcode == ReturnCode.Success
        @test err < bound
    end
    @test sol.stats.naccept == 2
end

@testset "FreeKnotSpline: a run without a solver" begin
    params = HarmonicOscillator.default_parameters()
    prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
        timespan = (0.0, 1.0), timestep = 0.5, parameters = params)

    int = GeometricIntegrator(prob, FreeKnotSpline(4))
    @test GeometricIntegratorsBase.solver(int) === nothing
    @test GeometricIntegratorsBase.nlsolution(int) isa Vector{Float64}

    sol = integrate(int)
    @test sol.retcode == ReturnCode.Success
    @test sol.stats.naccept == 2
    @test sol.stats.nnonliniter == 0
    # the bound of `free_knot/free_knot_spline_unit.jl` on this problem, between the cubic step
    # (5.8e-10) and the free-knot step (1e-13)
    qend = collect(sol.q[:, 1])[end]
    qref = HarmonicOscillator.exact_solution_q(1.0, 0.5, 0.0, 0.0, params)
    @test abs(qend - qref) < 1e-12
end
