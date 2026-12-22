# The shared layer under every driver in `scripts/`: the option parser, the archive schema helpers,
# the failure reporter and `solver_outcome`, which reads the return code, the failed steps and the
# largest residual of a run.
#
# Tested here rather than by hand-running a driver because the parser is the one gate between a
# mistyped flag and a twenty-minute sweep that runs the wrong thing, and because the schema helpers
# are what let a figure be redrawn from an archive written by an older revision — both are
# properties a driver only exercises after the solves have already been paid for.
#
# Loaded into a module of its own so that the script's globals — `RUNS_DIR`, `RESULTS_DIR`,
# `report`, `banner` — do not land in `Main` beside the rest of the suite.
module ScriptsArchivesTests

using Test
using NonlinearIntegrators
using GeometricIntegrators: VPRKGauss, integrate
using GeometricProblems: PerturbedPendulum
using QuadratureRules: GaussLegendreQuadrature
import Logging

include(joinpath(@__DIR__, "..", "..", "scripts", "archives.jl"))
include(joinpath(@__DIR__, "..", "..", "scripts", "solver_outcome.jl"))

# Ten steps of `method` on a nonlinear problem, without the warnings of its failed solves.
function ten_steps(::Type{T}, method; options...) where {T}
    prob = PerturbedPendulum.lodeproblem(T[0.5], T[0.0];
        timespan = (T(0), T(5)), timestep = T(1 // 2),
        parameters = PerturbedPendulum.default_parameters(T))
    Logging.with_logger(() -> integrate(prob, method; options...), Logging.NullLogger())
end

@testset "scripts/archives.jl" begin
    @testset "parse_arguments" begin
        # The parser writes the output directories as a side effect, so the suite puts them back.
        runs_before, results_before = RUNS_DIR[], RESULTS_DIR[]
        try
            @testset "splits positionals from options" begin
                names, options = parse_arguments(
                    ["ho", "pendulum", "--steps", "1,2,5"], ("--steps",))
                @test names == ["ho", "pendulum"]
                @test options == Dict("--steps" => "1,2,5")
            end

            @testset "positionals may follow an option" begin
                names, _ = parse_arguments(["--steps", "1,2", "ho"], ("--steps",))
                @test names == ["ho"]
            end

            @testset "the common options are accepted everywhere and applied" begin
                names, _ = parse_arguments([
                    "--runs-dir", "/x/runs", "--results-dir", "/x/res"])
                @test isempty(names)
                @test RUNS_DIR[] == "/x/runs"
                @test RESULTS_DIR[] == "/x/res"
            end

            @testset "an unknown option is rejected, not absorbed" begin
                # The failure this replaces: a driver that pushed the flag onto its list of problem
                # names, matched nothing, and then ran the entire sweep.
                @test_throws ArgumentError parse_arguments(["--nonsense", "1"], ("--steps",))
                # A flag another driver knows is still unknown to one that does not declare it.
                @test_throws ArgumentError parse_arguments(["--final-time", "10"])
                @test_throws "--nonsense" parse_arguments(["--nonsense", "1"])
            end

            @testset "an option with no value is rejected" begin
                @test_throws ArgumentError parse_arguments(["--steps"], ("--steps",))
                @test_throws "--steps" parse_arguments(["ho", "--steps"], ("--steps",))
            end
        finally
            RUNS_DIR[], RESULTS_DIR[] = runs_before, results_before
        end
    end

    @testset "option_steps and option_final_time" begin
        @test option_steps(Dict("--steps" => "1,2,5"), (9.0,)) == (1.0, 2.0, 5.0)
        @test option_steps(Dict{String, String}(), (0.5, 0.25)) == (0.5, 0.25)
        @test option_final_time(Dict("--final-time" => "12.5"), 1.0) == 12.5
        @test option_final_time(Dict{String, String}(), 1000.0) == 1000.0
    end

    @testset "archive_kind" begin
        @test archive_kind(Dict{String, Any}("kind" => "solution")) == "solution"
        @test archive_kind(Dict{String, Any}("kind" => "convergence")) == "convergence"

        # An explicit `"kind"` is authoritative: it is read before the series are looked at.
        @test archive_kind(Dict{String, Any}("kind" => "solution",
            "timesteps" => [1.0], "errors" => [[1.0]])) == "solution"

        # Inference, which is what keeps archives written before `"kind"` existed drawable.
        @test archive_kind(Dict{String, Any}("timesteps" => [1.0],
            "errors" => [[1.0]])) == "convergence"
        @test archive_kind(Dict{String, Any}("t" => [0.0], "q" => [0.0],
            "p" => [0.0])) == "solution"

        # Neither shape, and in particular not a partial one.
        @test archive_kind(Dict{String, Any}("label" => "x")) === nothing
        @test archive_kind(Dict{String, Any}("t" => [0.0], "q" => [0.0])) === nothing
        @test archive_kind(Dict{String, Any}("timesteps" => [1.0])) === nothing
    end

    @testset "normalise_schema!" begin
        @testset "the old scalar spelling becomes the current vector one" begin
            data = Dict{String, Any}("figure_window" => 5.0)
            @test normalise_schema!(data) === data
            @test data["windows"] == [5.0]
        end

        @testset "an archive already carrying `windows` is left alone" begin
            data = Dict{String, Any}("figure_window" => 5.0, "windows" => [1.0, 2.0])
            normalise_schema!(data)
            @test data["windows"] == [1.0, 2.0]
        end

        @testset "an archive with neither key gains neither" begin
            data = Dict{String, Any}("stem" => "ho-nvi-h1.0")
            normalise_schema!(data)
            @test !haskey(data, "windows")
        end
    end

    @testset "failure_message" begin
        # The type alone is not enough: these three carry the key, the argument and the value that
        # say which archive failed and why.
        @test occursin("missing", failure_message(KeyError("missing")))
        @test occursin("bad step", failure_message(ArgumentError("bad step")))

        # One line, capped — a `MethodError` prints its whole candidate list, which does not belong
        # in a skip report.
        message = failure_message(MethodError(sin, (nothing,)))
        @test !occursin('\n', message)
        @test length(message) ≤ 161
    end

    @testset "solver_outcome ($T)" for T in (Float32, Float64)
        converged = solver_outcome(ten_steps(T, VPRKGauss(2)))
        @test converged.retcode == "Success"
        @test converged.n_failed == 0
        @test converged.max_residual isa T

        # one Newton iteration ends no step at the zero tolerance
        capped = solver_outcome(ten_steps(T, VPRKGauss(2);
            max_iterations = 1, f_abstol = zero(T)))
        @test capped.retcode == "MaxIters"
        @test capped.n_failed == 10
        @test capped.max_residual > 0

        # a network integrator returns a tuple whose first entry is the solution
        network = ShallowNetAutodiff(ShallowNetBasis{T}(tanh, 2; symbolic = false),
            GaussLegendreQuadrature(T, 4); dict_amount = 40)
        result = ten_steps(T, network; max_iterations = 1, f_abstol = zero(T))
        @test result isa Tuple
        @test solver_outcome(result) === solver_outcome(first(result))
        @test solver_outcome(result).n_failed == 10

        @testset "the residual $residual" for residual in (T(NaN), T(Inf))
            outcome = solver_outcome((; retcode = :Unstable,
                stats = (; naccept = 3, nnonlinconvfail = 1, maxfnorm = residual)))
            @test outcome ===
                  (; retcode = "Unstable", n_failed = 1, max_residual = residual)
        end
    end
end

end # module
