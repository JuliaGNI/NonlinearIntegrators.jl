# The residual floor of the Newton solve of `TemporalELM`, and a run at a given `f_abstol`: the
# measurement behind its default `f_abstol` (`default_options` in `src/elm/temporal_elm.jl`).
#
#     julia --startup-file=no --project=scripts scripts/temporal_elm_tolerance_floor.jl <mode> [f_abstol]
#
# mode: floor   — `f_abstol = 0`, `x_reltol = 0`, no rate test and `max_iterations = 30`, so each
#                 solve iterates on its floor;
#       default — the default options;
#       confirm — the `f_abstol` of the second argument, in units of `eps(T)`, such as `8`.
#
# `TemporalELM` with the features `:chebykan` and `:silu`, `nfeatures = 6` and Gauss–Legendre of 8
# nodes, in `Float64` and `Float32`, on the problems of GeometricProblems that the ODE benchmark
# runs, with its parameters, initial values, time spans and steps.
#
# The residual of every Newton iterate is traced in its 2-norm, through a stopping norm that acts
# as GeometricSolvers' default `L2Norm`. Each case prints the run's `retcode`, the number of steps
# that do not end `SUCCESS`, the largest floor over the steps (the smallest norm of a step's
# iterates) and the largest final norm, both in units of `eps(T)`. The script writes nothing.
#
# The default `f_abstol` of `TemporalELM` is ten times the largest floor that the `floor` mode
# prints, in units of `eps(T)`: the floor scales with `eps(T)`, and the double pendulum sets it.
# `default` ends every step `SUCCESS`, and `confirm 8`, GeometricIntegratorsBase's default, does not.

using Logging
using Printf
using QuadratureRules
using GeometricIntegratorsBase
using GeometricProblems
using NonlinearIntegrators
import NonlinearIntegrators: GeometricSolvers

const MODE = ARGS[1]

# ---- the 2-norm of every iterate --------------------------------------------

struct TraceNorm <: GeometricSolvers.StoppingNorm end
const TRACE = Float64[]
@inline function GeometricSolvers.test_status(::TraceNorm, state, prob, x, Fx, raw, status)
    push!(TRACE, Float64(status.fnorm))
    return status
end

# ---- the problems -------------------------------------------------------------

function problems(::Type{T}) where {T}
    GP = GeometricProblems
    lode(mod, q, p, tend, h, params) = mod.lodeproblem(T.(q), T.(p);
        timespan = (zero(T), T(tend)), timestep = T(h), parameters = map(T, params))
    toda(n, tend, h) = GP.TodaLattice.lodeproblem(
        n, T.(GP.TodaLattice.compute_initial_q(0.3, n)),
        zeros(T, n); timespan = (zero(T), T(tend)), timestep = T(h),
        parameters = (α = T(0.64),))
    [
        ("harmonic_oscillator",
            lode(GP.HarmonicOscillator, [0.5], [0.0], 100, 0.5, (m = 1.0, k = 0.5))),
        ("perturbed_pendulum",
            lode(GP.PerturbedPendulum, [0.5], [0.0], 100, 0.5,
                GP.PerturbedPendulum.default_parameters())),
        ("henon_heiles_qp",
            lode(GP.HenonHeilesPotential, [0.1, 0.1], [0.1, 0.1], 60, 0.5, (λ = 1.0,))),
        ("henon_heiles_chaotic",
            lode(GP.HenonHeilesPotential, [0.0, -0.15], [0.48, 0.25], 60, 0.25, (λ = 1.0,))),
        ("toda_lattice_4", toda(4, 50, 0.5)),
        ("toda_lattice_16", toda(16, 20, 0.25)),
        ("double_pendulum",
            lode(GP.DoublePendulum, GP.DoublePendulum.θ₀, GP.DoublePendulum.p₀, 20, 0.05,
                GP.DoublePendulum.default_parameters())),
        ("morse_oscillator",
            lode(GP.MorseOscillator, [-0.65], [0.0], 60, 0.25,
                (m = 1.0, D = 1.0, a = 1.0, r₀ = 0.0)))]
end

# ---- the options of a mode ----------------------------------------------------

function mode_kw(::Type{T}) where {T}
    MODE == "default" && return (;)
    MODE == "floor" && return (; f_abstol = zero(T), x_reltol = zero(T), rate_test = false,
        max_iterations = 30)
    MODE == "confirm" || throw(ArgumentError("unknown mode $(MODE)"))
    return (; f_abstol = T(parse(Float64, ARGS[2])) * eps(T))
end

# ---- one case -----------------------------------------------------------------

function run_case(prob, features, ::Type{T}) where {T}
    empty!(TRACE)
    bounds = Int[]
    statuses = Any[]
    callback = (run, n, status) -> (push!(bounds, length(TRACE)); push!(statuses, status))
    method = TemporalELM(GaussLegendreQuadrature(T, 8); features, nfeatures = 6)
    sol = first(integrate(prob, method; norm = TraceNorm(), callback, mode_kw(T)...))
    starts = [0; bounds[1:(end - 1)]]
    floors = [minimum(TRACE[(starts[i] + 1):bounds[i]]) for i in eachindex(bounds)]
    nfailed = count(s -> s.code != GeometricSolvers.SUCCESS, statuses)
    return string(sol.retcode), nfailed, length(statuses),
    maximum(floors) / eps(T),
    maximum(s -> Float64(s.fnorm), statuses) / eps(T)
end

Logging.disable_logging(Logging.Warn)
for T in (Float64, Float32), (pname, prob) in problems(T), features in (:chebykan, :silu)
    retcode, nfailed, nsteps, floor, fnorm = run_case(prob, features, T)
    @printf("%-21s %-8s %-7s %-7s retcode=%-8s unconverged=%3d/%3d floor=%6.0f eps final=%6.0f eps\n",
        pname, features, T, MODE, retcode, nfailed, nsteps, floor, fnorm)
    flush(stdout)
end
