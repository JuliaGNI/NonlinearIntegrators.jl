# The residual floor of the Newton solve of each network integrator, and a run at a given
# `f_abstol`: the measurement behind the default `f_abstol` of the four ShallowNet families
# (`default_f_abstol` in `src/nvi/network_integrator_core.jl`).
#
#     julia --startup-file=no --project=scripts scripts/default_tolerance_floor.jl <family> <mode> [f_abstol]
#
# family: ShallowNet | ShallowNetReversible | ShallowNetAutodiff | ShallowNetAutodiffReversible |
#         DenseNet | VISE | VISEpert
# mode:   default — the default options;
#         floor   — `f_abstol = 0` and `max_iterations = 2000`, so each solve runs to its floor;
#         confirm — the `f_abstol` of the third argument, "<Float64 value>,<Float32 value>" or one
#                   value for both, or "rel:<ρ>" for `f_reltol = ρ`.
#
# Each family runs in `Float64` and `Float32` on three problems: the harmonic oscillator of the
# test helpers over 2 steps (`ho2`) and over 10 steps (`ho10`), both at the step 0.1, and a
# coupled oscillator over 3 steps (`cho3`); the network families at `regularization_factor` 0 and
# 1e-5. `VISE` has one degree of freedom, so it does not run on the coupled oscillator; `VISEpert`
# is its ansatz started away from the exact solution. The methods and the problems are those of
# `test/helpers/testsetup.jl`, built here so that the script runs in the `scripts/` environment.
#
# The residual of every Newton iterate is traced in its 2-norm, through a stopping norm that
# acts as GeometricSolvers' default `L2Norm`. Each case prints the run's `retcode` and a row per
# step: the step's status, its iterations, its final residual norm, the smallest norm of the
# last 20 iterates (the floor) and the smallest of all. The script writes nothing.
#
# The default `f_abstol` of a ShallowNet family at a precision lies above the largest floor that the
# `floor` mode prints for it at that precision, over the three problems and both shifts; `confirm`
# at those values ends every step `SUCCESS`. The families run with their default seed, `OGA1d()`;
# for `ShallowNetAutodiff` with the seed `OGA1dNormalized()`, see `KNOWN_ISSUES.md` K53.

using Logging
using Printf
using Symbolics: @variables
using QuadratureRules
using GeometricIntegratorsBase
using GeometricProblems.HarmonicOscillator
import GeometricProblems.CoupledHarmonicOscillator
using NonlinearIntegrators
import NonlinearIntegrators: GeometricSolvers

const FAMILY = ARGS[1]
const MODE = ARGS[2]
const MAXIT = 2000

# ---- the 2-norm of every iterate --------------------------------------------

struct TraceNorm <: GeometricSolvers.StoppingNorm end
const TRACE = Float64[]
@inline function GeometricSolvers.test_status(::TraceNorm, state, prob, x, Fx, raw, status)
    push!(TRACE, Float64(status.fnorm))
    return status
end

# ---- the methods ------------------------------------------------------------

relu_k(k::Int = 3) = x -> max(zero(x), x)^k
gauss(::Type{T}, R = 8) where {T} = QuadratureRules.GaussLegendreQuadrature(T, R)

function shallow_kw(::Type{T}) where {T}
    (; show_status = false, bias_interval = [-T(pi), T(pi)], dict_amount = 400)
end

function vise_basis(::Type{T}) where {T}
    @variables tvar
    @variables Wv[1:3]
    VISEBasis{T}([Wv[1] * cos(Wv[2] * tvar + Wv[3])], [Wv], tvar, 1)
end

function make(family, ::Type{T}; kw...) where {T}
    if family == "ShallowNet"
        ShallowNet(ShallowNetBasis{T}(relu_k(3), 4), gauss(T); shallow_kw(T)..., kw...)
    elseif family == "ShallowNetReversible"
        ShallowNetReversible(ShallowNetBasis{T}(relu_k(3), 4), gauss(T);
            shallow_kw(T)..., kw...)
    elseif family == "ShallowNetAutodiff"
        ShallowNetAutodiff(ShallowNetBasis{T}(relu_k(3), 4; symbolic = false), gauss(T);
            shallow_kw(T)..., kw...)
    elseif family == "ShallowNetAutodiffReversible"
        ShallowNetAutodiffReversible(ShallowNetBasis{T}(relu_k(3), 4; symbolic = false),
            gauss(T); shallow_kw(T)..., kw...)
    elseif family == "DenseNet"
        DenseNet(DenseNetBasis{T}(tanh, 3, 3), gauss(T);
            show_status = false, training_epochs = 3, kw...)
    elseif family == "VISE"
        # the ansatz spans the exact solution of the oscillator
        VISE(vise_basis(T), gauss(T, 4), [T[0.5, sqrt(T(0.5)), 0]]; kw...)
    elseif family == "VISEpert"
        VISE(vise_basis(T), gauss(T, 4), [T[0.45, 0.6, 0.1]]; kw...)
    else
        throw(ArgumentError("unknown family $(family)"))
    end
end

# ---- the problems -----------------------------------------------------------

function ho_problem(::Type{T}; tend = T(0.2)) where {T}
    HarmonicOscillator.lodeproblem([T(0.5)], [T(0.0)]; timespan = (T(0.0), tend),
        timestep = T(0.1), parameters = HarmonicOscillator.default_parameters(T))
end

function coupled_problem(::Type{T}) where {T}
    params = (m₁ = T(2), m₂ = T(1), k₁ = T(1.5), k₂ = T(0.3), k = T(0))
    CoupledHarmonicOscillator.lodeproblem(T[0.5, -0.3], T[0.0, 0.4];
        timespan = (T(0), T(0.3)), timestep = T(0.1), parameters = params)
end

function problems(::Type{T}) where {T}
    [("ho2", ho_problem(T)), ("ho10", ho_problem(T; tend = T(1.0))),
        ("cho3", coupled_problem(T))]
end

# ---- the options of a mode ----------------------------------------------------

function mode_kw(::Type{T}) where {T}
    MODE == "default" && return (;)
    MODE == "floor" && return (; f_abstol = zero(T), max_iterations = MAXIT)
    MODE == "confirm" || throw(ArgumentError("unknown mode $(MODE)"))
    a = split(ARGS[3], ",")
    a = length(a) == 1 ? only(a) : (T == Float64 ? a[1] : a[2])
    startswith(a, "rel:") && return (; f_reltol = T(parse(Float64, a[5:end])))
    return (; f_abstol = T(parse(Float64, a)))
end

# ---- one case -----------------------------------------------------------------

function run_case(family, prob, ::Type{T}, μ) where {T}
    empty!(TRACE)
    bounds = Int[]
    statuses = Any[]
    callback = (run, n, status) -> (push!(bounds, length(TRACE)); push!(statuses, status))
    μkw = startswith(family, "VISE") ? (;) : (; regularization_factor = T(μ))
    sol = first(integrate(prob, make(family, T); μkw..., norm = TraceNorm(), callback,
        mode_kw(T)...))
    starts = [0; bounds[1:(end - 1)]]
    steps = map(eachindex(bounds)) do i
        tr = TRACE[(starts[i] + 1):bounds[i]]
        s = statuses[i]
        (; code = string(s.code), iterations = Int(s.iterations),
            fnorm = Float64(s.fnorm),
            floor = minimum(tr[max(1, end - 19):end]), minall = minimum(tr))
    end
    return string(sol.retcode), steps
end

Logging.disable_logging(Logging.Warn)
const ISVISE = startswith(FAMILY, "VISE")
for T in (Float64, Float32), (pname, prob) in problems(T),
    μ in (ISVISE ? (0.0,) : (0.0, 1e-5))
    ISVISE && pname == "cho3" && continue
    try
        retcode, steps = run_case(FAMILY, prob, T, μ)
        @printf("%s %s %s μ=%g %s retcode=%s\n", FAMILY, pname, T, μ, MODE, retcode)
        for (i, s) in enumerate(steps)
            @printf("  step %2d %-28s it=%4d fnorm=%.2e floor(last20)=%.2e min=%.2e\n",
                i, s.code, s.iterations, s.fnorm, s.floor, s.minall)
        end
    catch e
        println("$(FAMILY) $(pname) $(T) μ=$(μ) ERROR ", first(sprint(showerror, e), 300))
    end
    flush(stdout)
end
