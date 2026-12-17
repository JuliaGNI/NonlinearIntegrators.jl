# Single-command driver to regenerate all ODE benchmark studies, allocation hotspot
# audits, Markdown summary tables, and CairoMakie figures into
# `runs/ode-benchmark/` and `results/ode-benchmark/` (override via keyword arguments).
#
# From the shell, the exit status is 0 only when every run ends with status `:ok` or with
# its `expected_status`, and the diagnostic self-checks pass:
#   julia --project=scripts scripts/run_all_ode_benchmarks.jl
#
# From a session started with `--project=scripts`, `run_all_ode()` returns the number of
# runs with an unexpected status:
#   include("scripts/run_all_ode_benchmarks.jl")
#   run_all_ode()

include(joinpath(@__DIR__, "ode_benchmark.jl"))
include(joinpath(@__DIR__, "ode_benchmark_alloc_hotspots.jl"))
include(joinpath(@__DIR__, "ode_benchmark_plots.jl"))

function run_all_ode(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS,
        figures_dir::String = DEFAULT_ODE_FIGURES
)
    mkpath(runs_dir)
    mkpath(results_dir)
    mkpath(figures_dir)
    ref_cache = Dict{Any, Any}()
    rows = Any[]

    run_tag(:selfcheck)
    append!(rows, run_tag(:perf; runs_dir, results_dir).perf_rows)
    append!(rows, run_allocation_hotspot_audit(; runs_dir, results_dir))
    append!(rows, run_tag(:hybrid; runs_dir, results_dir, ref_cache))
    structure = run_tag(:structure; runs_dir, results_dir, ref_cache)
    append!(rows, structure.struct_rows)
    append!(rows, structure.longtime_recs)
    append!(rows, run_tag(:convergence; runs_dir, results_dir, ref_cache))
    append!(rows, run_tag(:activations; runs_dir, results_dir, ref_cache))
    append!(rows, run_tag(:core; runs_dir, results_dir, ref_cache))
    generate_all_ode_figures(; runs_dir, results_dir, figures_dir)

    unexpected = ode_unexpected(rows)
    for r in unexpected
        @error "Unexpected status" r.label r.status r.expected_status r.err_msg
    end
    return length(unexpected)
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(run_all_ode() == 0 ? 0 : 1)
end
