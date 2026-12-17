# Single-command driver to regenerate all ODE benchmark studies, allocation hotspot
# audits, Markdown summary tables, and CairoMakie figures into
# `runs/ode-benchmark/` and `results/ode-benchmark/` (override via keyword arguments).
#
# Run with `--project=scripts`:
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

    run_tag(:selfcheck)
    run_tag(:perf; runs_dir, results_dir)
    run_allocation_hotspot_audit(; runs_dir, results_dir)
    run_tag(:hybrid; runs_dir, results_dir, ref_cache)
    run_tag(:structure; runs_dir, results_dir, ref_cache)
    run_tag(:convergence; runs_dir, results_dir, ref_cache)
    run_tag(:activations; runs_dir, results_dir, ref_cache)
    run_tag(:core; runs_dir, results_dir, ref_cache)
    generate_all_ode_figures(; runs_dir, results_dir, figures_dir)
    return 0
end
