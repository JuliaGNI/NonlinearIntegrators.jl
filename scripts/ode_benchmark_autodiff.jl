# The core run of the ODE benchmark for `ShallowNetAutodiff` and `ShallowNetAutodiffReversible` on
# 4 and 8 Gauss–Legendre nodes, with and without the shift of the Newton matrix.
#
#   julia --project=scripts scripts/ode_benchmark_autodiff.jl <directory> [problem …]
#
# Each problem has 8 rows: the two methods, `R` = 4 and 8 nodes, and `μ` = 0 and 1e-5 for the
# `regularization_factor`. All rows use ReLU³ with `S = 4` neurons and the default seed and
# tolerance. The default problems are the ten of the core study, with their final times in
# `CORE_FINAL_TIMES`. The step and the cap on the iterations are those of `run_study_core`.
#
# The script writes one record per row and the table `summary_autodiff.md`, all into `<directory>`.
# The table gives the outcome of each row and ranks none.

include(joinpath(@__DIR__, "ode_benchmark.jl"))

function run_autodiff_nodes(dir::String, problems = first.(CORE_FINAL_TIMES))
    final_times = Dict(CORE_FINAL_TIMES)
    unknown = setdiff(problems, keys(final_times))
    isempty(unknown) || throw(ArgumentError("no core run for $(join(unknown, ", ")); " *
                        "the problems are $(join(first.(CORE_FINAL_TIMES), ", "))"))
    mkpath(dir)
    catalog, _ = build_ode_problem_catalog()
    basis = get_shallownet_basis(:relu3, 4; symbolic = false)
    ref_cache = Dict{Any, Any}()
    recs = Any[]
    for pid in problems,
        (M, family, name) in ((ShallowNetAutodiff, :shallownet_ad, "ShallowNetAD"),
            (ShallowNetAutodiffReversible, :shallownet_ad_rev, "ShallowNetADRev")),
        R in (4, 8),
        (μ, μ_tag) in ((0.0, "0"), (1e-5, "1e-5"))
        sp = catalog[pid]
        # the script records an outcome and expects none, so it accepts both
        push!(recs,
            run_ode_case(sp, "autodiff-$(pid)-$(nameof(M))-R$(R)-mu$(μ_tag)", family,
                "$(name) ReLU³ (S=4, R=$(R), μ=$(μ_tag))",
                () -> M(basis, GaussLegendreQuadrature(R); dict_amount = 400);
                T = final_times[pid], h = sp.default_h,
                solver_kwargs = (
                    regularization_factor = μ, max_iterations = sp.D >= 4 ? 40 : 120),
                ref_cache, runs_dir = dir, expected_status = :ok_or_unconverged))
    end
    write_summary_markdown(joinpath(dir, "summary_autodiff.md"),
        "The Autodiff Pair with 4 and 8 Gauss–Legendre Nodes (Core Runs)", recs)
    return recs
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("usage: ode_benchmark_autodiff.jl <directory> [problem …]")
    length(ARGS) == 1 ? run_autodiff_nodes(ARGS[1]) :
    run_autodiff_nodes(ARGS[1], Symbol.(ARGS[2:end]))
end
