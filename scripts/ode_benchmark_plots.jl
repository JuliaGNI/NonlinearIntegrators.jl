# CairoMakie overview and per-family figures for the
# `NonlinearIntegrators.jl` ODE benchmark harness.
#
# Reads archived `.jld2` records from `runs/ode-benchmark/` and writes:
# - Multi-panel overview figures (PNG + PDF) to `results/ode-benchmark/`
# - Per-family diagnostic figures (PNG) to `results/ode-benchmark/figures/`
#
# `plot_feature_study` draws the records of `ode_benchmark_features.jl`, which that script passes.

using CairoMakie
using JLD2
using LinearAlgebra
using Printf
using Statistics

const ODE_RUNS_DIR = joinpath(@__DIR__, "..", "runs", "ode-benchmark")
const ODE_RESULTS_DIR = joinpath(@__DIR__, "..", "results", "ode-benchmark")
const ODE_FIGURES_DIR = joinpath(@__DIR__, "..", "results", "ode-benchmark", "figures")

function _safe_pos(x::Real; floor_val::Float64 = 1e-16)
    (!isfinite(x) || x <= 0.0) ? floor_val : max(Float64(x), floor_val)
end

function _load_run(stem::String; runs_dir::String = ODE_RUNS_DIR)
    p = joinpath(runs_dir, stem * ".jld2")
    isfile(p) || return nothing
    return load(p)
end

function _save_both(fig, stem::String; dir::String = ODE_RESULTS_DIR)
    mkpath(dir)
    save(joinpath(dir, stem * ".png"), fig; px_per_unit = 2)
    save(joinpath(dir, stem * ".pdf"), fig)
    return joinpath(dir, stem * ".png")
end

const _FAM_COLORS = Dict{Symbol, Any}(
    :vprk => Makie.wong_colors()[1],
    :cgvi => Makie.wong_colors()[1],
    :temporal_elm => :teal,
    :shallownet => Makie.wong_colors()[2],
    :shallownet_rev => Makie.wong_colors()[3],
    :shallownet_ad => Makie.wong_colors()[4],
    :shallownet_ad_rev => Makie.wong_colors()[5],
    :vise => Makie.wong_colors()[6],
    :hybrid_vise_nn => Makie.wong_colors()[7],
    :free_knot => :purple,
    :densenet => :brown,
    :predictor_im10 => :gray40,
    :rk4 => :black
)

# A run is ok when its status is `:ok` and, for a structure row, every solve of its
# symplecticity and reversibility audits converged. The figures draw a run that is not ok,
# and a missing run, with a hollow marker or an unfilled bar; the legend label of its time
# series ends in "[not ok]", and the overview time series are dotted.
_is_ok(r) = r.status == :ok && get(r, :n_unconverged, 0) == 0

# A performance row is ok when its timed runs also ended `Success`.
_perf_ok(r) = _is_ok(r) && r.retcode == "Success"

_ok_of(m) = !isempty(m) && _is_ok(m[1])

# Scatter `(xs, ys)` in the colour `c` (one colour or one per point): filled where `oks`
# holds, hollow elsewhere. The label goes to one of the two calls only.
function _scatter_ok!(ax, xs, ys, oks, c; label = nothing, kwargs...)
    i, j = findall(oks), findall(!, oks)
    pick(v, k) = v isa AbstractVector ? v[k] : v
    isempty(i) || scatter!(ax, xs[i], ys[i]; color = pick(c, i), label, kwargs...)
    isempty(j) || scatter!(ax, xs[j], ys[j]; color = :transparent,
        strokecolor = pick(c, j), strokewidth = 1.5,
        label = isempty(i) ? label : nothing, kwargs...)
    return nothing
end

# A line through `(xs, ys)` with the markers of `_scatter_ok!`.
function _scatterlines_ok!(ax, xs, ys, oks, c; label = nothing, linestyle = :solid,
        linewidth = 2.0, markersize = 7)
    lines!(ax, xs, ys; color = c, linestyle, linewidth, label)
    _scatter_ok!(ax, xs, ys, oks, c; markersize)
    return nothing
end

# Bars filled in their colour where `oks` holds, outlined only elsewhere.
function _barplot_ok!(ax, xs, ys, oks, c; kwargs...)
    barplot!(ax, xs, ys; color = [ok ? c : :transparent for ok in oks],
        strokecolor = c, strokewidth = 1.2, kwargs...)
end

_status_label(lbl, ok::Bool) = ok ? lbl : lbl * " [not ok]"

# ---- 1. Overview: Canonical Symplecticity & Time-Reversibility ---------------

function plot_overview_symplecticity_and_reversibility(;
        runs_dir::String = ODE_RUNS_DIR,
        results_dir::String = ODE_RESULTS_DIR
)
    d = load(joinpath(runs_dir, "index_structure.jld2"))
    rows = d["struct_rows"]
    # Focus on PerturbedPendulum (nonlinear non-separable)
    pp_rows = filter(r -> r.problem == :perturbed_pendulum, rows)

    fig = Figure(; size = (1380, 620), figure_padding = (18, 28, 18, 18))

    # Panel (a): Canonical Symplecticity Defect on PerturbedPendulum
    labels_a = [r.label for r in pp_rows]
    y_idx = collect(1:length(pp_rows))
    vals_pp = [_safe_pos(r.symp_defect; floor_val = 1e-16) for r in pp_rows]
    cols_a = [get(_FAM_COLORS, r.family, :gray) for r in pp_rows]

    ax1 = Axis(fig[1, 1];
        title = "(a) Canonical Symplecticity Defect (Perturbed Pendulum, h = 0.5)",
        xlabel = "‖(DΦₕ)ᵀ J DΦₕ − J‖∞",
        xscale = log10,
        yticks = (y_idx, labels_a),
        yreversed = true,
        limits = ((1e-16, 1e1), nothing)
    )
    _scatter_ok!(ax1, vals_pp, y_idx, _is_ok.(pp_rows), cols_a; markersize = 12)
    for (i, v) in enumerate(vals_pp)
        lines!(ax1, [1e-16, v], [i, i]; color = (cols_a[i], 0.45), linewidth = 3)
        txt = isfinite(pp_rows[i].symp_defect) ? @sprintf("%.1e", pp_rows[i].symp_defect) :
              "Inf"
        text!(ax1, max(v * 1.5, 3e-16), i; text = txt,
            align = (:left, :center), fontsize = 10)
    end
    vlines!(ax1, [1e-10]; color = :gray, linestyle = :dash, linewidth = 1.2)

    # Panel (b): Time-Reversibility Defect (4-step vs 20-step) on PerturbedPendulum
    rev_rows = filter(r -> r.family != :rk4, pp_rows)
    labels_b = [r.label for r in rev_rows]
    yb = collect(1:length(rev_rows))

    ax2 = Axis(fig[1, 2];
        title = "(b) Forward–Backward Time-Reversibility Defect (Perturbed Pendulum)",
        xlabel = "‖Φ₋ₕᴺ(Φₕᴺ(z₀)) − z₀‖∞",
        xscale = log10,
        yticks = (yb, labels_b),
        yreversed = true,
        limits = ((1e-17, 1e2), nothing)
    )
    ok4 = [i for (i, r) in enumerate(rev_rows) if isfinite(r.rev4) && r.rev4 >= 0]
    ok20 = [i for (i, r) in enumerate(rev_rows) if isfinite(r.rev20) && r.rev20 >= 0]
    _scatter_ok!(
        ax2, [_safe_pos(rev_rows[i].rev4; floor_val = 1e-17) for i in ok4], yb[ok4] .- 0.14,
        _is_ok.(rev_rows[ok4]), Makie.wong_colors()[1]; markersize = 10, label = "4 steps")
    _scatter_ok!(ax2, [_safe_pos(rev_rows[i].rev20; floor_val = 1e-17) for i in ok20],
        yb[ok20] .+ 0.14, _is_ok.(rev_rows[ok20]), Makie.wong_colors()[2];
        marker = :rect, markersize = 10, label = "20 steps")
    for (i, r) in enumerate(rev_rows)
        if !isfinite(r.rev4) || r.rev4 < 0
            text!(ax2, 3e-17, i; text = "n/a (−h diverges)",
                align = (:left, :center), fontsize = 9, color = :crimson)
        end
    end
    vlines!(ax2, [1e-12]; color = :gray, linestyle = :dash, linewidth = 1.2)
    axislegend(ax2; position = :rb, framevisible = true)

    return _save_both(fig, "fig_overview_symplecticity_and_reversibility"; dir = results_dir)
end

# ---- 2. Overview: Long-Time Energy Drift & Jacobian Rank ---------------------

function plot_overview_longtime_and_rank(;
        runs_dir::String = ODE_RUNS_DIR,
        results_dir::String = ODE_RESULTS_DIR
)
    d = load(joinpath(runs_dir, "index_structure.jld2"))
    rows = d["struct_rows"]
    lt_recs = d["longtime_recs"]

    fig = Figure(; size = (1380, 920), figure_padding = (18, 24, 18, 18))

    # Panel (a): Long-time energy error on PerturbedPendulum (T = 250)
    ax1 = Axis(fig[1, 1];
        title = "(a) Long-Time Energy Error: Perturbed Pendulum (T = 250, h = 0.5)",
        xlabel = "t", ylabel = "|ΔH(t) / H₀|", yscale = log10,
        limits = ((0.0, 250.0), (1e-15, 1e1))
    )
    pp_lt = filter(r -> r.problem == :perturbed_pendulum, lt_recs)
    for (idx, r) in enumerate(pp_lt)
        arch = _load_run(r.stem; runs_dir = runs_dir)
        arch === nothing && continue
        ts = arch["ts"]
        hrel = abs.(arch["H_rel"])
        isempty(hrel) && continue
        any(!isfinite, hrel) && continue
        lines!(ax1, ts, max.(hrel, 1e-16);
            color = Makie.wong_colors()[mod1(idx, 7)],
            linestyle = !_is_ok(r) ? :dot : r.family == :rk4 ? :dash : :solid,
            linewidth = r.family == :rk4 ? 2.2 : 1.6,
            label = _status_label(r.label, _is_ok(r)))
    end
    axislegend(ax1; position = :rb, nbanks = 2, labelsize = 9)

    # Panel (b): Long-time energy error on Hénon–Heiles QP (T = 150)
    ax2 = Axis(fig[1, 2];
        title = "(b) Long-Time Energy Error: Hénon–Heiles QP (T = 150, h = 0.5)",
        xlabel = "t", ylabel = "|ΔH(t) / H₀|", yscale = log10,
        limits = ((0.0, 150.0), (1e-15, 1e1))
    )
    hh_lt = filter(r -> r.problem == :henon_heiles_qp, lt_recs)
    for (idx, r) in enumerate(hh_lt)
        arch = _load_run(r.stem; runs_dir = runs_dir)
        arch === nothing && continue
        ts = arch["ts"]
        hrel = abs.(arch["H_rel"])
        isempty(hrel) && continue
        any(!isfinite, hrel) && continue
        lines!(ax2, ts, max.(hrel, 1e-16);
            color = Makie.wong_colors()[mod1(idx, 7)],
            linestyle = !_is_ok(r) ? :dot : r.family == :rk4 ? :dash : :solid,
            linewidth = r.family == :rk4 ? 2.2 : 1.6,
            label = _status_label(r.label, _is_ok(r)))
    end
    axislegend(ax2; position = :rb, nbanks = 2, labelsize = 9)

    # Panel (c): Jacobian Rank vs Total Unknowns on PerturbedPendulum (#195 audit)
    rk_rows = filter(r -> r.problem == :perturbed_pendulum && r.n_unknowns > 0, rows)
    xl = collect(1:length(rk_rows))
    ax3 = Axis(fig[2, 1];
        title = "(c) Newton Jacobian Effective Rank vs Unknowns (Perturbed Pendulum)",
        ylabel = "Count",
        xticks = (xl, [r.label for r in rk_rows]),
        xticklabelrotation = π / 5,
        limits = (nothing, (0, 16.5))
    )
    barplot!(ax3, xl .- 0.18, [r.n_unknowns for r in rk_rows]; width = 0.34,
        color = (:gray70, 0.9), label = "Total unknowns N")
    _barplot_ok!(ax3, xl .+ 0.18, [r.rank for r in rk_rows], _is_ok.(rk_rows),
        Makie.wong_colors()[1]; width = 0.34, label = "Numerical rank (√ε)")
    axislegend(ax3; position = :lt)

    # Panel (d): Cross-problem DOF vs Error Pareto (from index_core.jld2)
    ax4 = Axis(fig[2, 2];
        title = "(d) Cross-Problem Accuracy vs Active DOFs per Step (Core Suite)",
        xlabel = "Nonlinear Unknowns per Step (DOFs)",
        ylabel = "Max Trajectory Error ‖q − q_ref‖∞",
        xscale = log10, yscale = log10,
        limits = ((1, 120), (1e-15, 1e2))
    )
    core_p = joinpath(runs_dir, "index_core.jld2")
    if isfile(core_p)
        crecs = load(core_p)["recs"]
        fams = [:vprk, :temporal_elm, :shallownet, :shallownet_rev, :shallownet_ad,
            :shallownet_ad_rev, :vise, :hybrid_vise_nn, :free_knot]
        flabels = Dict(
            :vprk => "VPRKGauss", :temporal_elm => "TemporalELM",
            :shallownet => "ShallowNet", :shallownet_rev => "ShallowNetRev",
            :shallownet_ad => "ShallowNetAD", :shallownet_ad_rev => "ShallowNetADRev",
            :vise => "VISE", :hybrid_vise_nn => "Hybrid VISE+NN", :free_knot => "FreeKnotSpline"
        )
        for fam in fams
            sub = filter(
                r -> r.family == fam && r.dofs > 0 && isfinite(r.max_abs_err) &&
                     r.max_abs_err > 0,
                crecs)
            isempty(sub) && continue
            _scatter_ok!(ax4, [Float64(r.dofs) for r in sub],
                [max(r.max_abs_err, 1e-15) for r in sub], _is_ok.(sub),
                get(_FAM_COLORS, fam, :gray); markersize = 9, label = flabels[fam])
        end
        axislegend(ax4; position = :rb, nbanks = 2, labelsize = 9)
    end

    return _save_both(fig, "fig_overview_longtime_and_rank"; dir = results_dir)
end

# ---- 3. Overview: Step-Size Convergence & 10-Activation Comparison -----------

function plot_overview_convergence_and_activations(;
        runs_dir::String = ODE_RUNS_DIR,
        results_dir::String = ODE_RESULTS_DIR
)
    conv_recs = load(joinpath(runs_dir, "index_convergence.jld2"))["recs"]
    act_recs = load(joinpath(runs_dir, "index_activations.jld2"))["recs"]

    fig = Figure(; size = (1400, 960), figure_padding = (18, 24, 18, 18))

    # Helper to plot h-convergence panel
    function _conv_panel!(ax, pid::Symbol, methods_sel)
        for (idx, (lbl_match, disp_lbl, ls)) in enumerate(methods_sel)
            sub = filter(
                r -> r.problem == pid && r.label == lbl_match &&
                     isfinite(r.H_max_rel_err), conv_recs)
            sort!(sub; by = r -> r.h)
            isempty(sub) && continue
            hs = [r.h for r in sub]
            ys = [max(r.H_max_rel_err, 1e-16) for r in sub]
            _scatterlines_ok!(ax, hs, ys, _is_ok.(sub), Makie.wong_colors()[mod1(idx, 7)];
                linestyle = ls, label = disp_lbl)
        end
    end

    sel_std = [
        ("VPRKGauss(2)", "VPRKGauss(2) [O(h⁴)]", :solid),
        ("VPRKGauss(3)", "VPRKGauss(3) [O(h⁶)]", :solid),
        ("ShallowNet ReLU³ (S=4)", "ShallowNet ReLU³ (S=4)", :dash),
        ("ShallowNet tanh (S=6)", "ShallowNet tanh (S=6)", :dot),
        ("ShallowNet SiLU (S=6)", "ShallowNet SiLU (S=6)", :dashdot),
        ("VISE (single-term)", "VISE (single-term)", :solid),
        ("Hybrid VISE+SiLU", "Hybrid VISE+SiLU", :dash)
    ]

    ax1 = Axis(fig[1, 1];
        title = "(a) Step-Size Convergence: Perturbed Pendulum (T = 10)",
        xlabel = "h", ylabel = "max |ΔH / H₀|", xscale = log10, yscale = log10,
        limits = ((0.1, 6.0), (1e-16, 1e1))
    )
    _conv_panel!(ax1, :perturbed_pendulum, sel_std)
    axislegend(ax1; position = :lt, nbanks = 2, labelsize = 8)

    ax2 = Axis(fig[1, 2];
        title = "(b) Step-Size Convergence: Morse Oscillator (T = 10)",
        xlabel = "h", ylabel = "max |ΔH / H₀|", xscale = log10, yscale = log10,
        limits = ((0.05, 2.5), (1e-16, 1e2))
    )
    _conv_panel!(ax2, :morse_oscillator,
        vcat(sel_std[1:5], [("FreeKnotSpline (S=2)", "FreeKnotSpline (S=2)", :solid)]))
    axislegend(ax2; position = :lt, nbanks = 2, labelsize = 8)

    # Panel (c): 10-Activation Comparison across four problems (ShallowNet S=6)
    act_keys = [:relu3, :relu5, :tanh, :elu, :gelu, :silu, :mish, :sin, :snake, :rational]
    act_names = [
        "ReLU³", "ReLU⁵", "tanh", "ELU", "GELU", "SiLU", "Mish", "sin", "Snake", "Rat"]
    xa = collect(1:length(act_keys))
    ax3 = Axis(fig[2, 1];
        title = "(c) 10-Activation Comparison (ShallowNet S=6, R=6)",
        ylabel = "max |ΔH / H₀|", yscale = log10,
        xticks = (xa, act_names), xticklabelrotation = π / 5,
        limits = (nothing, (1e-12, 1e2))
    )
    for (pidx, (pid, plbl)) in enumerate([
        (:harmonic_oscillator, "HO (h=0.5)"),
        (:perturbed_pendulum, "Pert. Pend. (h=0.5)"),
        (:morse_oscillator, "Morse (h=0.25)"),
        (:henon_heiles_qp, "Hénon–Heiles (h=0.5)")
    ])
        ys = Float64[]
        oks = Bool[]
        for ak in act_keys
            m = filter(
                r -> r.family == :act_shootout && r.problem == pid &&
                     r.meta.activation == ak, act_recs)
            v = isempty(m) ? NaN : m[1].H_max_rel_err
            push!(ys, isfinite(v) ? clamp(v, 1e-12, 1e2) : 1e2)
            push!(oks, _ok_of(m))
        end
        _scatterlines_ok!(ax3, xa, ys, oks, Makie.wong_colors()[pidx];
            markersize = 8, linewidth = 1.8, label = plbl)
    end
    axislegend(ax3; position = :rt, labelsize = 9)

    # Panel (d): OGA seed & λ ablation on PerturbedPendulum
    ax4 = Axis(fig[2, 2];
        title = "(d) OGA Seed & Regularization λ Ablation (Perturbed Pendulum)",
        ylabel = "max |ΔH / H₀|", yscale = log10,
        xticks = (1:8,
            ["OGA1d", "OGA1dN", "OGA1dS", "OGA2d", "λ=0", "λ=1e-7", "λ=1e-5", "λ=1e-3"]),
        xticklabelrotation = π / 5,
        limits = (nothing, (1e-12, 1e2))
    )
    for (aidx, (ak, albl, off)) in enumerate([
        (:relu3, "ReLU³ (S=4)", -0.18), (:silu, "SiLU (S=6)", 0.18)])
        stems = [
            "ablate-seed-$(ak)-oga1d", "ablate-seed-$(ak)-oga1d_norm",
            "ablate-seed-$(ak)-oga1d_stable", "ablate-seed-$(ak)-oga2d",
            "ablate-lam-$(ak)-0", "ablate-lam-$(ak)-1e-7",
            "ablate-lam-$(ak)-1e-5", "ablate-lam-$(ak)-1e-3"
        ]
        vals = Float64[]
        oks = Bool[]
        for st in stems
            m = filter(r -> r.stem == st, act_recs)
            v = isempty(m) ? NaN : m[1].H_max_rel_err
            push!(vals, isfinite(v) ? clamp(v, 1e-12, 1e2) : 1e2)
            push!(oks, _ok_of(m))
        end
        _barplot_ok!(ax4, collect(1:8) .+ off, vals, oks, Makie.wong_colors()[aidx];
            width = 0.34, fillto = 1e-12, label = albl)
    end
    axislegend(ax4; position = :lt, labelsize = 9)

    return _save_both(fig, "fig_overview_convergence_and_activations"; dir = results_dir)
end

# ---- 4. Overview: Hybrid VISE / Neural Network Deep Dive ---------------------

function plot_overview_hybrid(;
        runs_dir::String = ODE_RUNS_DIR,
        results_dir::String = ODE_RESULTS_DIR
)
    hrecs = load(joinpath(runs_dir, "index_hybrid.jld2"))["recs"]
    fig = Figure(; size = (1380, 560), figure_padding = (18, 24, 18, 18))

    # Panel (a): PerturbedPendulum h=1 & h=2 comparison
    ax1 = Axis(fig[1, 1];
        title = "(a) Perturbed Pendulum: Pure VISE vs Hybrid VISE+NN (T = 50)",
        ylabel = "max |ΔH / H₀|", yscale = log10,
        xticks = (1:7,
            ["VPRK2", "VPRK4", "VISE 1-t", "VISE 2-t",
                "Raw-t SiLU", "Four-SiLU", "Four-tanh"]),
        xticklabelrotation = π / 5,
        limits = (nothing, (1e-15, 1e2))
    )
    stems_suffix = ["vprk2", "vprk4", "paper_single", "multi_tone_2",
        "hybrid_raw_silu", "hybrid_fourier_silu", "hybrid_fourier_tanh"]
    for (hidx, (htag, hlbl, off)) in enumerate([
        ("h1", "h = 1.0", -0.18), ("h2", "h = 2.0", 0.18)])
        ys = Float64[]
        oks = Bool[]
        for suf in stems_suffix
            st = "hyb-perturbed_pendulum-$(htag)-$(suf)"
            m = filter(r -> r.stem == st, hrecs)
            v = isempty(m) ? NaN : m[1].H_max_rel_err
            push!(ys, isfinite(v) ? clamp(v, 1e-15, 1e2) : 1e2)
            push!(oks, _ok_of(m))
        end
        _barplot_ok!(ax1, collect(1:7) .+ off, ys, oks, Makie.wong_colors()[hidx];
            width = 0.34, fillto = 1e-15, label = hlbl)
    end
    axislegend(ax1; position = :lt)

    # Panel (b): Time series of raw-t SiLU vs Fourier-SiLU vs pure VISE on PerturbedPendulum h=1
    ax2 = Axis(fig[1, 2];
        title = "(b) Hamiltonian Error Trace: Raw-t vs Phase-Embedded Hybrid (h = 1.0)",
        xlabel = "t", ylabel = "|ΔH(t) / H₀|", yscale = log10,
        limits = ((0.0, 50.0), (1e-14, 1e1))
    )
    for (idx, (st, lbl)) in enumerate([
        ("hyb-perturbed_pendulum-h1-vprk4", "VPRKGauss(4)"),
        ("hyb-perturbed_pendulum-h1-paper_single", "VISE single-term"),
        ("hyb-perturbed_pendulum-h1-multi_tone_2", "VISE 2-tone"),
        ("hyb-perturbed_pendulum-h1-hybrid_raw_silu", "Hybrid raw-t SiLU"),
        ("hyb-perturbed_pendulum-h1-hybrid_fourier_silu", "Hybrid Fourier-SiLU")
    ])
        a = _load_run(st; runs_dir = runs_dir)
        a === nothing && continue
        hr = abs.(a["H_rel"])
        isempty(hr) && continue
        any(!isfinite, hr) && continue
        ok = _ok_of(filter(r -> r.stem == st, hrecs))
        lines!(ax2, a["ts"], max.(hr, 1e-15);
            color = Makie.wong_colors()[idx], linewidth = 2.0,
            linestyle = ok ? :solid : :dot, label = _status_label(lbl, ok))
    end
    axislegend(ax2; position = :rb, labelsize = 9)

    return _save_both(fig, "fig_overview_hybrid_vise_nn"; dir = results_dir)
end

# ---- 5. Overview: Wall-Clock Time, Allocations & Hot-Path Residual Audit -----

function plot_overview_perf(;
        runs_dir::String = ODE_RUNS_DIR,
        results_dir::String = ODE_RESULTS_DIR
)
    d = load(joinpath(runs_dir, "index_perf.jld2"))
    prows = d["perf_rows"]

    fig = Figure(; size = (1400, 920), figure_padding = (18, 24, 18, 18))

    # Panel (a): Median ms/step vs D ∈ {1, 2, 4, 16}
    ax1 = Axis(fig[1, 1];
        title = "(a) Warm Wall-Clock Time per Step vs Dimension D",
        xlabel = "Problem Dimension D", ylabel = "Median Time (ms / step)",
        xscale = log10, yscale = log10,
        xticks = ([1.0, 2.0, 4.0, 16.0], ["1", "2", "4", "16"]),
        limits = ((0.85, 20.0), (2e-2, 4e3))
    )
    scaling_lbls = [
        ("VPRKGauss(2)", :solid),
        ("VPRKGauss(4)", :solid),
        ("CGVINodal(4)", :dash),
        ("ShallowNet ReLU³ (CSE+iip)", :solid),
        ("ShallowNet ReLU³ (plain)", :dot),
        ("ShallowNet SiLU (CSE+iip)", :dashdot),
        ("ShallowNetAD ReLU³", :dash),
        ("ShallowNetADRev ReLU³", :solid)
    ]
    for (idx, (lbl, ls)) in enumerate(scaling_lbls)
        sub = filter(r -> r.label == lbl && isfinite(r.median_ms) && r.median_ms > 0, prows)
        sort!(sub; by = r -> r.D)
        isempty(sub) && continue
        _scatterlines_ok!(ax1, [Float64(r.D) for r in sub], [r.median_ms for r in sub],
            _perf_ok.(sub), Makie.wong_colors()[mod1(idx, 7)]; linestyle = ls, label = lbl)
    end
    axislegend(ax1; position = :lt, nbanks = 2, labelsize = 8)

    # Panel (b): Total Bytes/step vs D ∈ {1, 2, 4, 16}
    ax2 = Axis(fig[1, 2];
        title = "(b) Minimum Heap Allocations per Step vs Dimension D",
        xlabel = "Problem Dimension D", ylabel = "Bytes / step",
        xscale = log10, yscale = log10,
        xticks = ([1.0, 2.0, 4.0, 16.0], ["1", "2", "4", "16"]),
        limits = ((0.85, 20.0), (5e3, 8e9))
    )
    for (idx, (lbl, ls)) in enumerate(scaling_lbls)
        sub = filter(
            r -> r.label == lbl && isfinite(r.bytes_per_step) &&
                 r.bytes_per_step > 0, prows)
        sort!(sub; by = r -> r.D)
        isempty(sub) && continue
        _scatterlines_ok!(
            ax2, [Float64(r.D) for r in sub], [r.bytes_per_step for r in sub],
            _perf_ok.(sub), Makie.wong_colors()[mod1(idx, 7)]; linestyle = ls, label = lbl)
    end
    axislegend(ax2; position = :lt, nbanks = 2, labelsize = 8)

    # Panel (c): Isolated `residual!` kernel allocations (HarmonicOscillator, D=1)
    ho_p = filter(r -> r.problem == :harmonic_oscillator && r.residual_bytes >= 0, prows)
    yh = collect(1:length(ho_p))
    vals_r = [Float64(r.residual_bytes) for r in ho_p]
    max_r = isempty(vals_r) ? 100.0 : max(maximum(vals_r), 100.0)
    ax3 = Axis(fig[2, 1];
        title = "(c) Hot-Path residual! Allocations per Call (Harmonic Oscillator, D=1)",
        xlabel = "Bytes per residual! call (0 = allocation-free)",
        yticks = (yh, [r.label for r in ho_p]),
        yreversed = true,
        limits = ((0.0, max_r * 1.24), nothing)
    )
    cols_r = [v == 0 ? :forestgreen : :crimson for v in vals_r]
    barplot!(ax3, yh, vals_r; direction = :x, color = cols_r)
    for (i, v) in enumerate(vals_r)
        text!(ax3, v + max_r * 0.02, i;
            text = v == 0 ? "0 B" : @sprintf("%.0f B", v), align = (:left, :center), fontsize = 9)
    end

    # Panel (d): Total bytes/step bar chart across ALL methods on HO (D=1)
    ho_all = filter(r -> r.problem == :harmonic_oscillator && isfinite(r.bytes_per_step), prows)
    ya = collect(1:length(ho_all))
    vb = [max(r.bytes_per_step, 1.0) for r in ho_all]
    ax4 = Axis(fig[2, 2];
        title = "(d) Total Allocations per Step Across All Families (HO, D=1)",
        xlabel = "Bytes / step", xscale = log10,
        yticks = (ya, [r.label for r in ho_all]),
        yreversed = true,
        limits = ((1e3, isempty(vb) ? 1e8 : max(maximum(vb) * 18.0, 1e8)), nothing)
    )
    cb = [get(_FAM_COLORS, r.family, :gray) for r in ho_all]
    _scatter_ok!(ax4, vb, ya, _perf_ok.(ho_all), cb; markersize = 11)
    for (i, v) in enumerate(vb)
        lines!(ax4, [1e3, v], [i, i]; color = (cb[i], 0.45), linewidth = 3)
        lbl_b = v >= 1024^2 ? @sprintf("%.1f MB", v / 1024^2) :
                @sprintf("%.1f KB", v / 1024)
        text!(ax4, v * 1.35, i; text = lbl_b, align = (:left, :center), fontsize = 9)
    end

    return _save_both(fig, "fig_overview_perf_and_allocations"; dir = results_dir)
end

# ---- 6. Per-family diagnostic figures ----------------------------------------

const _SOL_MARKERS = (:circle, :utriangle, :rect, :diamond, :xcross, :star5)

function _plot_continuous_and_points!(
        ax, x_fine, y_fine, x_pts, y_pts;
        color, linestyle, marker, label, linewidth::Float64 = 1.6,
        markersize::Float64 = 5.5
)
    has_fine = !isempty(x_fine) && !isempty(y_fine) &&
               !any(!isfinite, x_fine) && !any(!isfinite, y_fine)
    if has_fine
        lines!(ax, x_fine, y_fine; color = color, linestyle = linestyle,
            linewidth = linewidth, label = label)
    else
        lines!(ax, x_pts, y_pts; color = color, linestyle = linestyle,
            linewidth = linewidth, label = label)
    end
    scatter!(ax, x_pts, y_pts; color = color, marker = marker, markersize = markersize,
        strokewidth = 0.5, strokecolor = :white, label = label)
    return nothing
end

function plot_chapter_figures(;
        runs_dir::String = ODE_RUNS_DIR,
        figures_dir::String = ODE_FIGURES_DIR
)
    mkpath(figures_dir)
    # Helper: 2-panel trajectory/phase portrait (continuous curve + discrete step markers)
    # and relative Hamiltonian error
    function _two_panel_1d(
            out_stem, title_str, stems_labels; q_comp = 1, symp_ref = nothing,
            markersize::Float64 = 5.5, legend_pos::Symbol = :rt)
        fig = Figure(; size = (1280, 440), figure_padding = (14, 20, 14, 14))
        ax1 = Axis(fig[1, 1]; title = title_str * " — Phase Portrait (q, p)", xlabel = "q", ylabel = "p")
        ax2 = Axis(fig[1, 2]; title = "Relative Hamiltonian Error",
            xlabel = "t", ylabel = "|ΔH(t)/H₀|", yscale = log10)
        t_max = 0.0
        oracle_drawn = false
        for (idx, (st, lbl, ls)) in enumerate(stems_labels)
            a = _load_run(st; runs_dir = runs_dir)
            a === nothing && continue
            qs, ps, ts, hr = a["qs"], a["ps"], a["ts"], abs.(a["H_rel"])
            isempty(qs) && continue
            t_max = max(t_max, ts[end])
            lbl = _status_label(lbl, _is_ok(a["rec"]))
            if !oracle_drawn
                qref_src = haskey(a, "qs_ref_fine") && !isempty(a["qs_ref_fine"]) ?
                           a["qs_ref_fine"] : a["qs_ref"]
                pref_src = haskey(a, "ps_ref_fine") && !isempty(a["ps_ref_fine"]) ?
                           a["ps_ref_fine"] : a["ps_ref"]
                qref = [q[q_comp] for q in qref_src]
                pref = [p[q_comp] for p in pref_src]
                lines!(ax1, qref, pref; color = :black, linewidth = 1.6,
                    linestyle = :dot, label = "Oracle")
                oracle_drawn = true
            end
            col = Makie.wong_colors()[mod1(idx, 7)]
            mk = _SOL_MARKERS[mod1(idx, length(_SOL_MARKERS))]
            if !any(q -> any(!isfinite, q), qs) && !any(p -> any(!isfinite, p), ps)
                qf = haskey(a, "qs_fine") && !isempty(a["qs_fine"]) ?
                     [q[q_comp] for q in a["qs_fine"]] : Float64[]
                pf = haskey(a, "ps_fine") && !isempty(a["ps_fine"]) ?
                     [p[q_comp] for p in a["ps_fine"]] : Float64[]
                _plot_continuous_and_points!(
                    ax1, qf, pf, [q[q_comp] for q in qs], [p[q_comp] for p in ps];
                    color = col, linestyle = ls, marker = mk, label = lbl,
                    markersize = markersize)
            end
            if !isempty(hr) && !any(!isfinite, hr)
                lines!(ax2, ts, max.(hr, 1e-16);
                    color = col, linestyle = ls, linewidth = 1.6, label = lbl)
            end
        end
        if symp_ref !== nothing && isfinite(symp_ref) && symp_ref > 0
            hlines!(
                ax2, [symp_ref]; color = :crimson, linestyle = :dashdot, linewidth = 1.2,
                label = @sprintf("Symp. defect %.1e", symp_ref))
        end
        t_max > 0 && xlims!(ax2, 0.0, t_max)
        axislegend(ax1; position = legend_pos, labelsize = 8, merge = true)
        axislegend(ax2; position = :rb, labelsize = 8)
        save(joinpath(figures_dir, out_stem * ".png"), fig; px_per_unit = 2)
    end

    # Kepler e=0.7 & e=0.9 orbital precession (continuous orbit + step markers) + energy
    function _kepler_fig(out_stem, pid, title_str)
        fig = Figure(; size = (1280, 440), figure_padding = (14, 20, 14, 14))
        ax1 = Axis(fig[1, 1]; title = title_str * " — Orbit (q₁, q₂)",
            xlabel = "q₁", ylabel = "q₂", aspect = DataAspect())
        ax2 = Axis(fig[1, 2]; title = "Relative Hamiltonian Error",
            xlabel = "t", ylabel = "|ΔH(t)/H₀|", yscale = log10)
        items = [
            ("core-$(pid)-vprk2", "VPRKGauss(2)", :solid),
            ("core-$(pid)-vprk4", "VPRKGauss(4)", :solid),
            ("core-$(pid)-elm-chebykan-r6", "TemporalELM ChebyKAN (r=6)", :solid),
            ("core-$(pid)-sn-relu3-s4", "ShallowNet ReLU³ (S=4)", :dash),
            ("core-$(pid)-sn-silu-s6", "ShallowNet SiLU (S=6)", :dashdot),
            ("core-$(pid)-rk4", "RK4 (control)", :dot)
        ]
        t_max = 0.0
        oracle_drawn = false
        ref_x_ext = (NaN, NaN)
        ref_y_ext = (NaN, NaN)
        for (idx, (st, lbl, ls)) in enumerate(items)
            a = _load_run(st; runs_dir = runs_dir)
            a === nothing && continue
            qs, ts, hr = a["qs"], a["ts"], abs.(a["H_rel"])
            isempty(qs) && continue
            t_max = max(t_max, ts[end])
            lbl = _status_label(lbl, _is_ok(a["rec"]))
            if !oracle_drawn
                qref_src = haskey(a, "qs_ref_fine") && !isempty(a["qs_ref_fine"]) ?
                           a["qs_ref_fine"] : a["qs_ref"]
                rx = [q[1] for q in qref_src]
                ry = [q[2] for q in qref_src]
                ref_x_ext = extrema(rx)
                ref_y_ext = extrema(ry)
                lines!(ax1, rx, ry;
                    color = :black, linewidth = 1.4, linestyle = :dot, label = "Exact Kepler")
                oracle_drawn = true
            end
            col = Makie.wong_colors()[mod1(idx, 7)]
            mk = _SOL_MARKERS[mod1(idx, length(_SOL_MARKERS))]
            if !any(q -> any(!isfinite, q), qs)
                q1f = haskey(a, "qs_fine") && !isempty(a["qs_fine"]) ?
                      [q[1] for q in a["qs_fine"]] : Float64[]
                q2f = haskey(a, "qs_fine") && !isempty(a["qs_fine"]) ?
                      [q[2] for q in a["qs_fine"]] : Float64[]
                _plot_continuous_and_points!(
                    ax1, q1f, q2f, [q[1] for q in qs], [q[2] for q in qs];
                    color = col, linestyle = ls, marker = mk, label = lbl,
                    markersize = 4.5)
            end
            if !isempty(hr) && !any(!isfinite, hr)
                lines!(ax2, ts, max.(hr, 1e-16);
                    color = col, linestyle = ls, linewidth = 1.6, label = lbl)
            end
        end
        if isfinite(ref_x_ext[1]) && isfinite(ref_y_ext[1])
            dx = max(ref_x_ext[2] - ref_x_ext[1], 1e-3)
            dy = max(ref_y_ext[2] - ref_y_ext[1], 1e-3)
            limits!(ax1, (ref_x_ext[1] - 0.18 * dx, ref_x_ext[2] + 0.12 * dx),
                (ref_y_ext[1] - 0.18 * dy, ref_y_ext[2] + 0.18 * dy))
        end
        t_max > 0 && xlims!(ax2, 0.0, t_max)
        axislegend(ax1; position = :lt, labelsize = 8, merge = true)
        axislegend(ax2; position = :rb, labelsize = 8)
        save(joinpath(figures_dir, out_stem * ".png"), fig; px_per_unit = 2)
    end

    _kepler_fig("ch2_kepler_e07", :kepler_e07, "Kepler Problem (e = 0.7, h = 0.1)")
    _kepler_fig("ch2_kepler_e09", :kepler_e09, "Kepler Problem (e = 0.9, h = 0.05)")

    # Hénon–Heiles Poincaré section (long-time T=150 QP KAM torus vs chaotic T=20)
    fig_hh = Figure(; size = (1280, 460), figure_padding = (14, 20, 14, 14))
    ax_qp = Axis(fig_hh[1, 1];
        title = "Hénon–Heiles Quasi-Periodic (E ≈ 0.021, T = 150) — Poincaré Section",
        xlabel = "q₂", ylabel = "p₂")
    for (idx, (st, lbl, mk)) in enumerate([
        ("lt-henon_heiles_qp-vprk3", "VPRKGauss(3)", :circle),
        ("lt-henon_heiles_qp-sn-relu3", "ShallowNet ReLU³", :utriangle),
        ("lt-henon_heiles_qp-sn-silu", "ShallowNet SiLU", :rect),
        ("lt-henon_heiles_qp-snadrev-relu3", "ShallowNetADRev ReLU³", :diamond),
        ("lt-henon_heiles_qp-rk4", "RK4 (control)", :xcross)
    ])
        a = _load_run(st; runs_dir = runs_dir)
        a === nothing && continue
        q2s, p2s = a["hh_q2_sec"], a["hh_p2_sec"]
        isempty(q2s) && continue
        ok = _is_ok(a["rec"])
        _scatter_ok!(ax_qp, q2s, p2s, fill(ok, length(q2s)), Makie.wong_colors()[idx];
            marker = mk, markersize = 7, label = _status_label(lbl, ok))
    end
    axislegend(ax_qp; position = :rt, labelsize = 8)

    ax_ch = Axis(fig_hh[1, 2];
        title = "Hénon–Heiles Chaotic (E ≈ 0.159, T = 20) — Relative Energy Error",
        xlabel = "t", ylabel = "|ΔH(t)/H₀|", yscale = log10)
    for (idx, (st, lbl, ls)) in enumerate([
        ("core-henon_heiles_chaotic-vprk4", "VPRKGauss(4)", :solid),
        ("core-henon_heiles_chaotic-sn-relu3-s4", "ShallowNet ReLU³ (S=4)", :dash),
        ("core-henon_heiles_chaotic-snadrev-silu-s6", "ShallowNetADRev SiLU (S=6)", :solid),
        ("core-henon_heiles_chaotic-sn-silu-s6", "ShallowNet SiLU (S=6)", :dashdot),
        ("core-henon_heiles_chaotic-rk4", "RK4 (control)", :dot)
    ])
        a = _load_run(st; runs_dir = runs_dir)
        a === nothing && continue
        hr = abs.(a["H_rel"])
        isempty(hr) && continue
        lines!(ax_ch, a["ts"], max.(hr, 1e-16); color = Makie.wong_colors()[idx],
            linestyle = ls, linewidth = 1.6, label = _status_label(lbl, _is_ok(a["rec"])))
    end
    xlims!(ax_ch, 0.0, 20.0)
    axislegend(ax_ch; position = :rb, labelsize = 8)
    save(joinpath(figures_dir, "ch2_henon_heiles_poincare.png"), fig_hh; px_per_unit = 2)

    # ShallowNet on Pendulum & Morse Oscillator
    _two_panel_1d("ch3_shallownet_pendulum",
        "Pendulum (h = 0.5)",
        [
            ("core-pendulum-vprk3", "VPRKGauss(3)", :solid),
            ("core-pendulum-sn-relu3-s4", "ShallowNet ReLU³ (S=4)", :dash),
            ("core-pendulum-sn-tanh-s6", "ShallowNet tanh (S=6)", :dot),
            ("core-pendulum-sn-silu-s6", "ShallowNet SiLU (S=6)", :dashdot),
            ("core-pendulum-pred-im10", "Predictor IM(10)", :solid)
        ];
        legend_pos = :cc)
    _two_panel_1d("ch3_shallownet_morse",
        "Morse Oscillator (h = 0.25)",
        [
            ("core-morse_oscillator-vprk3", "VPRKGauss(3)", :solid),
            ("core-morse_oscillator-sn-relu3-s4", "ShallowNet ReLU³ (S=4)", :dash),
            ("core-morse_oscillator-sn-silu-s6", "ShallowNet SiLU (S=6)", :dashdot),
            ("core-morse_oscillator-freeknot-s2", "FreeKnotSpline (S=2)", :solid),
            ("core-morse_oscillator-rk4", "RK4", :dot)
        ])

    # Reversible variants on Perturbed Pendulum
    _two_panel_1d("ch4_reversible_perturbed_pendulum",
        "Reversible Variants — Perturbed Pendulum (h = 0.5)",
        [
            ("core-perturbed_pendulum-vprk3", "VPRKGauss(3)", :solid),
            ("core-perturbed_pendulum-elm-chebykan-r6",
                "TemporalELM ChebyKAN (r=6)", :solid),
            ("core-perturbed_pendulum-snrev-relu3-s4", "ShallowNetRev ReLU³", :dash),
            ("core-perturbed_pendulum-snrev-silu-s6", "ShallowNetRev SiLU", :dot),
            ("core-perturbed_pendulum-snadrev-relu3-s4", "ShallowNetADRev ReLU³", :dashdot),
            ("core-perturbed_pendulum-snadrev-silu-s6", "ShallowNetADRev SiLU", :solid)
        ];
        legend_pos = :cc)

    # Double Pendulum stress test: the solves of the three network rows end unconverged (#211)
    _two_panel_1d("ch5_autodiff_double_pendulum",
        "Double Pendulum (h = 0.05)",
        [
            ("core-double_pendulum-vprk3", "VPRKGauss(3)", :solid),
            ("core-double_pendulum-sn-relu3-s4", "ShallowNet ReLU³", :dash),
            ("core-double_pendulum-snad-relu3-s4", "ShallowNetAD ReLU³ (#211)", :dot),
            ("core-double_pendulum-snadrev-relu3-s4", "ShallowNetADRev ReLU³", :dashdot),
            ("core-double_pendulum-rk4", "RK4", :solid)
        ];
        markersize = 4.0)

    # Toda Lattice (N=4) energy error across families
    _two_panel_1d("ch6_toda4_comparison",
        "Toda Lattice N=4 (h = 0.5, coord 2)",
        [
            ("core-toda_lattice_4-vprk3", "VPRKGauss(3)", :solid),
            ("core-toda_lattice_4-sn-relu3-s4", "ShallowNet ReLU³", :dash),
            ("core-toda_lattice_4-sn-silu-s6", "ShallowNet SiLU", :dashdot),
            ("core-toda_lattice_4-pred-im10", "Predictor IM(10)", :dot),
            ("core-toda_lattice_4-rk4", "RK4", :solid)
        ];
        q_comp = 2)

    return readdir(figures_dir)
end

# ---- 7. Moving features at equal numbers of unknowns -------------------------

const _FEATURE_ROWS = (
    :polynomial, :frozen, :root_k, :fitted, :moving, :uniform, :freeknot,
    :gauss, :reversible)

"""
    feature_study_figure(records, problem) -> Figure

The work-precision figure of one problem from the records of `ode_benchmark_features.jl`, on the
state of the catalogue: the error of each row against the calls of the force with their partial
derivatives per step, and against the time per step. A row with a step that did not converge has a
hollow marker. A row without a finite error or without the number of an axis is not drawn there. The
legend names the kinds that are drawn.
"""
function feature_study_figure(records, problem::Symbol)
    colors = Dict(zip(_FEATURE_ROWS, Makie.to_colormap(:tab10)))
    work = (
        ("calls and partial derivatives per step",
            r -> r.evaluations < 0 ? NaN : (r.evaluations + r.partials) / r.steps),
        ("time per step (ms)", r -> 1000 * r.seconds_per_step))
    shown = filter(r -> r.problem === problem && r.state === :catalogue, records)
    hs = sort(unique(r.h for r in shown))
    isempty(hs) && throw(ArgumentError("no catalogue records for problem $problem"))
    fig = Figure(size = (420 * length(hs), 760))
    drawn = Set{Symbol}()
    for (j, h) in enumerate(hs), (i, (label, x)) in enumerate(work)

        ax = Axis(fig[i, j]; xscale = log10, yscale = log10, xlabel = label,
            ylabel = "largest error over the amplitude", title = "$problem, h = $h")
        for kind in _FEATURE_ROWS
            rows = filter(shown) do r
                r.h == h && r.kind === kind && isfinite(r.error) && isfinite(x(r))
            end
            isempty(rows) && continue
            push!(drawn, kind)
            _scatter_ok!(ax, x.(rows), _safe_pos.(getfield.(rows, :error)),
                [r.converged == r.steps for r in rows], colors[kind]; markersize = 9)
        end
    end
    kinds = [k for k in _FEATURE_ROWS if k in drawn]
    Legend(fig[1:2, length(hs) + 1],
        [MarkerElement(; marker = :circle, color = colors[k]) for k in kinds],
        string.(kinds))
    return fig
end

"""One [`feature_study_figure`](@ref) per problem of the records, saved as PNG and PDF."""
function plot_feature_study(records; results_dir::String = ODE_RESULTS_DIR)
    return [_save_both(feature_study_figure(records, problem), "features_$problem";
                dir = results_dir) for problem in unique(r.problem for r in records)]
end

function generate_all_ode_figures(;
        runs_dir::String = ODE_RUNS_DIR,
        results_dir::String = ODE_RESULTS_DIR,
        figures_dir::String = ODE_FIGURES_DIR)
    mkpath(results_dir)
    mkpath(figures_dir)
    f1 = plot_overview_symplecticity_and_reversibility(; runs_dir, results_dir)
    f2 = plot_overview_longtime_and_rank(; runs_dir, results_dir)
    f3 = plot_overview_convergence_and_activations(; runs_dir, results_dir)
    f4 = plot_overview_hybrid(; runs_dir, results_dir)
    f5 = plot_overview_perf(; runs_dir, results_dir)
    f6 = plot_chapter_figures(; runs_dir, figures_dir)
    return (; overviews = [f1, f2, f3, f4, f5], chapter_figs = f6)
end
