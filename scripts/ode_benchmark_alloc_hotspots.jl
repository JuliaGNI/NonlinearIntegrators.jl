# Targeted allocation hotspot profiler for `NonlinearIntegrators.jl`.
#
# Separates per-step heap allocations into:
#   1. `residual!` kernel (one evaluation on warm cache),
#   2. `initial_guess!` (one call on warm cache),
#   3. a warm one-step `integrate`,
#   4. the top allocating `file:line` call sites of the one-step `integrate` via
#      `Profile.Allocs`, sampled at `ALLOC_SAMPLE_RATE` (counts and bytes are of the sample).
#
# Run in the warm benchmark session after `ode_benchmark.jl` is loaded:
#   res_alloc = run_allocation_hotspot_audit()

using GeometricIntegrators
using GeometricIntegratorsBase
using GeometricIntegratorsBase: GeometricIntegrator, current, history, initial_guess!,
                                nlsolution, reset!, solutionstep
using GeometricSolutions
using GeometricSolutions: timesteps
using JLD2
using LinearAlgebra
using NonlinearIntegrators
using Printf
using Profile
using QuadratureRules

const ALLOC_SAMPLE_RATE = 0.05

function _top_alloc_sites(fn; top_k::Int = 8, sample_rate::Float64 = ALLOC_SAMPLE_RATE)
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = sample_rate fn()
    prof = Profile.Allocs.fetch()
    by_site = Dict{String, Tuple{Int, Int}}()  # site -> (count, bytes)
    for a in prof.allocs
        # Pick the deepest frame inside NonlinearIntegrators, GeometricIntegrators*, or GeometricSolvers
        chosen = ""
        for sf in a.stacktrace
            f = string(sf.file)
            if occursin("NonlinearIntegrators", f) || occursin("GeometricSolvers", f) ||
               occursin("GeometricIntegrators", f) ||
               occursin("AbstractNeuralNetworks", f) ||
               occursin("SymbolicNeuralNetworks", f)
                # Keep basename + parent dir
                parts = splitpath(f)
                short = length(parts) >= 3 ? joinpath(parts[(end - 2):end]...) : f
                chosen = "$(short):$(sf.line) ($(sf.func))"
                break
            end
        end
        if isempty(chosen) && !isempty(a.stacktrace)
            sf = a.stacktrace[1]
            chosen = "$(basename(string(sf.file))):$(sf.line) ($(sf.func))"
        end
        c, b = get(by_site, chosen, (0, 0))
        by_site[chosen] = (c + 1, b + a.size)
    end
    ranked = sort(collect(by_site); by = kv -> kv[2][2], rev = true)
    return [(site = kv[1], count = kv[2][1], bytes = kv[2][2])
            for kv in ranked[1:min(top_k, length(ranked))]]
end

function run_allocation_hotspot_audit(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS
)
    mkpath(runs_dir)
    mkpath(results_dir)
    BLAS.set_num_threads(1)
    catalog, _ = build_ode_problem_catalog()
    sp = catalog[:harmonic_oscillator]
    h = 0.5
    pr = sp.build_lode(sp.q0, sp.p0; timespan = (0.0, 2.0), timestep = h)
    Q4 = GaussLegendreQuadrature(4)
    Q8 = GaussLegendreQuadrature(8)
    b_r3 = get_shallownet_basis(:relu3, 4)
    b_r3_plain = get_shallownet_basis(:relu3, 4; cse = false, inplace = false)
    b_r3_ad = get_shallownet_basis(:relu3, 4; symbolic = false)
    nb_v, init_v = build_vise_basis_and_init(:harmonic_oscillator, :paper_single)
    nb_h, init_h = build_vise_basis_and_init(:harmonic_oscillator, :hybrid_fourier_silu)
    b_dn = get_densenet_basis(:tanh, 3, 3)

    reg = (regularization_factor = 1e-5, max_iterations = 100)
    methods = [
        (:vprk2, "VPRKGauss(2)", () -> VPRKGauss(2), (;)),
        (:vprk3, "VPRKGauss(3)", () -> VPRKGauss(3), (;)),
        (:elm_cheby, "TemporalELM ChebyKAN (r=6)",
            () -> TemporalELM(Q8; features = :chebykan, nfeatures = 6), (;)),
        (:elm_silu, "TemporalELM SiLU (r=6)",
            () -> TemporalELM(Q8; features = :silu, nfeatures = 6), (;)),
        (:sn_cse, "ShallowNet ReLU³ (CSE+iip)",
            () -> ShallowNet(b_r3, Q4; dict_amount = 400), reg),
        (:sn_plain, "ShallowNet ReLU³ (plain)",
            () -> ShallowNet(b_r3_plain, Q4; dict_amount = 400), reg),
        (:snrev, "ShallowNetRev ReLU³",
            () -> ShallowNetReversible(b_r3, Q4; dict_amount = 400), reg),
        (:snad, "ShallowNetAD ReLU³",
            () -> ShallowNetAutodiff(b_r3_ad, Q8; dict_amount = 400), reg),
        (:snadrev, "ShallowNetADRev ReLU³",
            () -> ShallowNetAutodiffReversible(b_r3_ad, Q8; dict_amount = 400), reg),
        (:vise, vise_label(sp.id, "VISE (single-term)"),
            () -> VISE(nb_v, Q8, init_v), (max_iterations = 100,)),
        (:vise_vprk2, vise_label(sp.id, "VISE (VPRKGauss(2)x2)"),
            () -> VISE(nb_v, Q8, init_v; extrapolation_integrator = VPRKGauss(2),
                extrapolation_substep = 2),
            (max_iterations = 100,)),
        (:hybrid, vise_label(sp.id, "Hybrid VISE+SiLU"),
            () -> VISE(nb_h, Q8, init_h), (max_iterations = 100,)),
        (:freeknot, "FreeKnotSpline (S=2)", () -> FreeKnotSpline(2; quadrature = Q4), (;)),
        (:densenet, "DenseNet tanh (3×3)",
            () -> DenseNet(b_dn, Q4; training_epochs = 20),
            (regularization_factor = 1e-5, max_iterations = 30))
    ]

    hotspot_rows = Any[]
    for (key, lbl, mfn, sk) in methods
        meth = mfn()
        # Warm up full integrate
        _PERF_SINK[] = integrate(pr, meth; sk...)

        # Measure residual!, initial_guess!, and full 1-step integrate
        pr1 = sp.build_lode(sp.q0, sp.p0; timespan = (0.0, h), timestep = h)
        res_bytes = -1
        ig_bytes = -1
        step_bytes = -1
        sites = Any[]
        status = :ok
        err_msg = ""
        try
            int = GeometricIntegrator(pr1, meth; sk...)
            integrate(int)  # warm up internal state
            if !(meth isa FreeKnotSpline)
                sol = GeometricSolution(pr1)
                solstep = solutionstep(int, sol[0])
                reset!(solstep, timesteps(sol)[1])
                s = current(solstep)
                params = GeometricIntegratorsBase.parameters(pr1)
                hist = history(solstep)
                initial_guess!(s, hist, params, int)
                ig_bytes = minimum(@allocated(initial_guess!(s, hist, params, int))
                for _ in 1:3)
                x_sol = copy(nlsolution(int))
                b_buf = similar(x_sol)
                res_bytes = _measure_residual_bytes(b_buf, x_sol, s, params, int)
            end
            # Warm 1-step integrate allocation
            _PERF_SINK[] = integrate(pr1, meth; sk...)
            step_bytes = minimum(@allocated(_PERF_SINK[] = integrate(pr1, meth; sk...))
            for _ in 1:5)
            if !(meth isa FreeKnotSpline)
                sites = _top_alloc_sites(
                    () -> (_PERF_SINK[] = integrate(pr1, meth; sk...)); top_k = 6)
            end
        catch e
            status = :failed
            err_msg = sprint(showerror, e)
            @warn "Hotspot audit partial failure for $lbl" exception = e
        end
        push!(hotspot_rows,
            (; key, label = lbl, res_bytes, ig_bytes, step_bytes, sites, status,
                expected_status = :ok, err_msg, env = ode_environment()))
    end

    open(joinpath(results_dir, "summary_alloc_hotspots.md"), "w") do io
        println(io, "# Allocation Hotspot Audit (`NonlinearIntegrators.jl`, Harmonic Oscillator D=1, h=0.5)")
        println(io)
        println(io, _env_line(hotspot_rows))
        println(io)
        println(io,
            "Call-site counts and KB are those of the `Profile.Allocs` sample at rate $(ALLOC_SAMPLE_RATE), not totals.")
        println(io)
        println(io,
            "| Method | Status | `residual!` bytes | `initial_guess!` bytes | 1-step `integrate` bytes | Top allocating call sites (`Profile.Allocs`, sampled) |")
        println(io, "|:--|:--|--:|--:|--:|:--|")
        for r in hotspot_rows
            top_s = r.status != :ok ?
                    "failed: " * replace(first(r.err_msg, 80), '\n' => ' ', '|' => '/') :
                    isempty(r.sites) ? "—" :
                    join(
                ["`$(s.site)` ($(s.count)×, $(round(s.bytes/1024; digits=1)) KB)"
                 for s in r.sites[1:min(3, length(r.sites))]],
                "; ")
            println(io, "| ", r.label, " | ", r.status, " | ",
                r.res_bytes < 0 ? "—" : string(r.res_bytes),
                " | ", r.ig_bytes < 0 ? "—" : string(r.ig_bytes),
                " | ", r.step_bytes < 0 ? "—" : string(r.step_bytes), " | ", top_s, " |")
        end
    end
    jldsave(joinpath(runs_dir, "index_alloc_hotspots.jld2"); hotspot_rows = hotspot_rows)
    return hotspot_rows
end
