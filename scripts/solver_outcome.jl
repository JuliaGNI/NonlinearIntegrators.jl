# The outcome of the step solves of one run, read the same way by `ode_benchmark.jl` and
# `run_convergence.jl`.

"""
    solver_outcome(result) -> (; retcode, n_failed, max_residual)

The return code of a run as a `String`, the number of its step solves that failed, and the largest
absolute residual norm that a step solve returned. `result` is a solution, or the tuple of a
network integrator, whose first entry is the solution. The residual is returned as it is, also
where it is not finite.
"""
function solver_outcome(result)
    sol = result isa Tuple ? first(result) : result
    return (; retcode = string(sol.retcode), n_failed = sol.stats.nnonlinconvfail,
        max_residual = sol.stats.maxfnorm)
end
