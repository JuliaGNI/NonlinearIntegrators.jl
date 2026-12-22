# The example under "Getting started" of `docs/src/index.md`, run as the page shows it. The test
# reads the code block from the page, in a module that loads nothing beyond the block's own
# `using` lines, so a name that the block does not bring into scope is an error here too.

using Test

page = read(joinpath(@__DIR__, "..", "..", "docs", "src", "index.md"), String)
section = page[first(findfirst("## Getting started", page)):end]
code = String(match(r"```julia\n(.*?)```"s, section).captures[1])

# The block loads its packages while it runs. It runs outside the testset, so that the testset
# starts with their methods visible.
scope = Module(:GettingStarted)
include_string(scope, code, "docs/src/index.md")
sol = getglobal(scope, :sol)

@testset "Getting started example of index.md" begin
    @test string(sol.retcode) == "Success"
    @test iszero(sol.stats.nnonlinconvfail)
    @test sol.t[end] ≈ 10
    # The oscillator has the frequency √k with k = 1/2, and starts at q = 1, p = 0. The largest
    # distance to the exact solution is 3e-12 over the 100 steps.
    @test maximum(abs(sol.q[n][1] - cos(sqrt(0.5) * sol.t[n]))
    for n in 0:(length(sol.t) - 1)) < 1e-5
end
