# Scaling: exact solve vs. coarsened (upper bound) vs. sampled (lower bound).
#   julia --project=. run_scaling.jl
include("gsc.jl")
using .GSC, Random, JSON, Plasmo
rows = []
for N in [150, 300, 450, 600]
    net = make_network(; N=N, radius=0.22, seed=1)
    tb = @elapsed g = build_graph(net)
    full = solve_graph!(g; time_limit=600.0)
    piv, assign = pivot_assignment(net, 40, Xoshiro(7))
    tc = @elapsed cg = coarsen(g, piv, assign)
    c = solve_graph!(cg)
    ts = @elapsed sg = sample_arcs(g, 0.2, Xoshiro(8))
    s = solve_graph!(sg; time_limit=600.0)
    r = (N=N, arcs=length(net.arcs), build=tb, full_obj=full.obj, full_bound=full.bound,
         full_time=full.time, full_status=full.status, full_vars=full.nvars,
         ub=c.bound, ub_time=c.time + tc, ub_vars=c.nvars, lb=s.obj, lb_time=s.time + ts, lb_vars=s.nvars)
    println(r); flush(stdout)
    push!(rows, r)
    open(joinpath(@__DIR__, "scaling.json"), "w") do io; JSON.print(io, rows); end
end
