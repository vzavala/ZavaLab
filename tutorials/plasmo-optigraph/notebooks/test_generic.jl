# Generic coarsening vs. the data-level coarsening of gsc.jl on the same clusters.
include("gsc.jl"); include("graph_coarsening.jl")
using .GSC, .GraphCoarsening, Random, Plasmo, JuMP, JSON

"Supply-chain grouping: clusters of sites, products, and directed cluster pairs."
function coarsen_supply_chain(g, assign)
    net, loc, tr, bal = g[:network], g[:loc], g[:tr], g[:balance]
    site = Dict(loc[n] => n for n in eachindex(net.sites))
    arc = Dict(tr[a] => a for a in eachindex(net.arcs))
    ends(u) = (a = net.arcs[arc[u]]; (assign[a.from], assign[a.to], a.prod))
    node_group(u) = haskey(site, u) ? (:cluster, assign[site[u]]) :
                    ((cf, ct, p) = ends(u); cf == ct ? (:cluster, cf) : (:arc, cf, ct, p))
    var_group(v) = (u = get_node(v); haskey(arc, u) && ((cf, ct, p) = ends(u); cf != ct) ?
                    (:flow, ends(u)...) : v)
    con_group(c) = haskey(bal, c) ? (:balance, assign[bal[c][1]], bal[c][2]) : c
    return GraphCoarsening.coarsen(g; node_group, var_group, con_group)
end

N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 150
net = make_network(; N=N, radius=0.22, seed=1)
g = build_graph(net)
rows = []
for C in [4, 8, 15, 30, 60, 100, N]
    piv, assign = pivot_assignment(net, C, Xoshiro(101))
    old = solve_graph!(GSC.coarsen(g, piv, assign))
    tg = @elapsed (cg, info) = coarsen_supply_chain(g, assign)
    new = solve_graph!(cg)
    println("C=$C data-level UB=", round(old.bound, digits=3), "  generic UB=", round(new.bound, digits=3),
            "  diff=", round(new.bound - old.bound, sigdigits=3), "  coarsen time=", round(tg, digits=2), "s  ", info.report)
    push!(rows, (C=C, data_ub=old.bound, generic_ub=new.bound, coarsen_time=tg, report=info.report))
end
open(joinpath(@__DIR__, "generic_check.json"), "w") do io; JSON.print(io, rows); end
