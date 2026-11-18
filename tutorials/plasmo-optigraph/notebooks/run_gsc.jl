# Run the gSC bounding experiment and write results.json for the tutorial page.
#   julia --project=. run_gsc.jl [N]
include("gsc.jl")
using .GSC, Random, JSON, Plasmo

N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 150
net = make_network(; N=N, radius=0.22, seed=1)
println("sites=", length(net.sites), " arcs=", length(net.arcs))

t_build = @elapsed g = build_graph(net)
full = solve_graph!(g)
println("FULL  obj=", round(full.obj, digits=1), " bound=", round(full.bound, digits=1),
        " t=", round(full.time, digits=2), " status=", full.status, " vars=", full.nvars)

seeds = 1:3
coarse_runs = []
for C in [4, 8, 15, 30, 60, 100, N]
    C > N && continue
    best = nothing
    for s in seeds
        piv, assign = pivot_assignment(net, C, Xoshiro(100 + s))
        cg = coarsen(g, piv, assign)
        r = solve_graph!(cg)
        println("  C=$C seed=$s UB=", round(r.bound, digits=1), " t=", round(r.time, digits=2), " vars=", r.nvars)
        rec = (C=C, seed=s, ub=r.bound, obj=r.obj, time=r.time, nvars=r.nvars, nnodes=r.nnodes,
               nedges=r.nedges, status=r.status, pivots=piv, assign=assign,
               arcs=[(a.from, a.to, a.prod) for a in cg[:network].arcs])
        (best === nothing || rec.ub < best.ub) && (best = rec)
        C == N && break
    end
    push!(coarse_runs, best)
end

sample_runs = []
for frac in [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    best = nothing
    for s in seeds
        sg = sample_arcs(g, frac, Xoshiro(200 + s))
        r = solve_graph!(sg)
        println("  frac=$frac seed=$s LB=", round(r.obj, digits=1), " t=", round(r.time, digits=2))
        rec = (frac=frac, seed=s, lb=r.obj, time=r.time, nvars=r.nvars, status=r.status,
               narcs=length(sg[:network].arcs))
        (best === nothing || rec.lb > best.lb) && (best = rec)
    end
    push!(sample_runs, best)
end

# undirected neighbor pairs for drawing the map
pairs = unique([(min(a.from, a.to), max(a.from, a.to)) for a in net.arcs])
site_info = [(x=s.xy[1], y=s.xy[2],
              sup=length(s.S), d2=count(d -> d.prod == 2, s.D), d3=count(d -> d.prod == 3, s.D),
              t1=count(t -> t.γ[1] < 0, s.T), t2=count(t -> t.γ[2] < 0, s.T)) for s in net.sites]

out = Dict(
    "N" => N, "narcs" => length(net.arcs), "build_time" => t_build,
    "full" => full, "coarse" => coarse_runs, "sample" => sample_runs,
    "sites" => site_info, "pairs" => pairs,
)
open(joinpath(@__DIR__, "results.json"), "w") do io
    JSON.print(io, out)
end
println("wrote results.json")
