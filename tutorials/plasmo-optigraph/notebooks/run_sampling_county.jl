# Graph sampling (Ma & Zavala, gSC) on the full county model of the national plastic supply chain.
#   julia --project=. run_sampling_county.jl national_plastic_data <time_limit_s> <mip_gap> <fraction> <seed>
#     -> sampling_<fraction>_<seed>.json
# Keep a random fraction of the neighbor-county lanes (both directions of a kept pair) and drop the rest.
# The sampled model is a restriction of the county model, so any plan it finds is feasible for the full model
# and its welfare is a lower bound on the county optimum (an upper bound on cost, in the paper's setting).
# The county LP relaxation and the coarse models bound the optimum from above.
include("plastic_model.jl")
const TL = COUNTY_TL
const FRAC = parse(Float64, ARGS[4]); const SEED = parse(Int, ARGS[5])
const TREE = length(ARGS) >= 6 && ARGS[6] == "tree"   # keep a minimum spanning tree of lanes, then sample the rest

A = aggregate(assign[NC])                              # county model: regions are counties
pairsU = unique([(min(u, v), max(u, v)) for (u, v) in A.links])
rng = Xoshiro(SEED)
pdist = Dict((min(u, v), max(u, v)) => A.dl[i] for (i, (u, v)) in enumerate(A.links))
tree = Set{Tuple{Int,Int}}()
if TREE                                   # Kruskal: shortest-total-length spanning forest of the county graph
    par = collect(1:A.K); f(x) = par[x] == x ? x : (par[x] = f(par[x]))
    for e in sort(pairsU, by = e -> pdist[e])
        a, b = f(e[1]), f(e[2])
        a != b && (par[a] = b; push!(tree, e))
    end
end
rest = [e for e in pairsU if !(e in tree)]
keep = union(tree, Set(rest[randperm(rng, length(rest))[1:round(Int, FRAC * length(rest))]]))
idx = [i for (i, (u, v)) in enumerate(A.links) if (min(u, v), max(u, v)) in keep]
As = (K=A.K, S=A.S, Dc=A.Dc, Ns=A.Ns, links=A.links[idx], dl=A.dl[idx])
tb = @elapsed (g, reg, arcn) = build(As)
set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "time_limit" => TL,
    "mip_rel_gap" => GAP, "threads" => 1))
ts = @elapsed optimize!(g)
ok = hasvals(g)
w = ok ? objective_value(g) : NaN
bnd = try objective_bound(g) catch; w end
plants = ok ? [sum(round(Int, value(g, reg[c][:z][t, sc])) for c in 1:A.K, sc in 1:2) for t in 1:NT] : Int[]
res = Dict("fraction" => FRAC, "seed" => SEED, "tree" => TREE, "tree_lanes" => length(tree), "lanes_kept" => length(keep), "lanes_total" => length(pairsU),
           "arcs" => length(idx), "vars" => num_variables(g), "build_s" => rd(tb, 4), "solve_s" => rd(ts, 4),
           "mip_gap" => GAP, "status" => string(termination_status(g)), "welfare" => rd(w, 8), "bound_sampled" => rd(bnd, 8), "plants" => plants,
           "plants_by_county" => ok ? [[c, t, Int(sum(round(Int, value(g, reg[c][:z][t, sc])) for sc in 1:2))] for c in 1:A.K, t in 1:NT if sum(value(g, reg[c][:z][t, sc]) for sc in 1:2) > 0.5] : [])
println(Dict(k => v for (k, v) in res if k != "plants_by_county")); flush(stdout)
open(joinpath(@__DIR__, "sampling_$(TREE ? "tree_" : "")$(FRAC)_$(SEED).json"), "w") do io; JSON.print(io, res); end
