# Neighbor arcs vs. all-pairs arcs on the national plastic supply chain (the paper's modeling trick).
#   julia --project=. run_neighbors.jl national_plastic_data <time_limit_s> <mip_gap>   -> neighbors.json
#
# At each resolution K, the same regions and data are modeled twice, with arc costs from the great-circle
# distance between region centroids in both cases (so only the arc set differs):
#   neighbors  arcs only between regions whose counties touch (~ c*K arcs); long hauls go hop by hop
#   allpairs   a direct arc between every two regions (K(K-1) arcs per product)
# The county data itself already uses neighbor arcs: 18,328 directed arcs instead of 3108*3107 = 9.66 million.
include("plastic_model.jl")
const TL = COUNTY_TL

function regions_with_links(a, mode)
    A = aggregate(a)
    cx = [mean(lon[a .== q]) for q in 1:A.K]; cy = [mean(lat[a .== q]) for q in 1:A.K]
    links = mode == :neighbors ? A.links : [(u, v) for u in 1:A.K for v in 1:A.K if u != v]
    dl = [gc(cx[u], cy[u], cx[v], cy[v]) for (u, v) in links]
    return (K=A.K, S=A.S, Dc=A.Dc, Ns=A.Ns, links=links, dl=dl)
end

rows = []
for k in [10, 30, 100, 300]
    for mode in (:neighbors, :allpairs)
        A = regions_with_links(assign[k], mode)
        tb = @elapsed (g, reg, arcn) = build(A)
        nv = num_variables(g)
        set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false,
            "time_limit" => TL, "mip_rel_gap" => GAP, "threads" => 1))
        ts = @elapsed optimize!(g)
        ok = hasvals(g)
        obj = ok ? objective_value(g) : NaN
        bnd = try objective_bound(g) catch; obj end
        plants = ok ? [sum(round(Int, value(g, reg[q][:z][t, sc])) for q in 1:A.K, sc in 1:2) for t in 1:NT] : Int[]
        # average shipping hops are not defined for all-pairs; report total tonne-km shipped instead
        tkm = ok ? sum(value(g, arcn[l, q][:f]) * A.dl[l] for l in 1:length(A.links), q in 1:length(SHIP)) : NaN
        r = Dict("K" => k, "mode" => string(mode), "links" => length(A.links), "vars" => nv, "build_s" => rd(tb, 4),
                 "solve_s" => rd(ts, 4), "status" => string(termination_status(g)), "welfare" => rd(obj, 8),
                 "bound" => rd(bnd, 8), "plants" => plants, "tonne_km" => rd(tkm, 6))
        println(@sprintf("K=%4d %-9s links=%7d vars=%8d build=%.1fs solve=%.1fs %s welfare=%.5e bound=%.5e plants=%s",
                         k, mode, length(A.links), nv, tb, ts, r["status"], obj, bnd, plants)); flush(stdout)
        push!(rows, r)
        open(joinpath(@__DIR__, "neighbors.json"), "w") do io
            JSON.print(io, Dict("mip_gap" => GAP, "time_limit_s" => TL, "techs" => tname,
                                "county_arcs" => length(arcs), "county_all_pairs" => NC * (NC - 1), "runs" => rows))
        end
    end
end
println("wrote neighbors.json")
