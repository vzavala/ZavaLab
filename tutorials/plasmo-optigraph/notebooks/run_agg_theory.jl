# Theory check: graph aggregation of an LP = region-constant prices (a feasible dual of the fine LP).
#   julia --project=. run_agg_theory.jl national_plastic_data  -> agg_theory.json
# For each resolution K, solve the LP relaxation of the aggregated model, lift its balance-row prices to counties
# (every county gets its region's price), and check on the county LP relaxation:
#   1. bound: LP_K >= LP_county, and LP_K is monotone under refinement (the partitions are nested);
#   2. dual feasibility of the lifted prices on every county arc: price gain along an arc <= its shipping cost;
#   3. the gap LP_K - LP_county, and the part of it explained by shipping: sum over county arcs of
#      f*_a (cost_a - lifted price gain_a) >= 0, the complementarity violation of (x*, lifted prices) on the arcs.
include("plastic_model.jl")

function lp_with_prices(A)
    g, reg, arc = build(A)
    relax_integrality(g)
    set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1))
    t = @elapsed optimize!(g)
    demvar = Dict{Any,Tuple{Int,Int}}()
    for r in 1:A.K, p in SHIP; demvar[reg[r][:dem][p]] = (r, p); end
    price = zeros(A.K, NP)
    for (F, S) in [(AffExpr, MOI.EqualTo{Float64})], e in Plasmo.all_elements(g), c in all_constraints(e, F, S)
        for (v, a) in constraint_object(c).func.terms
            if haskey(demvar, v)
                r, p = demvar[v]; price[r, p] = dual(c); break
            end
        end
    end
    return (g=g, reg=reg, arc=arc, obj=objective_value(g), t=t, price=price)
end

# county LP and the sign convention: the true county duals must satisfy the arc condition
Af = aggregate(assign[NC])
F = lp_with_prices(Af)
flows = [value(F.g, F.arc[l, q][:f]) for l in 1:length(Af.links), q in 1:length(SHIP)]
cost(l, q) = pvc[SHIP[q]] * Af.dl[l] + pfc[SHIP[q]]
function arcviol(price_c, s)    # max over arcs of  s*(price at head - price at tail) - cost
    m = -Inf
    for (l, (u, v)) in enumerate(Af.links), (q, p) in enumerate(SHIP)
        m = max(m, s * (price_c[v, p] - price_c[u, p]) - cost(l, q))
    end
    return m
end
v1 = arcviol(F.price, 1.0); v2 = arcviol(F.price, -1.0)
S = v1 <= v2 ? 1.0 : -1.0
println("county LP $(rd(F.obj)) in $(rd(F.t, 3)) s; arc condition with true duals: $(rd(min(v1, v2), 3)) (other sign $(rd(max(v1, v2), 3)))"); flush(stdout)

out = Dict("county_lp" => rd(F.obj, 10), "levels" => [])
for K in [1, 3, 10, 30, 100, 300, 1000]
    a = assign[K]
    C = lp_with_prices(aggregate(a))
    lifted = C.price[a, :]                        # county c gets the price of its region a[c]
    viol = arcviol(lifted, S)
    ship = 0.0; intra = 0.0
    for (l, (u, v)) in enumerate(Af.links), (q, p) in enumerate(SHIP)
        f = flows[l, q]; f <= 0 && continue
        term = f * (cost(l, q) - S * (lifted[v, p] - lifted[u, p]))
        ship += term; a[u] == a[v] && (intra += f * cost(l, q))
    end
    gap = C.obj - F.obj
    r = Dict("K" => K, "lp" => rd(C.obj, 10), "gap" => rd(gap, 8), "gap_rel" => rd(gap / F.obj, 5), "lp_s" => rd(C.t, 4),
             "max_arc_violation" => rd(viol, 4), "gap_shipping" => rd(ship, 8), "gap_intra_region_shipping" => rd(intra, 8))
    println(r); flush(stdout)
    push!(out["levels"], r)
end
open(joinpath(@__DIR__, "agg_theory.json"), "w") do io; JSON.print(io, out); end
println("wrote agg_theory.json")
