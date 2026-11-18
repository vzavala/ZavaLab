# Price zones per product in the county LP: local prices, absorbers, reach and flows for each shipped product.
#   julia --project=. run_lp_zones.jl national_plastic_data   -> lp_zones.json (also refreshes lp_reach.json)
# Reuses the basis analysis of run_lp_reach.jl. The local price of product p at county c is the marginal welfare of one
# more tonne of p available at c: price = y' db with y = B^-T c_B (exact, no dual sign conventions). On a lane that
# carries flow the arc is basic, so the price difference along it equals the lane's shipping cost.
include("run_lp_reach.jl")

obj = objective_function(g)
cv = zeros(size(Afull, 2)); for (v, a) in obj.terms; haskey(col, v) && (cv[col[v]] += a); end
y = F' \ cv[bidx]

# balance row of product p at county c: the equality row that holds dem[p] of county c
function balrow(c, p)
    j = col[reg[c][:dem][p]]
    rows, vals = findnz(Afull[:, j]); k = findfirst(i -> rowsense[i] == :eq, rows)
    return rows[k], vals[k]           # one more tonne available: sup + prod - dem + in - out = 0 gets rhs -1 (dem has coefficient -1)
end

prods = []
for (q, p) in enumerate(SHIP)
    price = zeros(NC); reach = zeros(Int, NC); endc = zeros(Int, NC); rng_ = zeros(NC); kind = fill("", NC)
    for c in 1:NC
        i, a = balrow(c, p)
        db = zeros(m); db[i] = a
        price[c] = dot(y, db)
        w = F \ db; h = hops(c)
        best = (0, c, "local"); dmax = Inf
        for k in findall(abs.(w) .> 1e-9)
            j = bidx[k]; r = w[k]
            hh = minimum(cc == 0 ? typemax(Int) : h[cc] for cc in ccounty[j]); hh == typemax(Int) && continue
            reach[c] = max(reach[c], hh)
            lim = r > 0 ? (cub[j] - cval[j]) / r : (cval[j] - clb[j]) / -r; dmax = min(dmax, lim)
            (startswith(ctype[j], "flow") || occursin("slack", ctype[j])) && continue
            hh >= best[1] && (best = (hh, first(cc for cc in ccounty[j] if cc > 0 && h[cc] == hh), ctype[j]))
        end
        endc[c] = best[2]; kind[c] = best[3]; rng_[c] = min(dmax, 1e12)
    end
    # flows of this product on lanes
    fl = Tuple{Int,Int,Float64}[]
    for l in 1:length(Af.links)
        f = value(g, arc[l, q][:f]); f > 1.0 && push!(fl, (Af.links[l]..., f))
    end
    # check: price difference along used lanes = shipping cost
    err = maximum((abs(price[v] - price[u] - (pvc[p] * Af.dl[l] + pfc[p])) for l in 1:length(Af.links) for (u, v) in [Af.links[l]]
                   if value(g, arc[l, q][:f]) > 1.0); init=0.0)
    nz = length(unique(endc))
    bas = sort(collect(Dict(e => count(==(e), endc) for e in unique(endc))), by = x -> -x[2])
    println("$(pname[p]): price range $(rd(minimum(price), 4))..$(rd(maximum(price), 4)) \$/t, $(length(fl)) lanes used, zones $nz (largest $(bas[1:min(3, end)])), median reach $(sort(reach)[NC ÷ 2]), lane check max err $(rd(err, 3))")
    flush(stdout)
    push!(prods, Dict("product" => pname[p], "index" => p, "ship_cost_per_t_km" => pvc[p], "ship_fixed_per_t" => pfc[p],
        "price" => rd.(price, 5), "reach" => reach, "end_county" => endc, "absorber_kind" => kind, "range_t" => rd.(rng_, 4),
        "flows" => [[u, v, rd(f, 4)] for (u, v, f) in fl], "lane_price_check_max_err" => rd(err, 3),
        "zones" => nz, "largest_zones" => [[e, n] for (e, n) in bas[1:min(10, end)]]))
end
open(joinpath(@__DIR__, "lp_zones.json"), "w") do io
    JSON.print(io, Dict("counties" => NC, "lon" => rd.(lon, 6), "lat" => rd.(lat, 6), "names" => cname, "products" => prods,
        "plants" => [[c, t, Int(zf[c, t, 1] + zf[c, t, 2])] for c in 1:NC, t in 1:NT if zf[c, t, 1] + zf[c, t, 2] > 0], "techs" => tname))
end
println("wrote lp_zones.json")
