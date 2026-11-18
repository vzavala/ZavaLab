# Push coarse plans down to full county resolution: solve a coarse model (5% gap), give its plant counts to the
# counties inside each region (most recyclables first, where candidate sites exist), fix them, and solve the
# county model as an LP. The result is a feasible county plan; the county LP relaxation bounds it from above.
#   julia --project=. run_pushdown_county.jl national_plastic_data <time_limit_s> <mip_gap>   -> pushdown_county.json
include("plastic_model.jl")
const TL = COUNTY_TL

function plan_down(Ac, zc, f2c, Af)
    zf = zeros(Int, Af.K, NT, 2)
    for q in 1:Ac.K
        inside = sort(findall(==(q), f2c), by = r -> -Af.S[r])
        for t in 1:NT, sc in 1:2
            n = zc[q, t, sc]
            for r in inside
                n == 0 && break
                take = min(n, Af.Ns[r, t]); zf[r, t, sc] += take; n -= take
            end
        end
    end
    return zf
end
zvars(reg, K) = [reg[r][:z][t, sc] for r in 1:K, t in 1:NT, sc in 1:2]

Af = aggregate(assign[NC])
out = []
for kc in [30, 100, 300]
    Ac = aggregate(assign[kc])
    gc, regc, _ = build(Ac)
    set_optimizer(gc, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "time_limit" => TL,
        "mip_rel_gap" => GAP, "threads" => 1))
    tc = @elapsed optimize!(gc)
    zc = round.(Int, value.(Ref(gc), zvars(regc, Ac.K)))
    f2c = [assign[kc][r] for r in 1:NC]
    zf = plan_down(Ac, zc, f2c, Af)
    unplaced = sum(zc) - sum(zf)
    g, reg, _ = build(Af)
    Z = zvars(reg, Af.K)
    for i in eachindex(Z); fix(Z[i], zf[i]; force=true); end
    set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1))
    tl = @elapsed optimize!(g)
    w = objective_value(g)
    plants = [sum(zf[:, t, :]) for t in 1:NT]
    r = Dict("coarse" => kc, "coarse_time_s" => rd(tc, 4), "coarse_status" => string(termination_status(gc)),
             "coarse_welfare" => rd(objective_value(gc), 8), "coarse_bound" => rd(objective_bound(gc), 8),
             "county_lp_time_s" => rd(tl, 4), "county_welfare" => rd(w, 8), "plants" => plants, "unplaced" => unplaced,
             "plants_by_county" => [[c, t, Int(sum(zf[c, t, :]))] for c in 1:NC, t in 1:NT if sum(zf[c, t, :]) > 0],
             "processed" => [[c, t, rd(value(g, reg[c][:cons][t]), 4)] for c in 1:NC, t in 1:NT if value(g, reg[c][:cons][t]) > 1e-3])
    println("C=$kc coarse $(rd(tc,4)) s -> county plan welfare $(rd(w)) (LP $(rd(tl,4)) s), plants $(plants), unplaced $(unplaced)"); flush(stdout)
    push!(out, r)
    open(joinpath(@__DIR__, "pushdown_county.json"), "w") do io; JSON.print(io, Dict("mip_gap" => GAP, "runs" => out)); end
end
println("wrote pushdown_county.json")
