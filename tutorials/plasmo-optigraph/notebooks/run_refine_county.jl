# Coarse integers, then full resolution: refine a pushed-down coarse plan with a restricted county MIP.
#   julia --project=. run_refine_county.jl national_plastic_data <time_limit_s> <mip_gap> <coarse_K> <variant>
#     -> refine_<variant>_<coarse_K>.json
# variant "where": the coarse plan fixes how many plants of each technology and scale go in each coarse region;
#                  the county MIP only decides which counties inside the region get them.
# variant "near":  plants of a technology are allowed only in coarse regions where the coarse plan built that
#                  technology; counts are free (up to the county sites).
# Both are restrictions of the county model, warm-started from the pushed-down plan, so every plan is feasible for the
# full county model and can only improve on the pushdown.
include("plastic_model.jl")
const TL = COUNTY_TL
const KC = parse(Int, ARGS[4]); const VAR = ARGS[5]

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

Ac = aggregate(assign[KC]); Af = aggregate(assign[NC])
gco, regc, _ = build(Ac)
set_optimizer(gco, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "time_limit" => TL,
    "mip_rel_gap" => GAP, "threads" => 1))
tc = @elapsed optimize!(gco)
zc = round.(Int, value.(Ref(gco), zvars(regc, Ac.K)))
f2c = assign[KC]
zf = plan_down(Ac, zc, f2c, Af)

# pushed-down plan: fix integers, solve the county LP -> feasible plan and warm start
g, reg, _ = build(Af)
Z = zvars(reg, Af.K)
for i in eachindex(Z); fix(Z[i], zf[i]; force=true); end
set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1))
tp = @elapsed optimize!(g)
wp = objective_value(g)
xs = value.(Ref(g), all_variables(g))
println("C=$KC coarse $(rd(tc, 4)) s, pushdown $(rd(wp)) in $(rd(tp, 4)) s"); flush(stdout)

# restricted county MIP
g, reg, _ = build(Af)
Z = zvars(reg, Af.K)
nfix = Ref(0); nlink = Ref(0)
for q in 1:Ac.K
    inside = findall(==(q), f2c)
    for t in 1:NT
        built = sum(zc[q, t, :]) > 0
        for sc in 1:2
            if VAR == "where"
                if zc[q, t, sc] == 0
                    for c in inside; fix(reg[c][:z][t, sc], 0.0; force=true); nfix[] += 1; end
                else
                    @linkconstraint(g, sum(reg[c][:z][t, sc] for c in inside) == zc[q, t, sc]); nlink[] += 1
                end
            elseif VAR == "near" && !built
                for c in inside; fix(reg[c][:z][t, sc], 0.0; force=true); nfix[] += 1; end
            end
        end
    end
end
free_int = sum(!is_fixed(Z[c, t, sc]) && Af.Ns[c, t] > 0 for c in 1:Af.K, t in 1:NT, sc in 1:2)
for (v, x) in zip(all_variables(g), xs); is_fixed(v) || set_start_value(v, x); end
set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "time_limit" => TL,
    "mip_rel_gap" => GAP, "threads" => 1))
ts = @elapsed optimize!(g)
ok = hasvals(g)
w = ok ? objective_value(g) : NaN
bnd = try objective_bound(g) catch; w end
zv = ok ? round.(Int, value.(Ref(g), Z)) : zf
res = Dict("coarse" => KC, "variant" => VAR, "mip_gap" => GAP, "time_limit_s" => TL,
    "coarse_time_s" => rd(tc, 4), "coarse_welfare" => rd(objective_value(gco), 8), "coarse_bound" => rd(objective_bound(gco), 8),
    "pushdown_welfare" => rd(wp, 8), "pushdown_lp_s" => rd(tp, 4),
    "fixed_off" => nfix[], "count_links" => nlink[], "free_integers" => free_int,
    "solve_s" => rd(ts, 4), "status" => string(termination_status(g)), "welfare" => rd(w, 8), "bound_restricted" => rd(bnd, 8),
    "plants" => [sum(zv[:, t, :]) for t in 1:NT],
    "plants_by_county" => [[c, t, Int(sum(zv[c, t, :]))] for c in 1:Af.K, t in 1:NT if sum(zv[c, t, :]) > 0])
println(Dict(k => v for (k, v) in res if k != "plants_by_county")); flush(stdout)
open(joinpath(@__DIR__, "refine_$(VAR)_$(KC).json"), "w") do io; JSON.print(io, res); end
