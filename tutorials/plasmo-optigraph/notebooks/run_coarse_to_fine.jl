# Coarse-to-fine acceleration on the national plastic supply chain.
#   julia --project=. run_coarse_to_fine.jl national_plastic_data <time_limit_s> <mip_gap>   -> coarse_to_fine.json
#
# For nested resolutions C (coarse) and F (fine), solve C first, then F four ways:
#   base     F as is
#   cut      F + "welfare <= UB_C"                  (valid: C is a relaxation of F)
#   warm     F + cut + MIP start from the coarse plan pushed down to F
#   restrict F + cut + start, with plants fixed off wherever C built none of that technology
#            in the enclosing coarse region (a restriction: its plan is feasible for F,
#            so UB_C together with its welfare certifies a gap; it may miss the F optimum)
# Pushing the coarse plan down: each coarse region's plant counts (per technology and scale)
# go to the fine regions inside it with the most recyclables supply and free candidate sites;
# with those plants fixed, F is an LP whose solution is a feasible F plan.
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
addcut!(g, ub) = @linkconstraint(g, objective_function(g) <= ub)
setopt!(g) = set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false,
    "time_limit" => TL, "mip_rel_gap" => GAP, "threads" => 1))
function run!(g)
    setopt!(g)
    t = @elapsed optimize!(g)
    obj = hasvals(g) ? objective_value(g) : NaN
    bnd = try objective_bound(g) catch; obj end
    return Dict("time_s" => rd(t, 4), "status" => string(termination_status(g)), "welfare" => rd(obj, 8), "bound" => rd(bnd, 8))
end

results = []
for (kc, kf) in [(30, 300), (100, 1000)]
    Ac = aggregate(assign[kc]); Af = aggregate(assign[kf])
    f2c = [assign[kc][findfirst(==(r), assign[kf])] for r in 1:Af.K]
    # --- coarse solve
    gc, regc, _ = build(Ac)
    rc = run!(gc)
    ubC = rc["bound"]
    zc = round.(Int, value.(Ref(gc), zvars(regc, Ac.K)))
    println("C=$kc: $(rc)"); flush(stdout)
    rec = Dict{String,Any}("coarse" => kc, "fine" => kf, "coarse_run" => rc, "ub_coarse" => ubC)
    # --- base
    g, reg, _ = build(Af); rec["base"] = run!(g)
    println("  F=$kf base: $(rec["base"])"); flush(stdout)
    # --- cut
    g, reg, _ = build(Af); addcut!(g, ubC); rec["cut"] = run!(g)
    println("  F=$kf cut: $(rec["cut"])"); flush(stdout)
    # --- coarse plan pushed down, completed by an LP (a feasible fine plan)
    zf = plan_down(Ac, zc, f2c, Af)
    g, reg, _ = build(Af)
    Z = zvars(reg, Af.K)
    for i in eachindex(Z); fix(Z[i], zf[i]; force=true); end
    setopt!(g); tlp = @elapsed optimize!(g)
    heur = objective_value(g); xs = value.(Ref(g), all_variables(g))
    rec["pushed_down_plan"] = Dict("welfare" => rd(heur, 8), "lp_time_s" => rd(tlp, 4),
        "certified_gap" => rd((ubC - heur) / ubC, 4))
    println("  F=$kf coarse plan pushed down: welfare $(rd(heur)) in $(rd(tlp,4)) s, certified gap $(rd((ubC-heur)/ubC,4))"); flush(stdout)
    # --- warm: cut + MIP start from that plan
    g, reg, _ = build(Af); addcut!(g, ubC)
    for (v, x) in zip(all_variables(g), xs); set_start_value(v, x); end
    rec["warm"] = run!(g)
    println("  F=$kf warm: $(rec["warm"])"); flush(stdout)
    # --- restrict: plants off where the coarse plan has none of that technology (plus cut and start)
    g, reg, _ = build(Af); addcut!(g, ubC)
    nfix = 0
    for r in 1:Af.K, t in 1:NT
        if sum(zc[f2c[r], t, :]) == 0
            for sc in 1:2; fix(reg[r][:z][t, sc], 0.0; force=true); nfix += 1; end
        end
    end
    for (v, x) in zip(all_variables(g), xs); is_fixed(v) || set_start_value(v, x); end
    rr = run!(g); rr["fixed_integers"] = nfix
    rr["certified_gap"] = rd((ubC - rr["welfare"]) / ubC, 4)
    rec["restrict"] = rr
    println("  F=$kf restrict: $(rr)"); flush(stdout)
    push!(results, rec)
    open(joinpath(@__DIR__, "coarse_to_fine.json"), "w") do io
        JSON.print(io, Dict("mip_gap" => GAP, "time_limit_s" => TL, "pairs" => results))
    end
end
println("wrote coarse_to_fine.json")
