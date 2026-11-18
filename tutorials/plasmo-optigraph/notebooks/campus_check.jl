# Cross-check for tutorial/steps/96c_campus.py: the illustrative multi-period campus pathway LP, built as a Plasmo
# OptiGraph (one subgraph per 5-year period, one node per (period, technology); product balances are link constraints
# inside a period, capacity carry-over links consecutive periods) and solved with HiGHS. Compares objective, cost
# (without carbon payments) and cumulative emissions with campus_js.json (the step's browser LP, run in node).
using Plasmo, JuMP, HiGHS, JSON, Printf
J = JSON.parsefile(joinpath(@__DIR__, "campus_js.json"))
NT, Y = 6, 5
d = Dict(:E => 400.0, :H => 700.0, :C => 220.0)
EF = Dict("fast" => [0.56, 0.44, 0.32, 0.20, 0.11, 0.05], "slow" => [0.56, 0.52, 0.48, 0.44, 0.40, 0.36])
lin(a, b) = [a + (b - a) * i / (NT - 1) for i in 0:NT-1]
CAPEX = Dict("base" => Dict(:pv => lin(1500, 900), :hp => lin(1200, 800), :eboiler => lin(150, 150)),
             "low"  => Dict(:pv => lin(1100, 600), :hp => lin(800, 500),  :eboiler => lin(150, 150)))
TECH = [:grid, :wind, :chp, :boiler, :hp, :eboiler, :chiller, :pv]; NEW = [:hp, :eboiler, :pv]
γ = Dict((k, q) => 0.0 for k in TECH, q in (:E, :H, :C))   # per unit of output x
for k in (:grid, :wind, :chp, :pv); γ[k, :E] = 1.0; end
γ[:chp, :H] = 0.45 / 0.33; γ[:boiler, :H] = 1.0; γ[:hp, :H] = 1.0; γ[:eboiler, :H] = 1.0; γ[:chiller, :C] = 1.0
γ[:hp, :E] = -1 / 3; γ[:eboiler, :E] = -1 / 0.99; γ[:chiller, :E] = -1 / 5
κ = Dict(:hp => 8.76 * 0.5, :eboiler => 8.76 * 0.6, :pv => 8.76 * 0.17)
c(k, t) = Dict(:grid => 70.0, :wind => 90.0, :chp => 25 / 0.33 + 10, :boiler => 25 / 0.85 + 3, :hp => 5.0, :eboiler => 2.0, :chiller => 2.0, :pv => 0.0)[k]
e(k, t, grid) = k == :grid ? EF[grid][t] : k == :chp ? 0.18 / 0.33 : k == :boiler ? 0.18 / 0.85 : 0.0
function campus(price, grid, costs)
    β(k, t) = CAPEX[costs][k][t] / 1000 * 0.078 * Y * (NT - t + 1)
    g = OptiGraph()
    period = [add_subgraph(g) for t in 1:NT]
    n = Dict()
    for t in 1:NT, k in TECH
        nd = n[t, k] = add_node(period[t])
        @variable(nd, x >= 0)
        cost = 5 * (c(k, t) + price * e(k, t, grid)) / 1000 * x
        if k in NEW
            @variable(nd, K >= 0); @variable(nd, B >= 0)
            @constraint(nd, x <= κ[k] * K)
            cost += β(k, t) * B
        end
        k == :chp && @constraint(nd, x <= 150 * 8.76 * 0.85)
        k == :hp && @constraint(nd, x <= 0.7 * d[:H])
        k == :pv && @constraint(nd, K <= 100)
        k == :chiller && @constraint(nd, x >= d[:C])     # cooling is served by chillers alone
        @objective(nd, Min, cost)
    end
    for t in 1:NT, q in (:E, :H)
        @linkconstraint(period[t], sum(γ[k, q] * n[t, k][:x] for k in TECH if γ[k, q] != 0) >= d[q])
    end
    for t in 1:NT, k in NEW
        Kprev = t == 1 ? 0.0 : n[t-1, k][:K]
        @linkconstraint(g, n[t, k][:K] == Kprev + n[t, k][:B])
    end
    set_to_node_objectives(g)
    set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false))
    optimize!(g)
    xv(t, k) = value(g, n[t, k][:x])
    em = [sum(e(k, t, grid) * xv(t, k) for k in TECH) for t in 1:NT]
    sysc = sum(5 * c(k, t) * xv(t, k) / 1000 for t in 1:NT, k in TECH) + sum(β(k, t) * value(g, n[t, k][:B]) for t in 1:NT, k in NEW)
    (obj = objective_value(g), cost = sysc, cum = 5 * sum(em) / 1000, em = em, nlinks = num_local_link_constraints(g), nsub = length(local_subgraphs(g)))
end
worst = (0.0, 0.0, 0.0); nmis = 0
for (key, r) in J
    grid, costs, p = split(key, "_"); r2 = campus(parse(Float64, p), grid, costs)
    dobj = abs(r2.obj - r["obj"]); dcost = abs(r2.cost - r["cost"]); dcum = abs(r2.cum - r["cum"])
    global worst = max.(worst, (dobj, dcost, dcum))
    (dobj > 1e-3 || dcost > 0.05 || dcum > 1e-3) && (global nmis += 1; @printf("%-16s obj %.3f vs %.3f  cost %.2f vs %.2f  cum %.4f vs %.4f\n", key, r2.obj, r["obj"], r2.cost, r["cost"], r2.cum, r["cum"]))
end
@printf("cases %d, mismatches %d, worst |Δobj| %.2e, |Δcost| %.2e, |Δcum| %.2e\n", length(J), nmis, worst...)
for key in ("fast_base_0", "fast_base_120", "fast_base_200", "fast_base_300", "slow_base_120", "fast_low_120")
    grid, costs, p = split(key, "_"); r = campus(parse(Float64, p), grid, costs)
    @printf("%-14s cost %.1f M\$  cum %.3f Mt  em %s  links %d subgraphs %d\n", key, r.cost, r.cum, string(round.(Int, r.em)), r.nlinks, r.nsub)
end
