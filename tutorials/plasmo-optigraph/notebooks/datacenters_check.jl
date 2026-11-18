# Cross-check for tutorial/steps/96b_datacenters.py: the 3-bus, 24-hour market with a battery and
# spatial/temporal virtual links, built as a Plasmo OptiGraph (one node per (bus, hour)) and solved with HiGHS.
# Reads datacenters_js.json (data + browser results dumped from the step's JS) and compares cost, LMPs (duals of
# the balance link constraints), curtailment and the flexibility index for all 8 toggle combinations.
using Plasmo, JuMP, HiGHS, JSON, Printf

J = JSON.parsefile(joinpath(@__DIR__, "datacenters_js.json"))
D = J["data"]
H = 24
wind = Float64.(D["wind"]); loadA = Float64.(D["loadA"]); loadB = Float64.(D["loadB"])
dc = [Float64.(D["dc"][1]), Float64.(D["dc"][2])]
dcbus = [1, 2] .+ 1                       # 1-based buses: 1 wind, 2 A, 3 B
dccap = Float64.(D["dcCap"])
gens = [(bus = g["bus"] + 1, c = Float64(g["c"]), cap = g["cap"]) for g in D["gens"]]
lines = [(l[1] + 1, l[2] + 1, Float64(l[3])) for l in D["lines"]]
bat = D["bat"]; Pb = Float64(bat["P"]); Eb = Float64(bat["E"]); η = Float64(bat["eta"]); bbus = bat["bus"] + 1
frac, L, cs, ct, cflow, shedc = D["frac"], D["L"], D["cs"], D["ct"], D["flow"], D["shed"]
cityload(b, t) = b == 2 ? loadA[t] : b == 3 ? loadB[t] : 0.0

function model(o; flexmode = false)
    g = OptiGraph()
    @optinode(g, n[1:3, 1:H]); NB = Dict{Tuple{Int,Int},Any}()
    for b in 1:3, t in 1:H
        nd = n[b, t]
        gi = [i for i in eachindex(gens) if gens[i].bus == b]
        @variable(nd, 0 <= p[i in gi] <= (gens[i].cap === nothing ? wind[t] : Float64(gens[i].cap)))
        nb = [(e, j) for (e, (i, j, _)) in enumerate(lines) if i == b]
        nb = vcat(nb, [(e, i) for (e, (i, j, _)) in enumerate(lines) if j == b])
        @variable(nd, 0 <= f[k in 1:length(nb)] <= lines[nb[k][1]][3])   # power sent from b to neighbor nb[k][2]
        NB[(b, t)] = nb
        @variable(nd, sh >= 0)
        if flexmode; fix(sh, 0.0; force = true); end
        k = findfirst(==(b), dcbus)
        @variable(nd, 0 <= vs <= ((o.sp && k !== nothing) ? frac * dc[k][t] : 0.0))   # spatial link out of this DC
        @variable(nd, 0 <= vt[l in 1:L] <= ((o.tm && k !== nothing && t + l <= H) ? frac * dc[k][t] : 0.0))
        @constraint(nd, sum(vt) <= ((o.tm && k !== nothing) ? frac * dc[k][t] : 0.0))
        if b == bbus && o.bat
            @variable(nd, 0 <= soc <= Eb); @variable(nd, 0 <= ch <= Pb); @variable(nd, 0 <= dis <= Pb)
        end
        flexmode || @objective(nd, Min, sum(gens[i].c * p[i] for i in gi; init = 0.0) + shedc * sh + cflow * sum(f) + cs * vs +
                                        ct * sum(l * vt[l] for l in 1:L))
    end
    if o.bat
        @linkconstraint(g, n[bbus, 1][:soc] == Eb / 2 + η * n[bbus, 1][:ch] - n[bbus, 1][:dis] / η)
        @linkconstraint(g, [t in 2:H], n[bbus, t][:soc] == n[bbus, t-1][:soc] + η * n[bbus, t][:ch] - n[bbus, t][:dis] / η)
        @constraint(n[bbus, H], n[bbus, H][:soc] >= Eb / 2)
    end
    α = nothing
    if flexmode
        @variable(n[1, 1], α >= 0); α = n[1, 1][:α]
    end
    bal = Dict{Tuple{Int,Int},Any}()
    for b in 1:3, t in 1:H
        inflow = zero(GenericAffExpr{Float64,Plasmo.NodeVariableRef})
        for bb in 1:3, (k, (e, j)) in enumerate(NB[(bb, t)])
            j == b && add_to_expression!(inflow, n[bb, t][:f][k])
        end
        batt = (o.bat && b == bbus) ? n[b, t][:dis] - n[b, t][:ch] : 0.0
        k = findfirst(==(b), dcbus)
        virt = zero(GenericAffExpr{Float64,Plasmo.NodeVariableRef})    # net load moved away from (b, t)
        if k !== nothing
            m = 3 - k
            add_to_expression!(virt, n[b, t][:vs]); add_to_expression!(virt, -1.0, n[dcbus[m], t][:vs])
            for l in 1:L
                add_to_expression!(virt, n[b, t][:vt][l])
                t - l >= 1 && add_to_expression!(virt, -1.0, n[b, t-l][:vt][l])
            end
        end
        dload = cityload(b, t) + (k === nothing ? 0.0 : dc[k][t])
        rhs = flexmode ? dload + α * cityload(b, t) : dload
        bal[(b, t)] = @linkconstraint(g, sum(n[b, t][:p]) + n[b, t][:sh] + inflow - sum(n[b, t][:f]) + batt + virt == rhs)
    end
    # server capacity at each data center
    for k in 1:2, t in 1:H
        b = dcbus[k]; m = 3 - k
        incoming = n[dcbus[m], t][:vs] + sum(n[b, t-l][:vt][l] for l in 1:L if t - l >= 1; init = 0.0)
        @linkconstraint(g, dc[k][t] - n[b, t][:vs] - sum(n[b, t][:vt]) + incoming <= dccap[k])
    end
    flexmode ? @objective(g, Max, α) : set_to_node_objectives(g)
    set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false))
    optimize!(g)
    return g, n, bal, α
end

println("cfg   cost(Plasmo)   cost(JS)   std(Plasmo) std(JS)  curt  flex(Plasmo) flex(JS)  max|LMP-JS|")
for key in ["000", "100", "010", "001", "110", "101", "011", "111"]
    o = (bat = key[1] == '1', sp = key[2] == '1', tm = key[3] == '1')
    g, n, bal, _ = model(o)
    cost = objective_value(g)
    P = [dual(bal[(b, t)]) for b in 1:3, t in 1:H]
    P = abs.(P)   # sign convention: report as $/MWh
    std = sqrt(sum((P .- sum(P) / length(P)) .^ 2) / length(P))
    curt = sum(wind[t] - value(n[1, t][:p][1]) for t in 1:H)
    gf, _, _, α = model(o; flexmode = true)
    flexv = value(α)
    R = J["res"][key]
    Pjs = [R["P"][b][t] for b in 1:3, t in 1:H]
    @printf("%s  %12.2f %12.2f  %8.2f %8.2f  %5.1f  %8.4f %8.4f  %6.2f\n", key, cost, R["cost"], std, R["std"], curt, flexv, R["flex"],
            maximum(abs.(P .- Pjs)))
end
let o = (bat = false, sp = true, tm = true)
    g, n, bal, _ = model(o)
    P = abs.([dual(bal[(b, t)]) for b in 1:3, t in 1:H]); Pjs = [J["res"]["011"]["P"][b][t] for b in 1:3, t in 1:H]
    for b in 1:3, t in 1:H
        abs(P[b, t] - Pjs[b, t]) > 0.1 && println("011 bus $b hour $(t-1): dual $(round(P[b,t], digits=2)) vs perturbation $(round(Pjs[b,t], digits=2))")
    end
end
