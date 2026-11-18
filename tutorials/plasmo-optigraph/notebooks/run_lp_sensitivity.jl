# How does a perturbation propagate through an LP on a graph?
#   julia --project=. run_lp_sensitivity.jl national_plastic_data <unused_tl> <gap> <n_counties> <eps_list> [delta_t]
#     -> lp_sensitivity.json
# The 30-region plan is pushed down to counties and every plant decision is fixed, so the county model is an LP on the
# 3,108-county graph. At a county c, the recyclable supply is forced up by delta (an RHS perturbation of c's balance).
# We record |change| of every variable, binned by hop distance from c.
# eps > 0 adds a proximal term -eps * sum (x - x0)^2 (x0 = the LP solution). x0 stays optimal for the unperturbed
# proximal problem, so the comparison is clean; the proximal term is the curvature the LP lacks (NLP decay theory).
include("plastic_model.jl")
using Clarabel
const NPERT = parse(Int, ARGS[4])
const EPS = parse.(Float64, split(ARGS[5], ","))
const DELTA = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 1.0e4
const HMAX = 40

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
opt(g, extra::Pair...) = set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1, extra...))

Ac = aggregate(assign[30]); Af = aggregate(assign[NC])
gco, regc, _ = build(Ac); opt(gco, "mip_rel_gap" => GAP); optimize!(gco)
zf = plan_down(Ac, round.(Int, value.(Ref(gco), zvars(regc, Ac.K))), assign[30], Af)

g, reg, arc = build(Af)
Z = zvars(reg, Af.K); for i in eachindex(Z); fix(Z[i], zf[i]; force=true); end
relax_integrality(g)   # plants are fixed: drop the integer flags so the proximal problem is a QP, not an MIQP
opt(g); t0 = @elapsed optimize!(g)
V = [v for v in all_variables(g) if !is_fixed(v)]
x0 = value.(Ref(g), V)
println("base LP $(rd(t0, 4)) s, welfare $(rd(objective_value(g))), $(length(V)) continuous variables"); flush(stdout)

# county of each variable: region node -> county; arc node -> both endpoints
nodecounty = Dict{Any,Vector{Int}}()
for r in 1:Af.K; nodecounty[reg[r]] = [r]; end
for l in 1:length(Af.links), q in 1:length(SHIP); nodecounty[arc[l, q]] = [Af.links[l]...]; end
vc = [nodecounty[v.node] for v in V]
nbr = [Int[] for _ in 1:NC]; for (a, b) in arcs; push!(nbr[a], b); push!(nbr[b], a); end
function hops(c)
    h = fill(typemax(Int), NC); h[c] = 0; Q = [c]; i = 1
    while i <= length(Q); u = Q[i]; i += 1; for v in nbr[u]; h[v] == typemax(Int) && (h[v] = h[u] + 1; push!(Q, v)); end; end
    return h
end
function profile(dx, c)
    h = hops(c); p = zeros(HMAX + 1)
    for (i, d) in enumerate(dx)
        d < 1e-6 && continue
        k = min(minimum(h[j] for j in vc[i]), HMAX); p[k + 1] += d
    end
    return p ./ DELTA
end

rng = Xoshiro(3)
cand = [c for c in 1:NC if Af.S[c] > 0]
picks = cand[randperm(rng, length(cand))[1:NPERT]]
sup0 = Dict(c => value(g, reg[c][:sup]) for c in picks)

base_obj = objective_function(g)
out = Dict("delta_t" => DELTA, "hmax" => HMAX, "base_lp_s" => rd(t0, 4), "nvars" => length(V), "runs" => [])
for eps in EPS
    if eps > 0
        @objective(g, Min, -base_obj + eps * sum((V[i] - x0[i])^2 for i in eachindex(V)))
        set_optimizer(g, optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false))   # interior-point QP
        tq = @elapsed optimize!(g)
        println("eps=$eps QP status $(termination_status(g)) / $(primal_status(g)) in $(rd(tq, 4)) s"); flush(stdout)
        hasvals(g) || continue
        xq = value.(Ref(g), V)
        println("eps=$eps unperturbed QP $(rd(tq, 4)) s, max |x - x0| = $(rd(maximum(abs.(xq .- x0)), 4))"); flush(stdout)
    else
        @objective(g, Max, base_obj); opt(g)
    end
    for c in picks
        s = reg[c][:sup]
        fix(s, sup0[c] + DELTA; force=true)
        ts = @elapsed optimize!(g)
        st = string(termination_status(g))
        dx = abs.(value.(Ref(g), V) .- x0)
        p = profile(dx, c)
        unfix(s); set_lower_bound(s, 0.0); set_upper_bound(s, Af.S[c])
        h = hops(c); reach = maximum(i - 1 for i in eachindex(p) if p[i] > 1e-6; init=0)
        r = Dict("eps" => eps, "county" => c, "name" => cname[c], "sup0" => rd(sup0[c]), "supply_cap" => rd(Af.S[c]),
                 "status" => st, "solve_s" => rd(ts, 4), "profile" => rd.(p, 4), "reach_hops" => reach, "total" => rd(sum(p), 4))
        println("eps=$eps county $c ($(cname[c])) $(rd(ts, 3)) s $st reach $reach hops, total |dx|/delta $(rd(sum(p), 4))")
        println("   by hop: ", join(rd.(p[1:min(end, 25)], 3), " ")); flush(stdout)
        push!(out["runs"], r)
    end
end
open(joinpath(@__DIR__, "lp_sensitivity.json"), "w") do io; JSON.print(io, out); end
println("wrote lp_sensitivity.json")
