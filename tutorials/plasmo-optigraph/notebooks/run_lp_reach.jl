# How far does a perturbation travel through an LP? Predict it from the optimal basis alone.
#   julia --project=. run_lp_reach.jl national_plastic_data   -> lp_reach.json
# County LP: the 30-region plan pushed down to counties, plants fixed (same LP as run_lp_sensitivity.jl).
# An exogenous injection of delta tonnes of recyclables at county c changes the RHS of c's product-1 balance row.
# While the basis B stays optimal, the response is dx_B = B^-1 db (nonbasic columns do not move), so the counties it
# reaches are the support of B^-1 e_row: a path through the basis from c to the basic columns that absorb it.
# One LU of B gives this for all 3,108 counties. The ratio test gives how large delta can be before the basis changes.
include("plastic_model.jl")
using LinearAlgebra, SparseArrays, Random, Statistics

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
relax_integrality(g)
opt(g, "solver" => "simplex"); optimize!(g)
println("LP welfare $(rd(objective_value(g))), status $(termination_status(g))"); flush(stdout)
be = Plasmo.graph_backend(g)

# ---- columns (free variables), with type and county
V = [v for v in all_variables(g) if !is_fixed(v) || MOI.get(be, MOI.VariableBasisStatus(), v) == MOI.BASIC]
isfx = [is_fixed(v) for v in V]
col = Dict(v => j for (j, v) in enumerate(V))
xv = value.(Ref(g), V)
lb = [is_fixed(v) ? fix_value(v) : has_lower_bound(v) ? lower_bound(v) : -Inf for v in V]
ub = [is_fixed(v) ? fix_value(v) : has_upper_bound(v) ? upper_bound(v) : Inf for v in V]
nodecounty = Dict{Any,Int}(); for r in 1:Af.K; nodecounty[reg[r]] = r; end
arcof = Dict{Any,Tuple{Int,Int}}(); for l in 1:length(Af.links), q in 1:length(SHIP); arcof[arc[l, q]] = (l, q); end
function vtype(v)
    haskey(arcof, v.node) && return "flow:" * pname[SHIP[arcof[v.node][2]]]
    s = name(v); return isempty(s) ? "var" : replace(s, r"^.*?\." => "")
end
vtypes = [vtype(v) for v in V]
vcounty = [haskey(nodecounty, v.node) ? [nodecounty[v.node]] : collect(Af.links[arcof[v.node][1]]) for v in V]
vbasic = [MOI.get(be, MOI.VariableBasisStatus(), v) == MOI.BASIC for v in V]

# ---- rows
I = Int[]; J = Int[]; Vv = Float64[]; rowsense = Symbol[]; rowrhs = Float64[]; rowact = Float64[]
rowcounty = Int[]; rowbasic = Bool[]; rowtype = String[]
for (F, S) in [(AffExpr, MOI.EqualTo{Float64}), (AffExpr, MOI.LessThan{Float64}), (AffExpr, MOI.GreaterThan{Float64})]
    for e in Plasmo.all_elements(g), c in all_constraints(e, F, S)
        co = constraint_object(c)
        terms = [(col[v], a) for (v, a) in co.func.terms if haskey(col, v) && a != 0]
        isempty(terms) && continue
        i = length(rowsense) + 1
        for (j, a) in terms; push!(I, i); push!(J, j); push!(Vv, a); end
        fixedpart = sum((a * value(g, v) for (v, a) in co.func.terms if !haskey(col, v)); init=0.0) + co.func.constant
        push!(rowsense, S <: MOI.EqualTo ? :eq : (S <: MOI.LessThan ? :le : :ge))
        push!(rowrhs, MOI.constant(co.set) - fixedpart); push!(rowact, sum(a * xv[j] for (j, a) in terms))
        cs = [nodecounty[v.node] for (v, _) in co.func.terms if haskey(nodecounty, v.node)]
        push!(rowcounty, isempty(cs) ? 0 : cs[1])
        push!(rowbasic, MOI.get(be, MOI.ConstraintBasisStatus(), c) == MOI.BASIC)
        push!(rowtype, S <: MOI.EqualTo ? "balance" : (any(occursin("z", string(v)) for (v, _) in co.func.terms) ? "plant capacity" : "inequality"))
    end
end
m = length(rowsense); n = length(V)
A = sparse(I, J, Vv, m, n)
ineq = findall(i -> rowsense[i] != :eq || rowbasic[i], 1:length(rowsense))   # slack columns: inequality rows, plus equality rows HiGHS keeps basic (slack fixed at 0)
As = sparse(ineq, 1:length(ineq), [rowsense[i] == :le ? 1.0 : -1.0 for i in ineq], m, length(ineq))
Afull = [A As]
ctype = vcat([isfx[j] ? "fixed:" * vtypes[j] : vtypes[j] for j in 1:n], [(rowsense[i] == :eq ? "eqslack:" : "slack:") * rowtype[i] for i in ineq])
ccounty = vcat(vcounty, [[rowcounty[i]] for i in ineq])
cval = vcat(xv, abs.(rowrhs[ineq] .- rowact[ineq]))
clb = vcat(lb, zeros(length(ineq))); cub = vcat(ub, [rowsense[i] == :eq ? 0.0 : Inf for i in ineq])
basic = vcat(vbasic, rowbasic[ineq])
nb = count(basic)
println("A: $m rows x $n columns (+$(length(ineq)) slacks); basic columns $nb (need $m)"); flush(stdout)
nb == m || error("basis size mismatch: $nb vs $m")
bidx = findall(basic)
B = Afull[:, bidx]
tf = @elapsed F = lu(B)
println("LU of B: $(rd(tf, 3)) s"); flush(stdout)
degenerate = count(j -> min(cval[j] - clb[j], cub[j] - cval[j]) < 1e-6, bidx)
println("degenerate basic columns (at a bound): $degenerate of $m"); flush(stdout)

# ---- county graph and hops
nbr = [Int[] for _ in 1:NC]; for (a, b) in arcs; push!(nbr[a], b); push!(nbr[b], a); end
function hops(c)
    h = fill(typemax(Int), NC); h[c] = 0; Q = [c]; i = 1
    while i <= length(Q); u = Q[i]; i += 1; for v in nbr[u]; h[v] == typemax(Int) && (h[v] = h[u] + 1; push!(Q, v)); end; end
    return h
end

# balance row of product 1 at county c, and the sign of an injection
suprow = Dict{Int,Tuple{Int,Float64}}()
for c in 1:NC
    j = col[reg[c][:sup]]
    rows, vals = findnz(Afull[:, j])
    k = findfirst(i -> rowsense[i] == :eq, rows)
    suprow[c] = (rows[k], vals[k])
end

const DELTA = 1.0e4
function respond(c)
    i, a = suprow[c]
    db = zeros(m); db[i] = -a          # one tonne injected: same as raising sup_c by one
    w = F \ db                        # dx_B per tonne
    h = hops(c)
    supp = findall(abs.(w) .> 1e-9)
    prof = Dict{Int,Float64}()
    ends = Tuple{Int,String,Float64}[]
    reach = 0
    for k in supp
        j = bidx[k]; hh = minimum(cc == 0 ? typemax(Int) : h[cc] for cc in ccounty[j])
        hh == typemax(Int) && continue
        occursin("slack", ctype[j]) || (prof[hh] = get(prof, hh, 0.0) + abs(w[k]))   # model variables only, as measured
        reach = max(reach, hh)
        startswith(ctype[j], "flow") || push!(ends, (hh, ctype[j], w[k]))
    end
    # ratio test: largest injection before a basic column hits a bound
    dmax = Inf; block = ""
    for k in supp
        j = bidx[k]; r = w[k]
        lim = r > 0 ? (cub[j] - cval[j]) / r : (cval[j] - clb[j]) / -r
        lim < dmax && (dmax = lim; block = ctype[j])
    end
    # absorbers: non-flow basic columns that change, other than the injection's own balance bookkeeping
    absorbers = [(hh, t, rd(x, 4)) for (hh, t, x) in ends]
    far = isempty(ends) ? (0, "", 0.0) : ends[argmax([e[1] for e in ends])]
    return (prof=prof, reach=reach, total=sum(values(prof); init=0.0), dmax=dmax, block=block, absorbers=absorbers, far=far, nsupp=length(supp))
end

# ---- compare with the 50 measured perturbations
meas = JSON.parsefile(joinpath(@__DIR__, "lp_sensitivity.json"))
cmp = []
for r in meas["runs"]
    r["eps"] == 0 || continue
    c = r["county"]; p = respond(c)
    mp = Float64.(r["profile"]); H = length(mp) - 1
    pp = zeros(H + 1); pp[1] += 1.0; for (hh, v) in p.prof; pp[min(hh, H) + 1] += v; end   # + sup_c itself
    # measured run fixed sup_c = sup0 + delta: sup_c itself cannot absorb. If sup_c is basic, the prediction differs.
    supbasic = vbasic[col[reg[c][:sup]]]
    push!(cmp, Dict("county" => c, "name" => cname[c], "measured_reach" => r["reach_hops"], "predicted_reach" => p.reach,
        "measured_total" => r["total"], "predicted_total" => rd(p.total + 1, 4), "profile_l1_diff" => rd(sum(abs.(mp .- pp)), 4),
        "basis_range_t" => rd(p.dmax, 4), "blocking" => p.block, "within_range" => p.dmax >= DELTA, "profile_predicted" => rd.(pp, 4), "sup_basic" => supbasic, "far_end" => [p.far[1], p.far[2]]))
    println("c=$c meas reach $(r["reach_hops"]) pred $(p.reach) | total meas $(r["total"]) pred $(rd(p.total + 1, 3)) | L1 diff $(rd(sum(abs.(mp .- pp)), 3)) | range $(rd(p.dmax, 3)) t ($(p.block)) supbasic=$supbasic far=$(p.far[1]):$(p.far[2])")
    flush(stdout)
end

# ---- every county
allr = Vector{Any}(undef, NC)
ta = @elapsed for c in 1:NC; allr[c] = respond(c); end
println("all $(NC) counties in $(rd(ta, 3)) s"); flush(stdout)
RCH = [allr[c].reach for c in 1:NC]
q(x, p) = sort(x)[clamp(round(Int, p * length(x)), 1, length(x))]
println("reach quantiles (hops): 10% $(q(RCH, .1)), 25% $(q(RCH, .25)), 50% $(q(RCH, .5)), 75% $(q(RCH, .75)), 90% $(q(RCH, .9)), max $(maximum(RCH))")
fartypes = Dict{String,Int}(); for c in 1:NC; t = allr[c].far[2]; fartypes[t] = get(fartypes, t, 0) + 1; end
println("far-end absorber types: ", fartypes)
DM = [allr[c].dmax for c in 1:NC]
println("basis range (t): 10% $(rd(q(DM, .1), 3)), 50% $(rd(q(DM, .5), 3)), 90% $(rd(q(DM, .9), 3)); share >= 1e4 t: $(rd(count(>=(DELTA), DM) / NC, 3))")

# absorption basins: county of the far-end absorber
endcounty = zeros(Int, NC)
for c in 1:NC
    p = allr[c]; p.far[2] == "" && (endcounty[c] = c; continue)
    h = hops(c)
    # pick the county at that hop that holds a changed non-flow column
    i, a = suprow[c]; db = zeros(m); db[i] = -a; w = F \ db
    best = c
    for k in findall(abs.(w) .> 1e-9)
        j = bidx[k]; startswith(ctype[j], "flow") && continue
        for cc in ccounty[j]; cc > 0 && h[cc] == p.far[1] && (best = cc); end
    end
    endcounty[c] = best
end
nb_ = length(unique(endcounty))
println("absorption basins: $nb_ distinct far-end counties")

# what predicts reach? graph distance to the nearest county whose collection is interior (basic sup) or that has
# spare capacity in a plant that takes recyclables
absorbcounty = falses(NC)
for c in 1:NC
    vbasic[col[reg[c][:sup]]] && cval[col[reg[c][:sup]]] > 1e-6 && cval[col[reg[c][:sup]]] < Af.S[c] - 1e-6 && (absorbcounty[c] = true)
end
for (k, i) in enumerate(ineq)
    rowtype[i] == "plant capacity" && rowbasic[i] && rowcounty[i] > 0 && cval[n + k] > 1e-6 && (absorbcounty[rowcounty[i]] = true)
end
dnear = [let h = hops(c); minimum(h[findall(absorbcounty)]; init=typemax(Int)) end for c in 1:NC]
ok = findall(<(typemax(Int)), dnear)
println("counties with an absorbing column: $(count(absorbcounty)); corr(reach, graph distance to nearest absorber) = $(rd(cor(Float64.(RCH[ok]), Float64.(dnear[ok])), 3))")
println("reach / graph distance to nearest absorber: median $(rd(median(RCH[ok] ./ max.(dnear[ok], 1)), 3))")

res = Dict("delta_t" => DELTA, "rows" => m, "cols" => n + length(ineq), "degenerate_basic" => degenerate,
    "compare50" => cmp, "reach" => RCH, "total" => [rd(allr[c].total, 4) for c in 1:NC], "basis_range_t" => [rd(min(DM[c], 1e12), 4) for c in 1:NC],
    "far_type" => [allr[c].far[2] for c in 1:NC], "end_county" => endcounty, "absorber_county" => findall(absorbcounty),
    "dist_nearest_absorber" => [d == typemax(Int) ? -1 : d for d in dnear], "far_types" => fartypes)
open(joinpath(@__DIR__, "lp_reach.json"), "w") do io; JSON.print(io, res); end
println("wrote lp_reach.json")
