# Branch-and-price (Dantzig-Wolfe column generation) on the county model of the national plastic upcycling
# supply chain (Erickson, Tominac, Ma, Aguirre-Villegas & Zavala, CCE 2024).
#   julia -t <threads> --project=. run_branch_price.jl national_plastic_data <mip_time_limit_s> <mip_gap> \
#         [blocks=30] [pricing=mip|lp] [cg_time_limit_s=1800] [box_delta=5] [seed=none|pushdown|coarse] [dive=no|dive]
#     -> branch_price_<blocks>_<pricing>[_pushdown][_dive].json
#
# Decomposition. Blocks are the k-means regions assign[blocks]; inside a block the model keeps full county
# detail (every county, its plants, and the county-to-county lanes inside the region). A column is a block plan:
# plants, processing, supply, sales, internal flows, and the resulting net surplus of each shippable product at
# each boundary county (a county with a lane that leaves the block). The restricted master LP holds
#   * the lanes that cross block boundaries (continuous flows, with their transport cost),
#   * one product balance per boundary county and shippable product (column surplus + lane in - lane out = 0),
#   * the national capital budget, and one convexity row per block.
# Pricing is the block MILP with objective  welfare - sum(pi * surplus) - mu * capex; its dual bound gives a valid
# Lagrangian upper bound mu*BUDGET + sum_b UB_b at every iteration (the duals keep crossing-lane reduced costs <= 0).
#
# Starting point. Started from empty plans the master is completely degenerate (thousands of linking rows, every
# boundary surplus must be matched by a neighbor block's column) and its duals are meaningless (Lagrangian bounds
# near $1e12 after 100 iterations; Wentges smoothing around good duals still mixed in enough of them to stall).
# So the same linking rows are first built as one compact county model (all blocks in one JuMP model); its LP
# relaxation gives the county LP bound and the starting dual center. The master is stabilized by a box step
# (Marsten): slack columns on every balance row, priced so the row duals stay within +-delta $/t of the center;
# the center moves to any dual point that lowers the Lagrangian bound, and the box doubles when the master is
# optimal inside it but still uses slack. Rounding the LP plan up to integer plants is no use as a start: it
# spreads fractional plants over hundreds of sites and needs 6x the capital budget.
#
# Integer plans: (1) price-and-branch: the restricted master as a MILP over the generated columns (lambda binary),
# a feasible county plan; each plan is checked by fixing its plants in the full county OptiGraph (plastic_model.jl
# build) and solving the county LP; (2) optional dive: fix the most nearly integral block column, re-run column
# generation on the rest, repeat (one path of a branch-and-price tree).
include("plastic_model.jl")
using Base.Threads
const KB = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 30
const PRICING = length(ARGS) >= 5 ? ARGS[5] : "mip"
const CG_TL = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 1800.0
const DELTA0 = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 5.0
const SEED = length(ARGS) >= 8 ? ARGS[8] : "none"
const DIVE = length(ARGS) >= 9 && ARGS[9] == "dive"
const MIP_TL = COUNTY_TL
const PGAP = 1e-3                    # pricing MILP relative gap (the Lagrangian bound uses the pricing dual bound)
const PTL = 60.0                     # pricing time limit per block (the bound uses the MILP dual bound)
const NQ = length(SHIP)
const TAG = "$(KB)_$(PRICING)" * (SEED == "none" ? "" : "_$SEED") * (DIVE ? "_dive" : "")
T0 = time()
println("blocks=$KB pricing=$PRICING cg_tl=$CG_TL delta=$DELTA0 seed=$SEED dive=$DIVE threads=$(nthreads())"); flush(stdout)

Ac = aggregate(assign[NC])                       # county model data (regions = counties)
links, dl = Ac.links, Ac.dl
blk = assign[KB]; NB = maximum(blk)
lcost(l, q) = pvc[SHIP[q]] * dl[l] + pfc[SHIP[q]]
hasarc = falses(NC); for (u, v) in links; hasarc[u] = true; hasarc[v] = true; end
cross = [l for (l, (u, v)) in enumerate(links) if blk[u] != blk[v]]
isbnd = falses(NC); for l in cross; isbnd[links[l][1]] = true; isbnd[links[l][2]] = true; end
rowlist = Tuple{Int,Int}[]; rowof = Dict{Tuple{Int,Int},Int}()
for c in 1:NC, q in 1:NQ
    isbnd[c] || continue
    push!(rowlist, (c, q)); rowof[(c, q)] = length(rowlist)
end
NR = length(rowlist)
# valid caps on any lane flow (no optimal plan ships in cycles): national supply pushed down the yield chain
# waste -> MRF -> PRF -> pyrolysis. They keep the pricing problems bounded: without them a block arbitrages
# between two boundary-county prices along its uncapacitated internal lanes (pricing LP unbounded).
const UF = let u = [sum(scap)]; for q in 2:NQ; push!(u, u[end] * maximum(gam[t, SHIP[q]] for t in 1:NT)); end; u .* 1.001 end
println("counties=$NC lanes=$(length(links)) crossing lanes=$(length(cross)) boundary counties=$(count(isbnd)) linking rows=$(NR + 1)")
println("lane flow caps per shippable product: ", rd.(UF, 4)); flush(stdout)

# ------------------------------------------------------------------ blocks ----
struct Block
    m::Model; cs::Vector{Int}; z; cons; welfare; capex; net::Vector{Tuple{Int,Any}}   # (row, surplus expr)
end
"County-detail model of block b, in its own JuMP model or (compact formulation) added to model `m`."
function block_model(b, m=nothing)
    cs = findall(==(b), blk); n = length(cs); loc = Dict(c => i for (i, c) in enumerate(cs))
    il = [l for (l, (u, v)) in enumerate(links) if blk[u] == b && blk[v] == b]
    m === nothing && (m = Model(optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1,
        "mip_rel_gap" => PGAP, "time_limit" => PTL)))
    sup = @variable(m, [i = 1:n], lower_bound = 0, upper_bound = scap[cs[i]])
    dem = @variable(m, [i = 1:n, p = 1:NP], lower_bound = 0, upper_bound = dcap[cs[i], p])
    cons = @variable(m, [1:n, 1:NT], lower_bound = 0)
    z = @variable(m, [i = 1:n, t = 1:NT, s = 1:2], lower_bound = 0, upper_bound = nsite[cs[i], t], integer = true)
    for i in 1:n, t in 1:NT
        nsite[cs[i], t] == 0 ? @constraint(m, cons[i, t] == 0) :
                               @constraint(m, cons[i, t] <= sum(tsize[t, s] * z[i, t, s] for s in 1:2))
    end
    f = @variable(m, [j = 1:length(il), q = 1:NQ], lower_bound = 0, upper_bound = UF[q])
    inA = [Int[] for _ in 1:n]; outA = [Int[] for _ in 1:n]
    for (j, l) in enumerate(il); push!(outA[loc[links[l][1]]], j); push!(inA[loc[links[l][2]]], j); end
    net = Tuple{Int,Any}[]
    for i in 1:n, p in 1:NP
        q = findfirst(==(p), SHIP)
        e = (p == 1 ? sup[i] : 0.0) + sum(gam[t, p] * cons[i, t] for t in 1:NT) - dem[i, p]
        if q !== nothing
            e += sum(f[j, q] for j in inA[i]; init=0.0) - sum(f[j, q] for j in outA[i]; init=0.0)
        end
        if q === nothing || !hasarc[cs[i]] || !isbnd[cs[i]]
            @constraint(m, e == 0)
        else
            push!(net, (rowof[(cs[i], q)], e))
        end
    end
    capex = @expression(m, sum(tcost[t, s] * z[i, t, s] for i in 1:n, t in 1:NT, s in 1:2))
    welfare = @expression(m, sum(dbid[p] * dem[i, p] for i in 1:n, p in 1:NP) - sbid * sum(sup) -
        sum(top[t] * cons[i, t] for i in 1:n, t in 1:NT) - AF * capex -
        sum(lcost(il[j], q) * f[j, q] for j in 1:length(il), q in 1:NQ; init=0.0))
    return Block(m, cs, z, cons, welfare, capex, net)
end

struct Col
    w::Float64; capex::Float64; net::Vector{Tuple{Int,Float64}}; z::Array{Int,3}; cons::Matrix{Float64}
end
"Price block B at duals (pi, mu): returns (column or nothing, pricing value, pricing dual bound, time)."
function price(B::Block, pi, mu)
    @objective(B.m, Max, B.welfare - sum(pi[r] * e for (r, e) in B.net; init=0.0) - mu * B.capex)
    t = @elapsed optimize!(B.m)
    ok = hasvals(B.m)
    ub = PRICING == "lp" ? (ok ? objective_value(B.m) : Inf) : try objective_bound(B.m) catch; Inf end
    ok || (@warn "pricing status $(termination_status(B.m))"; return (nothing, -Inf, ub, t))
    zv = PRICING == "lp" ? zeros(Int, size(B.z)) : round.(Int, value.(B.z))
    col = Col(value(B.welfare), value(B.capex), [(r, value(e)) for (r, e) in B.net], zv, value.(B.cons))
    return (col, objective_value(B.m), ub, t)
end

tb = @elapsed blocks = [block_model(b) for b in 1:NB]
PRICING == "lp" && foreach(B -> relax_integrality(B.m), blocks)
println("built $NB block models in $(rd(tb, 3)) s; counties per block: min $(minimum(length(B.cs) for B in blocks)) max $(maximum(length(B.cs) for B in blocks))")
flush(stdout)

# ---------------------------------------------------- compact county model ----
CM = Model(optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1))
cblocks = [block_model(b, CM) for b in 1:NB]
@variable(CM, CF[1:length(cross), 1:NQ] >= 0)
function rows_expr(Fv, scale)
    E = [AffExpr(0.0) for _ in 1:NR]
    for (j, l) in enumerate(cross), q in 1:NQ
        u, v = links[l]
        add_to_expression!(E[rowof[(v, q)]], 1.0, Fv[j, q]); add_to_expression!(E[rowof[(u, q)]], -1.0, Fv[j, q])
    end
    return E
end
cE = rows_expr(CF, 1.0)
for B in cblocks, (r, e) in B.net; add_to_expression!(cE[r], e); end
@constraint(CM, cbal[r = 1:NR], cE[r] == 0)
@constraint(CM, cbudget, sum(B.capex for B in cblocks) <= BUDGET)
@objective(CM, Max, sum(B.welfare for B in cblocks) - sum(lcost(cross[j], q) * CF[j, q] for j in 1:length(cross), q in 1:NQ))
undo_c = relax_integrality(CM)
tclp = @elapsed optimize!(CM)
z_clp = objective_value(CM)
pi_lp = -dual.(cbal); mu_lp = -dual(cbudget)
println("compact county LP: $(termination_status(CM)) $(rd(z_clp)) in $(rd(tclp, 3)) s (Plasmo county LP: 1.52288e10); budget price $(rd(mu_lp, 4))")
flush(stdout)

"Cut the current compact solution into one column per block (plants as given, flows re-optimised per block)."
function columns_from_compact(zround)
    out = Col[]
    for (b, B) in enumerate(blocks)
        CB = cblocks[b]
        zv = zround.(value.(CB.z))
        nets = [(r, value(e)) for (r, e) in CB.net]
        for i in eachindex(B.cs), t in 1:NT, s in 1:2; fix(B.z[i, t, s], zv[i, t, s]; force=true); end
        cs_ = [@constraint(B.m, B.net[k][2] == nets[k][2]) for k in eachindex(nets)]
        @objective(B.m, Max, B.welfare); optimize!(B.m)
        if hasvals(B.m)
            push!(out, Col(value(B.welfare), value(B.capex), [(r, value(e)) for (r, e) in B.net], zv, value.(B.cons)))
        else
            push!(out, Col(0.0, 0.0, [(r, 0.0) for (r, _) in B.net], zeros(Int, size(B.z)), zeros(size(B.cons))))
            @warn "block $b: seed column infeasible ($(termination_status(B.m)))"
        end
        delete.(B.m, cs_)
        for i in eachindex(B.cs), t in 1:NT, s in 1:2
            unfix(B.z[i, t, s]); set_lower_bound(B.z[i, t, s], 0); set_upper_bound(B.z[i, t, s], nsite[B.cs[i], t])
        end
    end
    return out
end
seedcols = Col[]

w_pushdown = NaN
# Coarse initialization: solve the coarse region models (seconds), push each plan down to counties (plant counts
# go to the counties with most recyclables that have candidate sites, as in run_pushdown_county.jl), re-route the
# flows with the county LP, and cut the county plan into one column per block. The columns of one plan fit
# together, so the master starts from feasible county plans with no slack.
const SEED_LEVELS = SEED == "pushdown" ? [30] : SEED == "coarse" ? [3, 10, 30] : Int[]
seed_info = Any[]
for kc in SEED_LEVELS
    Acc = aggregate(assign[kc]); gcz, regcz, _ = build(Acc)
    set_optimizer(gcz, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "mip_rel_gap" => GAP, "threads" => 1))
    tco = @elapsed optimize!(gcz)
    zc = [round(Int, value(gcz, regcz[r][:z][t, s])) for r in 1:Acc.K, t in 1:NT, s in 1:2]
    zf = zeros(Int, NC, NT, 2)
    for q in 1:Acc.K
        inside = sort(findall(==(q), assign[kc]), by = r -> -scap[r])
        for t in 1:NT, s in 1:2
            n = zc[q, t, s]
            for r in inside; n == 0 && break; take = min(n, nsite[r, t]); zf[r, t, s] += take; n -= take; end
        end
    end
    for b in 1:NB, (i, c) in enumerate(cblocks[b].cs), t in 1:NT, s in 1:2; fix(cblocks[b].z[i, t, s], zf[c, t, s]; force=true); end
    tlp = @elapsed optimize!(CM); w = objective_value(CM)
    global w_pushdown = isnan(w_pushdown) ? w : max(w_pushdown, w)
    println("coarse seed K=$kc: coarse MIP $(rd(tco, 3)) s, county plan welfare $(rd(w)) (LP $(rd(tlp, 3)) s)"); flush(stdout)
    push!(seed_info, Dict("K" => kc, "coarse_s" => rd(tco, 4), "county_lp_s" => rd(tlp, 4), "welfare" => rd(w, 8)))
    append!(seedcols, columns_from_compact(x -> round(Int, x)))
end

# ------------------------------------------------------------------ master ----
# scaled for HiGHS: objective and budget in $B, balances and crossing flows in Mt
const SO = 1e-9; const SN = 1e-6
M = Model(optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1))
@variable(M, F[1:length(cross), 1:NQ] >= 0)
mE = rows_expr(F, 1.0)
@constraint(M, bal[r = 1:NR], mE[r] == 0)
@constraint(M, budget, AffExpr(0.0) <= BUDGET * SO)
@constraint(M, conv[b = 1:NB], AffExpr(0.0) == 1)
@objective(M, Max, -sum(lcost(cross[j], q) / SN * SO * F[j, q] for j in 1:length(cross), q in 1:NQ))
# Transit columns: the rays of the pricing polyhedra. Lanes are uncapacitated, so any block plan plus a flow
# along an internal path between two of its boundary counties is again a block plan. Without these columns the
# master duals ignore internal paths; a price difference of a few $/t between two boundary counties then lets the
# pricing problem ship ~1e8 t along the path, and the Lagrangian bound jumps from 1.5e10 to 4.5e11. With them, the
# master duals satisfy pi_v - pi_u <= shortest internal path cost, and the flow caps never bind at those duals.
# Paths are the shortest internal routes between boundary counties that do not pass another boundary county.
function transit_pairs()
    P = Tuple{Int,Int,Int,Float64}[]            # (row out, row in, q, cost)
    adj = [Tuple{Int,Int}[] for _ in 1:NC]      # internal lanes out of each county: (head, lane)
    for (l, (u, v)) in enumerate(links); blk[u] == blk[v] && push!(adj[u], (v, l)); end
    for q in 1:NQ, u in 1:NC
        isbnd[u] || continue
        d = Dict(u => 0.0); done = Set{Int}(); front = Dict(u => 0.0)
        while !isempty(front)
            x = argmin(front); dx = pop!(front, x); push!(done, x)
            if x != u && isbnd[x]; push!(P, (rowof[(u, q)], rowof[(x, q)], q, dx)); continue; end
            for (y, l) in adj[x]
                y in done && continue
                nd = dx + lcost(l, q)
                nd < get(d, y, Inf) && (d[y] = nd; front[y] = nd)
            end
        end
    end
    return P
end
ttr = @elapsed TP = transit_pairs()
@variable(M, T[1:length(TP)] >= 0)
for (k, (ro, ri, q, c)) in enumerate(TP)
    set_normalized_coefficient(bal[ro], T[k], -1.0); set_normalized_coefficient(bal[ri], T[k], 1.0)
    set_objective_coefficient(M, T[k], -c * SO / SN)
end
println("transit columns: $(length(TP)) in $(rd(ttr, 3)) s"); flush(stdout)

# box-step slacks (scaled units: Mt, $B); their objective costs set the dual box around the center
@variable(M, sp[1:NR] >= 0); @variable(M, sm[1:NR] >= 0)
for r in 1:NR; set_normalized_coefficient(bal[r], sp[r], 1.0); set_normalized_coefficient(bal[r], sm[r], -1.0); end
@variable(M, eb >= 0)                     # extra budget, priced so the budget dual stays <= center + delta
set_normalized_coefficient(budget, eb, -1.0)
const DMU = 0.02                          # budget-dual box half-width per unit of delta ($ welfare per $ capex)
function setbox!(pc, delta, mc=0.0)
    set_objective_coefficient(M, eb, -(mc + DMU * delta))
    for r in 1:NR
        set_objective_coefficient(M, sp[r], (pc[r] - delta) * SO / SN)      # dual >= pc - delta
        set_objective_coefficient(M, sm[r], -(pc[r] + delta) * SO / SN)     # dual <= pc + delta
    end
end
slack() = sum(value.(sp)) + sum(value.(sm)) + value(eb)                       # Mt (+ $B extra budget)
cols = [Col[] for _ in 1:NB]; lam = [VariableRef[] for _ in 1:NB]
function addcol!(b, c::Col)
    x = @variable(M, lower_bound = 0.0)
    set_objective_coefficient(M, x, c.w * SO)
    set_normalized_coefficient(conv[b], x, 1.0)
    set_normalized_coefficient(budget, x, c.capex * SO)
    for (r, v) in c.net; abs(v) > 1e-6 && set_normalized_coefficient(bal[r], x, v * SN); end
    push!(cols[b], c); push!(lam[b], x)
end
for (b, B) in enumerate(blocks)          # the empty plan keeps the master feasible
    addcol!(b, Col(0.0, 0.0, [(r, 0.0) for (r, _) in B.net], zeros(Int, size(B.z)), zeros(size(B.cons))))
end
for (k, c) in enumerate(seedcols); addcol!(mod1(k, NB), c); end

# For this Max model, -dual(row) is the price that reproduces the master's own reduced costs (checked numerically
# against reduced_cost); shadow_price on the equality rows did not.
duals() = (-dual.(bal) .* (SN / SO), -dual(budget), -dual.(conv) ./ SO)
const FIXED = Dict{Int,Int}()
rdn(x) = isfinite(x) ? rd(x, 8) : nothing
rc(c::Col, pi, mu, sg) = c.w - sum(pi[r] * v for (r, v) in c.net; init=0.0) - mu * c.capex - sg

# ------------------------------------------------------- column generation ----
"Solve the master LP; on a HiGHS numerical failure drop the warm start and retry (then try IPM)."
function solve_master!()
    optimize!(M)
    termination_status(M) == MOI.OPTIMAL && return
    @warn "master LP $(termination_status(M)); retrying from scratch"
    MOI.Utilities.reset_optimizer(M); optimize!(M)
    termination_status(M) == MOI.OPTIMAL && return
    set_optimizer_attribute(M, "solver", "ipm"); MOI.Utilities.reset_optimizer(M); optimize!(M)
    set_optimizer_attribute(M, "solver", "choose")
    termination_status(M) == MOI.OPTIMAL || error("master LP: $(termination_status(M))")
end

"Box-step column generation around a dual center (started at the county LP duals)."
function colgen!(hist; tl=CG_TL, tol=1e-3, label="root", center=(pi_lp, mu_lp), delta=DELTA0)
    t0 = time(); best = Inf; pc = copy(center[1]); mc = center[2]; setbox!(pc, delta, mc); it = 0; z_dw = -Inf
    while true
        it += 1
        tm = @elapsed solve_master!()
        zm = objective_value(M) / SO; sl = slack()
        sl < 1e-6 && (z_dw = max(z_dw, zm))                           # slack-free master: a DW primal value
        pi, mu, sg = duals()
        it == 1 && ((pi, mu) = (copy(pc), mc))                        # first pricing at the center itself
        res = Vector{Any}(undef, NB)
        tp = @elapsed @threads :dynamic for b in 1:NB
            if haskey(FIXED, b)          # branched block: its only column is the fixed one
                c = cols[b][FIXED[b]]; v = rc(c, pi, mu, 0.0); res[b] = (nothing, v, v, 0.0)
            else
                res[b] = price(blocks[b], pi, mu)
            end
        end
        L = mu * BUDGET + sum(r[3] for r in res)
        serious = L < best - 1e-5 * abs(best)
        L < best && (best = L)
        nadd = 0
        for b in 1:NB
            c = res[b][1]; c === nothing && continue
            if rc(c, pi, mu, sg[b]) > 1e-7 * max(1.0, abs(zm)) / NB
                addcol!(b, c); nadd += 1
            end
        end
        moved = false
        if serious && it > 1; pc .= pi; mc = mu; setbox!(pc, delta, mc); end    # serious step: re-center
        if nadd == 0 && sl > 1e-6                                     # optimal inside the box but leaning on it
            delta *= 2; pc .= pi; mc = mu; setbox!(pc, delta, mc)
        end
        gap = (best - z_dw) / abs(best)
        push!(hist, Dict("phase" => label, "iter" => it, "time_s" => rd(time() - T0, 5), "master" => rd(zm, 8),
            "slack_Mt" => rd(sl, 4), "dw_primal" => rdn(z_dw), "lagrangian" => rd(L, 8), "best_bound" => rd(best, 8),
            "gap" => rdn(gap), "delta" => delta, "serious" => serious, "cols_added" => nadd, "cols_total" => sum(length, cols),
            "master_s" => rd(tm, 3), "pricing_s" => rd(tp, 3), "pricing_max_block_s" => rd(maximum(r[4] for r in res), 3),
            "blocks_at_time_limit" => count(r -> r[4] >= PTL - 1, res)))
        @printf("%s it %3d  t=%7.1fs  master %.6e (slack %.3g Mt)  DWprimal %.6e  L %.6e  best %.6e  gap %.4f  d=%g%s  +%d cols (%d)  master %.2fs pricing %.1fs (max %.1fs)\n",
            label, it, time() - T0, zm, sl, z_dw, L, best, gap, delta, serious ? " S" : "", nadd, sum(length, cols), tm, tp,
            maximum(r[4] for r in res)); flush(stdout)
        if nadd == 0 && sl <= 1e-6; best = min(best, zm); z_dw = zm; break; end   # converged: DW bound = master
        gap <= tol && break
        time() - t0 > tl && break
    end
    return z_dw, best
end

hist = Any[]
tcg = @elapsed (z_dw, ub_dw) = colgen!(hist)
println("DW: master LP $(rd(z_dw)) bound $(rd(ub_dw)) in $(rd(tcg, 4)) s, $(sum(length, cols)) columns"); flush(stdout)

# ---------------------------------------------------------- integer plans ----
"Plan check: fix plants in the full county OptiGraph (plastic_model.jl build) and solve its LP."
function county_check(zf)
    g, reg, _ = build(Ac)
    for c in 1:NC, t in 1:NT, s in 1:2; fix(reg[c][:z][t, s], zf[c, t, s]; force=true); end
    set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "threads" => 1))
    t = @elapsed optimize!(g)
    return objective_value(g), t
end
function plan_of(sel)            # sel[b] = column index
    zf = zeros(Int, NC, NT, 2)
    for b in 1:NB, (i, c) in enumerate(blocks[b].cs); zf[c, :, :] .= cols[b][sel[b]].z[i, :, :]; end
    return zf
end
plants(zf) = [sum(zf[:, t, :]) for t in 1:NT]

out = Dict{String,Any}("blocks" => KB, "pricing" => PRICING, "box_delta0" => DELTA0, "seed" => SEED, "threads" => nthreads(),
    "crossing_lanes" => length(cross), "boundary_counties" => count(isbnd), "linking_rows" => NR + 1 + NB,
    "pricing_gap" => PGAP, "compact_county_lp" => rd(z_clp, 8), "compact_lp_s" => rd(tclp, 4),
    "budget" => BUDGET,
    "seed_best_welfare" => isnan(w_pushdown) ? nothing : rd(w_pushdown, 8), "seeds" => seed_info,
    "county_highs_best" => 9.832403e9, "county_highs_bound" => 1.509858e10,
    "dw_master_lp" => rdn(z_dw), "dw_bound" => rd(ub_dw, 8), "cg_time_s" => rd(tcg, 5), "columns" => sum(length, cols),
    "history" => hist)
save() = open(joinpath(@__DIR__, "branch_price_$(TAG).json"), "w") do io; JSON.print(io, out); end
save()

if PRICING == "mip"
    # (1) price-and-branch: restricted master as a MILP over the generated columns (no slack)
    for r in 1:NR; set_upper_bound(sp[r], 0.0); set_upper_bound(sm[r], 0.0); end; set_upper_bound(eb, 0.0)
    for b in 1:NB, x in lam[b]; set_binary(x); end
    set_optimizer_attribute(M, "time_limit", MIP_TL); set_optimizer_attribute(M, "mip_rel_gap", 1e-3)
    tpb = @elapsed optimize!(M)
    if hasvals(M)
        sel = [argmax([value(x) for x in lam[b]]) for b in 1:NB]
        zf = plan_of(sel)
        wc, tl = county_check(zf)
        out["price_and_branch"] = Dict("status" => string(termination_status(M)), "time_s" => rd(tpb, 5),
            "welfare" => rd(objective_value(M) / SO, 8), "rmp_mip_bound" => rd(objective_bound(M) / SO, 8),
            "county_lp_with_plants_fixed" => rd(wc, 8), "county_lp_s" => rd(tl, 4), "plants" => plants(zf),
            "plants_by_county" => [[c, t, sum(zf[c, t, :])] for c in 1:NC, t in 1:NT if sum(zf[c, t, :]) > 0])
        println("price-and-branch: RMP MIP $(rd(objective_value(M) / SO)) ($(termination_status(M)), $(rd(tpb, 4)) s, bound $(rd(objective_bound(M) / SO))); county LP with its plants $(rd(wc)); plants $(plants(zf))")
    else
        out["price_and_branch"] = Dict("status" => string(termination_status(M)), "time_s" => rd(tpb, 5))
        println("price-and-branch: no plan ($(termination_status(M)))")
    end
    flush(stdout); save()
    for b in 1:NB, x in lam[b]; unset_binary(x); end
    for r in 1:NR; delete_upper_bound(sp[r]); delete_upper_bound(sm[r]); end; delete_upper_bound(eb)

    if DIVE   # fix the most nearly integral block column, re-price the rest (one path of a branch-and-price tree)
        dhist = Any[]; td0 = time()
        while length(FIXED) < NB && time() - td0 < MIP_TL
            optimize!(M)
            cand = [(value(lam[b][k]), b, k) for b in 1:NB if !haskey(FIXED, b) for k in eachindex(lam[b])]
            for (v, b, k) in cand; v > 1 - 1e-6 && (FIXED[b] = k); end
            frac = [(v, b, k) for (v, b, k) in cand if !haskey(FIXED, b) && v > 1e-6]
            if !isempty(frac); v, b, k = maximum(frac); FIXED[b] = k; end
            for (b, k) in FIXED, (j, x) in enumerate(lam[b]); j == k || set_upper_bound(x, 0.0); end
            zl, bd = colgen!(dhist; tl=120.0, tol=5e-3, label="dive$(length(FIXED))", center=duals()[1:2], delta=1.0)
            println("dive: $(length(FIXED))/$NB blocks fixed, master LP $(rd(zl))"); flush(stdout)
        end
        optimize!(M)
        sel = [argmax([value(x) for x in lam[b]]) for b in 1:NB]
        zf = plan_of(sel); wc, _ = county_check(zf)
        out["dive"] = Dict("time_s" => rd(time() - td0, 5), "master" => rd(objective_value(M) / SO, 8),
            "county_lp_with_plants_fixed" => rd(wc, 8), "plants" => plants(zf), "history" => dhist)
        println("dive plan: master $(rd(objective_value(M) / SO)) county LP with its plants $(rd(wc))"); save()
    end
end
out["total_s"] = rd(time() - T0, 5); save()
println("wrote branch_price_$(TAG).json")
