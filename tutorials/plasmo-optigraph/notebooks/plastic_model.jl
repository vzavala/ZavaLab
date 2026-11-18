# National plastic waste upcycling supply chain (Erickson, Tominac, Ma, Aguirre-Villegas & Zavala,
# Comput. Chem. Eng. 189 (2024) 108800; data and JuMP model from github.com/zavalab/JuliaBox/National_Plastic)
# rebuilt as a Plasmo OptiGraph at several spatial resolutions, to show what graph aggregation does to
# model size and solve time.
#
#   included by run_plastic.jl and run_coarse_to_fine.jl (ARGS: <data_dir> [time_limit_s] [mip_gap])
#
# Resolutions are nested: counties -> k-means regions -> coarser regions -> ... -> one node.
# Aggregation follows the coarsening rules of graph_coarsening.jl, so every coarse model is a relaxation of
# the county model and its optimal welfare is an upper bound:
#   * supplies, demands and product balances of a region are summed;
#   * the binary site decisions of one technology and scale in a region merge into an integer count
#     (sum of binaries, bounded by the number of sites), with the capacity rows summed;
#   * arcs inside a region are dropped (free local transport); arcs between two regions merge into one per
#     direction and product, with summed capacity and the cheapest per-unit cost.
using Plasmo, JuMP, HiGHS, JSON, Random, Statistics, DelimitedFiles, Printf

const DATA = length(ARGS) >= 1 ? ARGS[1] : error("pass the Basis data directory")
const COUNTY_TL = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1800.0
const GAP = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.05        # relative MIP gap for every level
rd(x, k=6) = round(x, sigdigits=k)

# ---------------------------------------------------------------- data ----
csv(name) = readdlm(joinpath(DATA, name), ',', Any; skipstart=1)
nodeM = csv("node_matrix.csv"); arcM = csv("arc_matrix.csv"); prodM = csv("product_matrix.csv")
demM = csv("demand_matrix.csv"); supM = csv("supply_matrix.csv"); techM = csv("technology_matrix.csv")
siteM = csv("site_matrix.csv"); alpha = readdlm(joinpath(DATA, "alpha_matrix.csv"), ',', Any)

const NC = size(nodeM, 1)
lon = Float64.(nodeM[:, 3]); lat = Float64.(nodeM[:, 4]); cname = String.(string.(nodeM[:, 2]))
const NP = size(prodM, 1)
pname = String.(string.(prodM[:, 2])); pvc = Float64.(prodM[:, 3]); pfc = Float64.(prodM[:, 4])
const SHIP = [p for p in 1:NP if pvc[p] < 1e6]                 # products that can be transported (1-4)
dbid = zeros(NP); dcap = zeros(NC, NP)
for r in eachrow(demM); n, p = Int(r[2]), Int(r[3]); dbid[p] = Float64(r[4]); dcap[n, p] += Float64(r[5]); end
scap = zeros(NC); sbid = 0.0
for r in eachrow(supM); scap[Int(r[2])] += Float64(r[5]); global sbid = Float64(r[4]); end
tech = String.(string.(techM[:, 1])); const NT = length(tech)
tref = Int.(techM[:, 3]); top = Float64.(techM[:, 5]); tname = String.(string.(techM[:, 6]))
tsize = Float64.(techM[:, 7:8]); tcost = Float64.(techM[:, 9:10])
gam = [Float64(alpha[t, p]) for t in 1:NT, p in 1:NP]           # yield per unit of reference product consumed
tidx = Dict(tech[t] => t for t in 1:NT)
nsite = zeros(Int, NC, NT)
for r in eachrow(siteM); nsite[Int(r[2]), tidx[string(r[3])]] += 1; end
const R = 6335.439
gc(lo1, la1, lo2, la2) = 2R * asin(sqrt(sind((la2 - la1) / 2)^2 + cosd(la2) * cosd(la1) * sind((lo2 - lo1) / 2)^2))
arcs = [(Int(r[2]), Int(r[3])) for r in eachrow(arcM)]
# same distance formula and coordinate convention as the original model (column 3 / column 4 as stored)
dist = [gc(lon[a], lat[a], lon[b], lat[b]) for (a, b) in arcs]
const AF = 0.117
const BUDGET = 6.014735319879001e9 / AF                          # "Basis" capital budget of the original study
println("counties=$NC arcs=$(length(arcs)) products=$NP shippable=$(SHIP) techs=$(tname) sites=$(size(siteM,1))")

# ------------------------------------------------------- nested regions ----
"Weighted k-means on (x, y) with k-means++ seeding; returns assignment 1..k."
function kmeans(X, w, k; seed=1, iters=60)
    n = size(X, 1); rng = Xoshiro(seed)
    C = zeros(k, 2); C[1, :] = X[rand(rng, 1:n), :]
    d2 = fill(Inf, n)
    for c in 2:k
        for i in 1:n; d2[i] = min(d2[i], sum(abs2, X[i, :] .- C[c-1, :])); end
        p = d2 .* w; r = rand(rng) * sum(p); acc = 0.0; pick = n
        for i in 1:n; acc += p[i]; if acc >= r; pick = i; break; end; end
        C[c, :] = X[pick, :]
    end
    a = zeros(Int, n)
    for _ in 1:iters
        for i in 1:n
            bi, bd = 1, Inf
            @inbounds for c in 1:k
                d = (X[i, 1] - C[c, 1])^2 + (X[i, 2] - C[c, 2])^2
                d < bd && (bd = d; bi = c)
            end
            a[i] = bi
        end
        S = zeros(k, 2); W = zeros(k)
        @inbounds for i in 1:n; S[a[i], 1] += w[i] * X[i, 1]; S[a[i], 2] += w[i] * X[i, 2]; W[a[i]] += w[i]; end
        for c in 1:k; W[c] > 0 && (C[c, 1] = S[c, 1] / W[c]; C[c, 2] = S[c, 2] / W[c]); end
    end
    # relabel to 1..k' (drop empty clusters)
    used = sort(unique(a)); lab = Dict(c => i for (i, c) in enumerate(used))
    return [lab[x] for x in a]
end
xy = hcat(lon .* cosd(38.0), lat)                                 # local equirectangular coordinates
LEVELS = [NC, 1000, 300, 100, 30, 10, 3, 1]
assign = Dict{Int,Vector{Int}}(NC => collect(1:NC))
prev = collect(1:NC); prevk = NC
for k in LEVELS[2:end]
    # cluster the previous level's regions (weighted by county count) so levels nest
    cen = [vec(mean(xy[prev .== r, :], dims=1)) for r in 1:prevk]
    w = [count(==(r), prev) * 1.0 for r in 1:prevk]
    a = k == 1 ? ones(Int, prevk) : kmeans(permutedims(hcat(cen...)), w, k; seed=k)
    assign[k] = [a[prev[c]] for c in 1:NC]
    global prev = assign[k]; global prevk = maximum(prev)
end

# ------------------------------------------------- model at a resolution ----
"Aggregate the county data to regions given an assignment county -> region."
function aggregate(a)
    K = maximum(a)
    S = zeros(K); Dc = zeros(K, NP); Ns = zeros(Int, K, NT)
    for c in 1:NC
        S[a[c]] += scap[c]; Dc[a[c], :] .+= dcap[c, :]; Ns[a[c], :] .+= nsite[c, :]
    end
    best = Dict{Tuple{Int,Int},Float64}()                          # cheapest distance between two regions
    for (i, (u, v)) in enumerate(arcs)
        ru, rv = a[u], a[v]; ru == rv && continue
        best[(ru, rv)] = min(get(best, (ru, rv), Inf), dist[i])
    end
    links = sort(collect(keys(best)))
    return (K=K, S=S, Dc=Dc, Ns=Ns, links=links, dl=[best[l] for l in links])
end

"Build the OptiGraph: one optinode per region, one per (link, shippable product)."
function build(A)
    g = OptiGraph()
    @optinode(g, reg[1:A.K])
    objs = Any[]                                                      # welfare terms (graph objective set below)
    for r in 1:A.K
        n = reg[r]
        @variable(n, 0 <= sup <= A.S[r])
        @variable(n, 0 <= dem[p = 1:NP] <= A.Dc[r, p])
        @variable(n, cons[t = 1:NT] >= 0)                            # reference product consumed by technology t
        @variable(n, 0 <= z[t = 1:NT, s = 1:2] <= A.Ns[r, t], Int)    # plants of technology t, scale s
        for t in 1:NT
            A.Ns[r, t] == 0 ? @constraint(n, cons[t] == 0) :
                              @constraint(n, cons[t] <= sum(tsize[t, s] * z[t, s] for s in 1:2))
        end
        @expression(n, prod[p = 1:NP], sum(gam[t, p] * cons[t] for t in 1:NT))
        @expression(n, capex, sum(tcost[t, s] * z[t, s] for t in 1:NT, s in 1:2))
        push!(objs, sum(dbid[p] * dem[p] for p in 1:NP) - sbid * sup -
                    sum(top[t] * cons[t] for t in 1:NT) - AF * capex)
    end
    L = length(A.links)
    @optinode(g, arc[1:L, 1:length(SHIP)])
    for l in 1:L, (q, p) in enumerate(SHIP)
        @variable(arc[l, q], f >= 0)
        push!(objs, -(pvc[p] * A.dl[l] + pfc[p]) * f)
    end
    inA = [Int[] for _ in 1:A.K]; outA = [Int[] for _ in 1:A.K]
    for (l, (u, v)) in enumerate(A.links); push!(outA[u], l); push!(inA[v], l); end
    for r in 1:A.K, p in 1:NP
        q = findfirst(==(p), SHIP)
        local_ = (p == 1 ? reg[r][:sup] : 0.0) + reg[r][:prod][p] - reg[r][:dem][p]
        if q === nothing || (isempty(inA[r]) && isempty(outA[r]))
            @constraint(reg[r], local_ == 0)
        else
            @linkconstraint(g, local_ + sum(arc[l, q][:f] for l in inA[r]; init=0.0) -
                                        sum(arc[l, q][:f] for l in outA[r]; init=0.0) == 0)
        end
    end
    @linkconstraint(g, sum(reg[r][:capex] for r in 1:A.K) <= BUDGET)   # national capital budget
    # explicit Max objective: set_to_node_objectives turned Max node objectives into a minimization here
    @objective(g, Max, sum(objs))
    return g, reg, arc
end

hasvals(g) = try primal_status(g) == JuMP.MOI.FEASIBLE_POINT catch; false end

function solve!(g; tl, relax=false)
    set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false,
        "time_limit" => tl, "mip_rel_gap" => GAP, "threads" => 1))
    undo = relax ? relax_integrality(g) : nothing
    t = @elapsed optimize!(g)
    st = termination_status(g)
    obj = hasvals(g) ? objective_value(g) : NaN
    bnd = try objective_bound(g) catch; obj end
    return (time=t, status=string(st), obj=obj, bound=bnd)
end

