# Graph sampling & coarsening (gSC) bounds for supply-chain OptiGraphs.
#
# Implements the scheme of Ma & Zavala, "Solution of Large-Scale Supply Chain
# Models using Graph Sampling & Coarsening" (arXiv:2111.01249):
#   * coarsening  -> relaxation      -> valid UPPER bound on max welfare
#   * edge sampling -> restriction   -> feasible solution, valid LOWER bound
#
# The model follows the Plasmo.jl supply-chain tutorial: one optinode per
# location (suppliers, consumers, technologies) and one optinode per transport
# arc; product balances at each location are linking constraints.

module GSC

using Plasmo, JuMP, HiGHS, Random, LinearAlgebra

export Supplier, Consumer, Tech, Site, Arc, Network
export make_network, build_graph, solve_graph!
export pivot_assignment, coarsen, sample_arcs

# ---------------------------------------------------------------- data ----
struct Supplier; prod::Int; cap::Float64; cost::Float64; end
struct Consumer; prod::Int; cap::Float64; price::Float64; end
struct Tech                      # γ[p] < 0 consumed, > 0 produced per unit ξ
    γ::Vector{Float64}; cap::Float64; ymax::Int; opcost::Float64; capex::Float64
end
struct Site
    xy::NTuple{2,Float64}; S::Vector{Supplier}; D::Vector{Consumer}; T::Vector{Tech}
end
struct Arc; from::Int; to::Int; prod::Int; cap::Float64; cost::Float64; end
struct Network; sites::Vector{Site}; arcs::Vector{Arc}; nprod::Int; end

dist(a, b) = hypot(a[1] - b[1], a[2] - b[2])
_sum(v) = isempty(v) ? 0.0 : sum(v)

"""
Synthetic 3-product supply chain on the unit square (1 unit = 1000 km).
p1 = raw material, p2 = intermediate, p3 = final product.
Arcs connect every pair of sites closer than `radius`, for every product.
"""
function make_network(; N=150, radius=0.22, seed=1)
    rng = Xoshiro(seed)
    P = 3
    tcost = (18.0, 28.0, 40.0)            # $/unit per 1000 km, by product
    sites = Site[]
    for _ in 1:N
        xy = (rand(rng), rand(rng))
        S, D, T = Supplier[], Consumer[], Tech[]
        rand(rng) < 0.30 && push!(S, Supplier(1, 120 + 180rand(rng), 2 + 3rand(rng)))
        rand(rng) < 0.25 && push!(D, Consumer(2, 40 + 80rand(rng), 30 + 15rand(rng)))
        rand(rng) < 0.25 && push!(D, Consumer(3, 30 + 60rand(rng), 85 + 30rand(rng)))
        rand(rng) < 0.15 && push!(T, Tech([-1.0, 0.8, 0.0], 150.0, 2, 3.0, 900.0))  # p1 -> p2
        rand(rng) < 0.10 && push!(T, Tech([0.0, -1.0, 0.7], 100.0, 2, 5.0, 1500.0)) # p2 -> p3
        push!(sites, Site(xy, S, D, T))
    end
    arcs = Arc[]
    for i in 1:N, j in 1:N
        i == j && continue
        δ = dist(sites[i].xy, sites[j].xy)
        δ > radius && continue
        for p in 1:P
            push!(arcs, Arc(i, j, p, 250.0, tcost[p] * δ + 0.5))
        end
    end
    return Network(sites, arcs, P)
end

# ------------------------------------------------------- OptiGraph model ----
"""
    build_graph(net) -> OptiGraph

Location optinodes `loc[n]`, transport optinodes `tr[a]`, and one linking
constraint per (location, product) balance. The network data is attached to
the graph as `graph[:network]` so graph transformations can read it.
"""
function build_graph(net::Network)
    N, A, P = length(net.sites), length(net.arcs), net.nprod
    g = OptiGraph()
    @optinode(g, loc[1:N])
    @optinode(g, tr[1:A])
    objs = Any[]                       # per-node welfare terms
    balance = Dict{Any,Tuple{Int,Int}}() # balance constraint -> (site, product)

    for (n, site) in enumerate(net.sites)
        node = loc[n]
        ns, nd, nt = length(site.S), length(site.D), length(site.T)
        @variable(node, 0 <= s[i = 1:ns] <= site.S[i].cap)
        @variable(node, 0 <= d[j = 1:nd] <= site.D[j].cap)
        @variable(node, ξ[1:nt] >= 0)
        @variable(node, 0 <= y[t = 1:nt] <= site.T[t].ymax, Int)
        @constraint(node, [t = 1:nt], ξ[t] <= site.T[t].cap * y[t])
        bal = [_sum([s[i] for i in 1:ns if site.S[i].prod == p]) -
               _sum([d[j] for j in 1:nd if site.D[j].prod == p]) +
               _sum([site.T[t].γ[p] * ξ[t] for t in 1:nt if site.T[t].γ[p] != 0])
               for p in 1:P]
        @expression(node, local_net[p = 1:P], bal[p])
        obj = _sum([site.D[j].price * d[j] for j in 1:nd]) -
              _sum([site.S[i].cost * s[i] for i in 1:ns]) -
              _sum([site.T[t].opcost * ξ[t] + site.T[t].capex * y[t] for t in 1:nt])
        push!(objs, obj)
    end

    for (a, arc) in enumerate(net.arcs)
        @variable(tr[a], 0 <= f <= arc.cap)
        push!(objs, -arc.cost * f)
    end

    inA = [[Int[] for _ in 1:P] for _ in 1:N]
    outA = [[Int[] for _ in 1:P] for _ in 1:N]
    for (a, arc) in enumerate(net.arcs)
        push!(outA[arc.from][arc.prod], a)
        push!(inA[arc.to][arc.prod], a)
    end
    for n in 1:N, p in 1:P
        e = loc[n][:local_net][p]
        arcs_np = vcat(inA[n][p], outA[n][p])
        e isa Number && isempty(arcs_np) && continue
        ex = e + _sum([tr[a][:f] for a in inA[n][p]]) - _sum([tr[a][:f] for a in outA[n][p]])
        touched = (e isa Number ? 0 : 1) + length(arcs_np)
        if touched == 1
            # balance touches one optinode only: it is a local constraint
            c = @constraint(e isa Number ? tr[only(arcs_np)] : loc[n], ex == 0)
        else
            c = @linkconstraint(g, ex == 0)      # product balance = optiedge
        end
        balance[c] = (n, p)
    end
    @objective(g, Max, sum(objs))           # total welfare
    g[:network] = net
    g[:balance] = balance
    return g
end

"""Solve with HiGHS; returns primal objective, dual bound and timing."""
function solve_graph!(g::OptiGraph; time_limit=900.0, gap=1e-4)
    set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer,
        "output_flag" => false, "mip_rel_gap" => gap, "time_limit" => time_limit))
    t = @elapsed optimize!(g)
    obj = objective_value(g)
    bound = try objective_bound(g) catch; obj end
    return (obj=obj, bound=bound, time=t, status=string(termination_status(g)),
            nvars=num_variables(g), nnodes=num_nodes(g), nedges=num_edges(g))
end

# --------------------------------------------------------- coarsening ----
"""
    pivot_assignment(net, C, rng) -> (pivots, assign)

Pick C pivot sites at random and assign every site to its nearest pivot
(the separable assignment problem (3.10) in the paper; distance = geography,
which is what transport costs are proportional to).
"""
function pivot_assignment(net::Network, C::Int, rng)
    N = length(net.sites)
    piv = randperm(rng, N)[1:C]
    assign = [argmin(c -> dist(net.sites[n].xy, net.sites[piv[c]].xy), 1:C) for n in 1:N]
    return piv, assign
end

"""
    coarsen(g, pivots, assign) -> OptiGraph

Graph-in, graph-out coarsening that yields a relaxation (upper bound):
  * all locations in a cluster collapse into one optinode that keeps every
    supplier, consumer and technology of its members      (eq. 3.23)
  * product balances are summed over the cluster           (eq. 3.17-3.22)
  * arcs inside a cluster are dropped (local transport becomes free)
  * arcs between the same pair of clusters for the same product merge into
    one arc: capacity = sum, cost = cheapest member          (eq. 3.14, 3.28)
"""
function coarsen(g::OptiGraph, piv::Vector{Int}, assign::Vector{Int})
    net = g[:network]
    C = length(piv)
    members = [findall(==(c), assign) for c in 1:C]
    sites = [Site(net.sites[piv[c]].xy,
                  reduce(vcat, [net.sites[n].S for n in members[c]]; init=Supplier[]),
                  reduce(vcat, [net.sites[n].D for n in members[c]]; init=Consumer[]),
                  reduce(vcat, [net.sites[n].T for n in members[c]]; init=Tech[]))
             for c in 1:C]
    merged = Dict{NTuple{3,Int},Tuple{Float64,Float64}}()
    for arc in net.arcs
        cf, ct = assign[arc.from], assign[arc.to]
        cf == ct && continue
        key = (cf, ct, arc.prod)
        cap, cost = get(merged, key, (0.0, Inf))
        merged[key] = (cap + arc.cap, min(cost, arc.cost))
    end
    arcs = [Arc(k[1], k[2], k[3], v[1], v[2]) for (k, v) in sort(collect(merged))]
    return build_graph(Network(sites, arcs, net.nprod))
end

# ----------------------------------------------------------- sampling ----
"""
    sample_arcs(g, fraction, rng) -> OptiGraph

Keep a random fraction of the transport optinodes and drop the rest (their
flow is forced to zero). The result is a restriction of the original model,
so its optimal solution is feasible and its value is a LOWER bound.
"""
function sample_arcs(g::OptiGraph, fraction::Float64, rng)
    net = g[:network]
    A = length(net.arcs)
    keep = sort(randperm(rng, A)[1:max(1, round(Int, fraction * A))])
    return build_graph(Network(net.sites, net.arcs[keep], net.nprod))
end

end # module
