# How much of the county network's structure survives aggregation?
#   julia --project=. run_fidelity.jl national_plastic_data   -> fidelity.json
# 1. Shipping distance: for random county pairs, the shortest path on the county graph vs. the shortest path the coarse
#    model sees (region links cost the shortest crossing arc, shipping inside a region is free). The coarse distance is
#    never longer, so the ratio is the share of the real shipping distance the coarse model accounts for.
# 2. Spectrum: with the normalized region indicator P (P'P = I), the coarse Laplacian P'LP interlaces the county
#    Laplacian: lambda_i(P'LP) >= lambda_i(L). We report the error on the 10 smallest nonzero eigenvalues and the share
#    of the 10 smoothest eigenvectors (the network's large-scale shape) that lies in the span of P.
include("plastic_model.jl")
using LinearAlgebra, Random

adj = [Tuple{Int,Float64}[] for _ in 1:NC]
for (i, (a, b)) in enumerate(arcs); push!(adj[a], (b, dist[i])); end
function dijkstra(adj, s)
    n = length(adj); d = fill(Inf, n); done = falses(n); d[s] = 0.0
    for _ in 1:n
        u = 0; best = Inf
        for v in 1:n; (!done[v] && d[v] < best) && (best = d[v]; u = v); end
        u == 0 && break
        done[u] = true
        for (v, w) in adj[u]; d[u] + w < d[v] && (d[v] = d[u] + w); end
    end
    return d
end

rng = Xoshiro(7)
srcs = randperm(rng, NC)[1:150]
dfull = Dict(s => dijkstra(adj, s) for s in srcs)
pairs = [(s, t) for s in srcs for t in randperm(rng, NC)[1:40] if t != s]

# county Laplacian (unweighted, symmetric)
A = zeros(NC, NC)
for (a, b) in arcs; A[a, b] = 1.0; A[b, a] = 1.0; end
L = Diagonal(vec(sum(A, dims=2))) - A
E = eigen(Symmetric(L))
k = 10
lam = E.values[2:k+1]; U = E.vectors[:, 2:k+1]
println("county spectrum done"); flush(stdout)

out = []
for K in [1, 3, 10, 30, 100, 300, 1000, NC]
    a = assign[K]; Kr = maximum(a)
    Ag = aggregate(a)
    cadj = [Tuple{Int,Float64}[] for _ in 1:Kr]
    for (i, (u, v)) in enumerate(Ag.links); push!(cadj[u], (v, Ag.dl[i])); end
    need = unique(a[s] for s in srcs)
    dc = Dict(q => dijkstra(cadj, q) for q in need)
    ratios = [dc[a[s]][a[t]] / dfull[s][t] for (s, t) in pairs if isfinite(dfull[s][t]) && dfull[s][t] > 0]
    sz = [count(==(q), a) for q in 1:Kr]
    P = zeros(NC, Kr); for c in 1:NC; P[c, a[c]] = 1 / sqrt(sz[a[c]]); end
    Lc = Symmetric(P' * L * P)
    lc = eigvals(Lc)
    m = min(k, Kr - 1)
    relerr = m > 0 ? [(lc[i+1] - lam[i]) / lam[i] for i in 1:m] : Float64[]
    capt = norm(P' * U)^2 / k
    r = Dict("K" => K, "links" => length(Ag.links), "dist_ratio_mean" => rd(sum(ratios) / length(ratios), 4),
             "dist_ratio_median" => rd(sort(ratios)[cld(length(ratios), 2)], 4), "pairs" => length(ratios),
             "eig_relerr" => rd.(relerr, 4), "eig_mean_relerr" => m > 0 ? rd(sum(relerr) / m, 4) : nothing,
             "eig_coarse" => rd.(lc[2:m+1], 5), "eig_county" => rd.(lam, 5), "shape_captured" => rd(capt, 4))
    println(r); flush(stdout)
    push!(out, r)
end
open(joinpath(@__DIR__, "fidelity.json"), "w") do io; JSON.print(io, Dict("k" => k, "levels" => out)); end
println("wrote fidelity.json")
