# Exponential decay of sensitivity + overlapping Schwarz on a 20x20 grid QP.
#   julia --project=. run_sensitivity.jl      -> writes sensitivity.json
#
# Model: node n=(i,j) has generation g_n, cost (a_n/2) g_n^2; each undirected 4-neighbor
# edge e=(u,v), u<v (linear index (i-1)*N+j), has flow f_e (positive u->v), cost (r/2) f_e^2,
# stored on the optinode of its lower-index endpoint u (= the owner of e).
# Balance at n: g_n + sum_{e into n} f_e - sum_{e out of n} f_e = d_n  (@linkconstraint when coupling).
using Plasmo, JuMP, HiGHS, JSON, Random, Printf, LinearAlgebra

const N = 20
const NN = N * N
idx(i, j) = (i - 1) * N + j
ij(k) = (div(k - 1, N) + 1, mod(k - 1, N) + 1)

rng = Xoshiro(1)
const D = 1.0 .+ rand(rng, NN)          # demand in [1,2)
const A = 1.0 .+ 0.5 .* rand(rng, NN)   # quadratic gen cost coefficient in [1,1.5)

# edges (u,v) with u<v; right and down neighbors
const EDGES = Tuple{Int,Int}[]
for i in 1:N, j in 1:N
    j < N && push!(EDGES, (idx(i, j), idx(i, j + 1)))
    i < N && push!(EDGES, (idx(i, j), idx(i + 1, j)))
end
const NE = length(EDGES)
const OUT = [Int[] for _ in 1:NN]; const INN = [Int[] for _ in 1:NN]
for (e, (u, v)) in enumerate(EDGES); push!(OUT[u], e); push!(INN[v], e); end
const NBR = [Int[] for _ in 1:NN]
for (u, v) in EDGES; push!(NBR[u], v); push!(NBR[v], u); end

function hops(src)
    dist = fill(-1, NN); dist[src] = 0; q = [src]
    while !isempty(q)
        u = popfirst!(q)
        for v in NBR[u]; dist[v] < 0 && (dist[v] = dist[u] + 1; push!(q, v)); end
    end
    dist
end

highs() = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false,
    "primal_feasibility_tolerance" => 1e-10, "dual_feasibility_tolerance" => 1e-10)

# ---------------- centralized model as a Plasmo OptiGraph ----------------
function build_graph(d, r)
    graph = OptiGraph()
    @optinode(graph, nodes[1:NN])
    for n in 1:NN
        nd = nodes[n]
        @variable(nd, g)
        @variable(nd, f[OUT[n]])              # flows owned by this node
        @objective(nd, Min, A[n] / 2 * g^2 + r / 2 * sum(f[e]^2 for e in OUT[n]; init=0.0))
    end
    flow(e) = nodes[EDGES[e][1]][:f][e]
    bal = Vector{Any}(undef, NN)
    for n in 1:NN
        ex = nodes[n][:g] + sum(flow(e) for e in INN[n]; init=0.0) - sum(flow(e) for e in OUT[n]; init=0.0)
        bal[n] = isempty(INN[n]) ? @constraint(nodes[n], ex == d[n]) : @linkconstraint(graph, ex == d[n])
    end
    set_to_node_objectives(graph)
    set_optimizer(graph, highs())
    return graph, nodes, flow
end

objval(g, f, r) = sum(A .* g .^ 2) / 2 + r / 2 * sum(f .^ 2)
balres(g, f, d) = maximum(abs(g[n] + sum(f[e] for e in INN[n]; init=0.0) - sum(f[e] for e in OUT[n]; init=0.0) - d[n]) for n in 1:NN)

function solve_central(d, r)
    graph, nodes, flow = build_graph(d, r)
    optimize!(graph)
    @assert termination_status(graph) == MOI.OPTIMAL
    g = [value(graph, nodes[n][:g]) for n in 1:NN]
    f = [value(graph, flow(e)) for e in 1:NE]
    return (g=g, f=f, obj=objective_value(graph), graph=graph, nodes=nodes)
end

# exact KKT sensitivity (linear QP): used only as a cross-check of the re-solve differences
function kkt_dg(r, k)
    Bm = zeros(NN, NE)
    for (e, (u, v)) in enumerate(EDGES); Bm[u, e] = -1; Bm[v, e] = 1; end
    H = Diagonal(vcat(A, fill(r, NE)))
    Jm = hcat(Matrix(1.0I, NN, NN), Bm)
    K = [Matrix(H) Jm'; Jm zeros(NN, NN)]
    rhs = zeros(NN + NE + NN); rhs[NN + NE + k] = 1.0
    sol = K \ rhs
    return sol[1:NN]
end

sig(x) = x == 0 ? 0.0 : round(x, sigdigits=6)

t0 = time()
pert = idx(10, 10)
dist = hops(pert)
cases = []
base_by_r = Dict{Float64,Any}()
for r in (1.0, 5.0)
    base = solve_central(D, r); base_by_r[r] = base
    br = balres(base.g, base.f, D)
    @printf("r=%.0f  central obj=%.8f  max balance residual=%.2e\n", r, base.obj, br)
    @assert br < 1e-6
    d2 = copy(D); d2[pert] += 1.0
    pt = solve_central(d2, r)
    dg = abs.(pt.g .- base.g)
    @assert argmax(dg) == pert
    exact = abs.(kkt_dg(r, pert))
    maxd = maximum(dist)
    maxper = [maximum(dg[dist .== k]) for k in 0:maxd]
    maxper_exact = [maximum(exact[dist .== k]) for k in 0:maxd]
    floor_ = 1e-8                                    # re-solve noise floor for the fit
    ks = [k for k in 0:maxd if maxper[k+1] > floor_]
    X = hcat(ones(length(ks)), Float64.(ks)); y = log.(maxper[ks .+ 1])
    c = X \ y
    ye = log.(maxper_exact); ce = hcat(ones(maxd + 1), 0:maxd) \ ye
    @printf("  decay: slope=%.4f per hop (factor %.4f), fit on k=%d..%d; exact-KKT slope=%.4f; max|resolve-KKT|=%.1e\n",
        c[2], exp(c[2]), first(ks), last(ks), ce[2], maximum(abs.(dg .- exact)))
    push!(cases, Dict(
        "r" => r, "central_objective" => sig(base.obj), "perturbed_objective" => sig(pt.obj),
        "max_balance_residual" => sig(br),
        "nodes" => [[ij(n)..., dist[n], sig(dg[n])] for n in 1:NN],
        "max_dg_by_distance" => sig.(maxper),
        "max_dg_by_distance_exact_kkt" => sig.(maxper_exact),
        "max_abs_resolve_minus_kkt" => sig(maximum(abs.(dg .- exact))),
        "fit" => Dict("model" => "log(max|dg|) = intercept + slope*distance",
            "intercept" => sig(c[1]), "slope" => sig(c[2]), "decay_factor_per_hop" => sig(exp(c[2])),
            "distances_used" => ks, "noise_floor" => floor_,
            "slope_exact_kkt_all_distances" => sig(ce[2])),
    ))
end

# ---------------- overlapping Schwarz (r = 1) ----------------
r = 1.0
cen = base_by_r[r]
B = 5; NB = div(N, B)
cores = [[idx(i, j) for i in (bi-1)*B+1:bi*B for j in (bj-1)*B+1:bj*B] for bi in 1:NB for bj in 1:NB]
owner_core = zeros(Int, NN); for (s, C) in enumerate(cores), n in C; owner_core[n] = s; end

function expand_set(C, w)
    inS = falses(NN); inS[C] .= true; front = copy(C)
    for _ in 1:w
        nf = Int[]
        for u in front, v in NBR[u]; inS[v] || (inS[v] = true; push!(nf, v)); end
        front = nf
    end
    inS
end

struct Sub
    model::Model; S::Vector{Int}; gv::Dict{Int,VariableRef}; fv::Dict{Int,VariableRef}
    con::Dict{Int,ConstraintRef}; bin::Dict{Int,Vector{Int}}; bout::Dict{Int,Vector{Int}}
    coreN::Vector{Int}; coreE::Vector{Int}
end

# Boundary flows enter the subproblem as constants in the balance right-hand sides
# (set_normalized_rhs), not as fixed variables: HiGHS 1.15.1's active-set QP solver
# returned "Solve error" on fixed columns with tiny values (see report).
function build_sub(C, w)
    inS = expand_set(C, w); S = findall(inS)
    m = Model(HiGHS.Optimizer); set_silent(m)   # default HiGHS tolerances for subproblems
    gv = Dict(n => @variable(m) for n in S)
    internal = [e for e in 1:NE if inS[EDGES[e][1]] && inS[EDGES[e][2]]]
    fv = Dict(e => @variable(m) for e in internal)
    isint = falses(NE); isint[internal] .= true
    bin = Dict(n => [e for e in INN[n] if !isint[e]] for n in S)
    bout = Dict(n => [e for e in OUT[n] if !isint[e]] for n in S)
    con = Dict(n => @constraint(m, gv[n] + sum(fv[e] for e in INN[n] if isint[e]; init=0.0)
                                     - sum(fv[e] for e in OUT[n] if isint[e]; init=0.0) == D[n]) for n in S)
    @objective(m, Min, sum(A[n] / 2 * gv[n]^2 for n in S) + sum(r / 2 * fv[e]^2 for e in internal; init=0.0))
    # edges owned by the core (lower-index endpoint in core) that the subproblem can update;
    # for w = 0 the core-owned edges leaving the subdomain are NOT internal and are never updated
    coreE = [e for e in internal if owner_core[EDGES[e][1]] == owner_core[C[1]]]
    Sub(m, S, gv, fv, con, bin, bout, C, coreE)
end

function solve_sub!(sb, f)
    for n in sb.S
        set_normalized_rhs(sb.con[n], D[n] - sum(f[e] for e in sb.bin[n]; init=0.0) + sum(f[e] for e in sb.bout[n]; init=0.0))
    end
    optimize!(sb.model)
    if termination_status(sb.model) != MOI.OPTIMAL       # fallback: HiGHS interior point
        NFAIL[] += 1
        set_attribute(sb.model, "solver", "ipm"); optimize!(sb.model); set_attribute(sb.model, "solver", "choose")
        termination_status(sb.model) == MOI.OPTIMAL || error("sub solve: ", termination_status(sb.model))
    end
    (Dict(n => value(sb.gv[n]) for n in sb.coreN), Dict(e => value(sb.fv[e]) for e in sb.coreE))
end

maxit = 60
const NFAIL = Ref(0)
schwarz = []
for w in 0:3
    subs = [build_sub(C, w) for C in cores]
    sizes = [length(sb.S) for sb in subs]
    for variant in ("jacobi", "gauss_seidel")
        g = zeros(NN); f = zeros(NE)
        eg = Float64[]; ef = Float64[]; gap = Float64[]; res = Float64[]
        ts = @elapsed for it in 1:maxit
            if variant == "jacobi"
                outs = [solve_sub!(sb, f) for sb in subs]
                for (gd, fd) in outs
                    for (n, v) in gd; g[n] = v; end
                    for (e, v) in fd; f[e] = v; end
                end
            else
                for sb in subs
                    gd, fd = solve_sub!(sb, f)
                    for (n, v) in gd; g[n] = v; end
                    for (e, v) in fd; f[e] = v; end
                end
            end
            it % 20 == 0 && (println("    it=$it err_g=", maximum(abs.(g .- cen.g)), " t=", round(time() - t0, digits=1)); flush(stdout))
            push!(eg, maximum(abs.(g .- cen.g))); push!(ef, maximum(abs.(f .- cen.f)))
            push!(gap, objval(g, f, r) - cen.obj); push!(res, balres(g, f, D))
        end
        hit = findfirst(<(1e-6), eg)
        flush(stdout); @printf("w=%d %-12s iters to 1e-6: %s  final err_g=%.2e err_f=%.2e gap=%.2e  (%.1fs)\n",
            w, variant, string(hit), eg[end], ef[end], gap[end], ts)
        push!(schwarz, Dict("overlap" => w, "variant" => variant,
            "subdomain_sizes" => Dict("min" => minimum(sizes), "max" => maximum(sizes)),
            "iters_to_1e-6" => hit, "final_err_g" => sig(eg[end]),
            "err_g" => sig.(eg), "err_f" => sig.(ef), "objective_gap" => sig.(gap),
            "max_balance_residual" => sig.(res), "seconds" => round(ts, digits=2), "highs_ipm_fallbacks" => NFAIL[]))
        NFAIL[] = 0
    end
end

runtime = time() - t0
out = Dict(
    "schema" => Dict(
        "grid" => "N x N grid, node (i,j) 1-based, linear index (i-1)*N+j; 4-neighbor edges",
        "cases[]" => "sensitivity case per flow-cost r: nodes = [[i, j, hop_distance, |dg|], ...] (NN entries); max_dg_by_distance[k+1] = max |dg| at hop distance k; fit = log-linear regression of max|dg| vs distance over distances with max|dg| > noise_floor",
        "schwarz[]" => "per (overlap, variant): err_g[it] = max_n |g_n - g*_n|, err_f[it] = max_e |f_e - f*_e|, objective_gap[it] = obj(iterate) - obj*, max_balance_residual[it]; iteration it = 1..max_iters; iters_to_1e-6 = first it with err_g < 1e-6 or null",
    ),
    "grid" => Dict("N" => N, "num_nodes" => NN, "num_edges" => NE),
    "parameters" => Dict(
        "demand" => "d_n = 1 + U[0,1), Xoshiro(1), drawn first", "gen_cost" => "a_n = 1 + 0.5*U[0,1), same RNG, drawn after d",
        "flow_cost_r" => [1.0, 5.0], "perturbation_node" => [ij(pert)...], "delta" => 1.0,
        "flow_ownership" => "flow on edge (u,v), u<v, lives on optinode u (lower linear index); positive = u->v",
        "solver" => "HiGHS, primal/dual feasibility tol 1e-10"),
    "central_objective" => Dict("r=1" => sig(base_by_r[1.0].obj), "r=5" => sig(base_by_r[5.0].obj)),
    "cases" => cases,
    "schwarz_setup" => Dict("r" => r, "block" => B, "num_subdomains" => NB^2, "overlaps" => [0, 1, 2, 3],
        "max_iters" => maxit, "init" => "g = 0, f = 0",
        "subproblem" => "expanded set S = core + w hops; g on S and flows with both ends in S free; flows with one end in S held at current iterate (as constants in balance RHS); balances at all n in S",
        "restriction" => "keep g on core nodes and flows on edges whose lower-index endpoint is in the core",
        "jacobi" => "all 16 subproblems use previous iterate", "gauss_seidel" => "subdomains in row-major order, each uses latest values"),
    "schwarz" => schwarz,
    "runtime_seconds" => round(runtime, digits=1),
)
open(joinpath(@__DIR__, "sensitivity.json"), "w") do io; JSON.print(io, out); end
@printf("runtime %.1f s; wrote sensitivity.json (%d bytes)\n", runtime, filesize(joinpath(@__DIR__, "sensitivity.json")))
