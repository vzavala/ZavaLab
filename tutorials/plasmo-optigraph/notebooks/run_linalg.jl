# Graph structure at the linear-algebra level, on the grid QP of run_sensitivity.jl.
#   julia --project=. -t 8 run_linalg.jl     -> writes linalg.json
#
# 1. Extract the KKT matrix K = [H A'; A 0] generically from the Plasmo OptiGraph.
# 2. Orderings (natural, random, AMD, graph blocks): fill-in of a symbolic factorization.
# 3. Schur-complement solve over graph blocks (blocks in parallel threads) vs. a direct solve.
# 4. Spectrum of the reduced system S = A H^-1 A', the decay bound it implies, the measured decay, and
#    conjugate-gradient iterates on the reduced system spreading one hop per iteration.
using Plasmo, JuMP, HiGHS, JSON, Random, LinearAlgebra, SparseArrays, Printf
const MOI = JuMP.MOI
function spones(S)
    I_, J_, _ = findnz(S)
    return sparse(I_, J_, ones(length(I_)), size(S)...)
end

# ---------- the grid model, reused from run_sensitivity.jl for any size N ----------
const SRC = read(joinpath(@__DIR__, "run_sensitivity.jl"), String)
const HEADER = SRC[1:first(findfirst("objval(g, f, r)", SRC))-1]
function grid_module(N)
    m = Module(Symbol("Grid$N"))
    Core.eval(m, :(include_string(x) = Base.include_string($m, x)))
    Base.include_string(m, replace(HEADER, "const N = 20" => "const N = $N"))
    get(sym) = Base.invokelatest(getfield, m, sym)
    f_idx, f_ij, f_build = get(:idx), get(:ij), get(:build_graph)
    return (N=get(:N), NN=get(:NN), D=get(:D),
            idx=(a, b) -> Base.invokelatest(f_idx, a, b), ij=k -> Base.invokelatest(f_ij, k),
            build_graph=(d, r) -> Base.invokelatest(f_build, d, r))
end

# ---------- generic KKT extraction from an OptiGraph ----------
const AffF = GenericAffExpr{Float64,NodeVariableRef}
function kkt_from_graph(g)
    vars = all_variables(g)
    vi = Dict(v => k for (k, v) in enumerate(vars))
    n = length(vars)
    obj = objective_function(g)
    I, J, V = Int[], Int[], Float64[]
    c = zeros(n)
    for (p, a) in obj.terms
        i, j = vi[p.a], vi[p.b]
        if i == j
            push!(I, i); push!(J, i); push!(V, 2a)
        else
            push!(I, i); push!(J, j); push!(V, a); push!(I, j); push!(J, i); push!(V, a)
        end
    end
    for (v, a) in obj.aff.terms
        c[vi[v]] += a
    end
    H = sparse(I, J, V, n, n)
    rows = Vector{Vector{Pair{Int,Float64}}}(); b = Float64[]; islink = Bool[]
    for e in Plasmo.all_elements(g)          # (all_constraints(g, F, S) overflows on big graphs)
        for con in all_constraints(e, AffF, MOI.EqualTo{Float64})
            co = constraint_object(con)
            push!(rows, [vi[v] => a for (v, a) in co.func.terms])
            push!(b, MOI.constant(co.set) - co.func.constant)
            push!(islink, e isa Plasmo.OptiEdge)
        end
    end
    m = length(rows)
    Ia = Int[]; Ja = Int[]; Va = Float64[]
    for (r, t) in enumerate(rows), (j, a) in t
        push!(Ia, r); push!(Ja, j); push!(Va, a)
    end
    A = sparse(Ia, Ja, Va, m, n)
    K = [H A'; A spzeros(m, m)]
    return (K=K, H=H, A=A, c=c, b=b, vars=vars, rows=rows, islink=islink, n=n, m=m)
end

# ---------- orderings and symbolic fill ----------
"SPD surrogate with the same pattern, so any symmetric ordering can be factorized."
function surrogate(K)
    P = spones(K) + spones(K)'
    P = spones(P)
    return P + Diagonal(vec(sum(P, dims=2)) .+ 1.0)
end
function fill_stats(M, p)
    F = cholesky(Symmetric(M[p, p]); perm=collect(1:length(p)))
    L = sparse(F.L)
    cc = [L.colptr[j+1] - L.colptr[j] for j in 1:size(L, 2)]
    return (nnzL=nnz(L), flops=sum(Float64.(cc) .^ 2), L=L)
end
amd_perm(M) = cholesky(Symmetric(M)).p
function density(S, bins)
    n = size(S, 1); G = zeros(Int, bins, bins)
    I, J, _ = findnz(S)
    for (i, j) in zip(I, J)
        G[min(bins, 1 + (i - 1) * bins ÷ n), min(bins, 1 + (j - 1) * bins ÷ n)] += 1
    end
    return G
end

# block structure from the graph: each variable belongs to its node's grid block;
# a row is internal to a block if all its variables are, otherwise it is border.
function blocks(G, kk, nodes, B)
    nodeid = Dict(nodes[n] => n for n in 1:G.NN)
    blk(n) = ((i, j) = G.ij(n); ((i - 1) ÷ B) * (G.N ÷ B) + (j - 1) ÷ B + 1)
    nb = (G.N ÷ B)^2
    vb = [blk(nodeid[get_node(v)]) for v in kk.vars]
    rb = map(kk.rows) do t
        s = unique(vb[j] for (j, _) in t)
        length(s) == 1 ? s[1] : 0
    end
    return vb, rb, nb
end
function block_order(M, kk, vb, rb, nb)
    n = kk.n; order = Int[]; ranges = UnitRange{Int}[]
    for k in 1:nb
        idx = vcat(findall(==(k), vb), n .+ findall(==(k), rb))
        sub = M[idx, idx]
        p = isempty(idx) ? Int[] : amd_perm(sub)
        start = length(order) + 1
        append!(order, idx[p]); push!(ranges, start:length(order))
    end
    border = n .+ findall(==(0), rb)
    append!(order, border)
    return order, ranges, border
end

# ---------- Schur complement solve over blocks ----------
function schur_solve(K, rhs, kk, vb, rb, nb)
    n = kk.n
    bidx = [vcat(findall(==(k), vb), n .+ findall(==(k), rb)) for k in 1:nb]
    border = n .+ findall(==(0), rb)
    nbd = length(border)
    S = zeros(nbd, nbd); rS = rhs[border] .- 0.0
    Kb = Matrix(K[border, border])
    facts = Vector{Any}(undef, nb); KE = Vector{Matrix{Float64}}(undef, nb); Kr = Vector{Vector{Float64}}(undef, nb)
    t_par = @elapsed Threads.@threads for k in 1:nb
        idx = bidx[k]
        F = lu(K[idx, idx])
        E = Matrix(K[idx, border])
        facts[k] = F; KE[k] = F \ E; Kr[k] = F \ rhs[idx]
    end
    t_assemble = @elapsed begin
        S .= Kb
        for k in 1:nb
            E = Matrix(K[border, bidx[k]])
            S .-= E * KE[k]
            rS .-= E * Kr[k]
        end
    end
    t_s = @elapsed zb = lu(S) \ rS
    z = zeros(length(rhs)); z[border] = zb
    t_back = @elapsed Threads.@threads for k in 1:nb
        z[bidx[k]] = Kr[k] - KE[k] * zb
    end
    blocksizes = length.(bidx)
    return z, (t_parallel=t_par, t_assemble=t_assemble, t_schur=t_s, t_back=t_back,
               border=nbd, max_block=maximum(blocksizes), min_block=minimum(blocksizes), nblocks=nb)
end

function bfs(adj, src)
    d = fill(-1, length(adj)); d[src] = 0; q = [src]
    while !isempty(q)
        u = popfirst!(q)
        for v in adj[u]; d[v] < 0 && (d[v] = d[u] + 1; push!(q, v)); end
    end
    d
end
adjacency(K) = (P = spones(K); [setdiff(findnz(P[:, j])[1], j) for j in 1:size(P, 1)])
rd(x, k=6) = round(x, sigdigits=k)

out = Dict{String,Any}()
out["threads"] = Threads.nthreads()

# ================= N = 20: orderings, Schur, spectrum, diffusion =================
G = grid_module(20)
for r in (0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
    g, nodes, _ = G.build_graph(G.D, r)
    kk = kkt_from_graph(g)
    K = kk.K; rhs = vcat(-kk.c, kk.b)
    zdir = K \ rhs
    xs = zdir[1:kk.n]
    objk = 0.5 * dot(xs, kk.H * xs) + dot(kk.c, xs)
    rec = Dict{String,Any}("r" => r, "n" => kk.n, "m" => kk.m, "nnzK" => nnz(K), "kkt_objective" => rd(objk))
    optimize!(g); rec["highs_objective"] = rd(objective_value(g))
    println("r=$r: KKT size $(kk.n + kk.m), objective from KKT solve $(objk), HiGHS $(objective_value(g))")

    # --- reduced system: eliminating x from the KKT system leaves S = A H^{-1} A' ---
    Hd = diag(kk.H)
    @assert nnz(kk.H) == count(!iszero, Hd) "H is not diagonal"
    S = kk.A * Diagonal(1 ./ Hd) * kk.A'
    ev = eigvals(Symmetric(Matrix(S)))
    lmin, lmax = minimum(ev), maximum(ev); kappa = lmax / lmin
    q = (sqrt(kappa) - 1) / (sqrt(kappa) + 1)                       # Demko-Moss-Smith rate per hop of S's graph
    Cb = max(1 / lmin, (1 + sqrt(kappa))^2 / (2 * lmax))
    evK = eigvals(Symmetric(Matrix(K)))
    rec["kkt_spectrum"] = Dict("kappa" => rd(maximum(abs, evK) / minimum(abs, evK)), "n_neg" => count(<(0), evK), "n_pos" => count(>(0), evK))
    hedges = collect(range(0, lmax * 1.02, length=61)); hist = zeros(Int, 60)
    for x in ev; hist[clamp(searchsortedlast(hedges, x), 1, 60)] += 1; end
    rec["S_spectrum"] = Dict("lmin" => rd(lmin), "lmax" => rd(lmax), "kappa" => rd(kappa), "q_bound" => rd(q), "C_bound" => rd(Cb),
                             "hist_edges" => rd.(hedges, 4), "hist" => hist)

    # --- a right-hand-side perturbation: one more unit of demand at the center node ---
    center = G.idx(10, 10)
    rowid = findfirst(t -> any(kk.vars[j] == nodes[center][:g] for (j, _) in t), kk.rows)
    e = zeros(kk.n + kk.m); e[kk.n + rowid] = 1.0
    z = K \ e                                                         # KKT response to the perturbation
    lam = S \ e[kk.n+1:end]                                           # same response through S (sign: z_y = -lam)
    rec["kkt_vs_reduced"] = rd(norm(z[kk.n+1:end] + lam) / norm(lam))
    # grid distance of each balance row = grid distance of its node
    rownode = [findfirst(k -> any(kk.vars[j] == nodes[k][:g] for (j, _) in t), 1:G.NN) for t in kk.rows]
    gd = [abs(G.ij(rownode[i])[1] - 10) + abs(G.ij(rownode[i])[2] - 10) for i in 1:kk.m]
    maxd = maximum(gd)
    prof = [maximum(abs.(lam[gd .== d]); init=0.0) for d in 0:maxd]
    used = [d for d in 0:maxd if prof[d+1] > 1e-11]
    coef = hcat(ones(length(used)), Float64.(used)) \ log.(prof[used .+ 1])
    rec["decay"] = Dict("max_abs_lambda_by_grid_distance" => rd.(prof), "rho_measured_per_hop" => rd(exp(coef[2])),
                        "bound_curve" => rd.([Cb * q^d for d in 0:maxd]), "fit_range" => [first(used), last(used)])
    println("  S: kappa=$(rd(kappa)) bound q=$(rd(q)) measured=$(rd(exp(coef[2]))); full KKT kappa=$(rec["kkt_spectrum"]["kappa"]); KKT vs S diff=$(rec["kkt_vs_reduced"])")
    rowof = [findfirst(==(k), rownode) for k in 1:G.NN]
    rec["grid_lambda"] = rd.(abs.(lam[rowof]), 4)

    # --- conjugate gradients on S: after k steps the iterate reaches exactly k-1 hops ---
    if r == 1.0
        b = e[kk.n+1:end]; x = zeros(kk.m); res = b - S * x; p = copy(res); rs = dot(res, res)
        keep = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30]; snaps = Dict{String,Any}(); rad = Dict{String,Int}(); hist_r = Float64[]
        for k in 1:60
            Sp = S * p; al = rs / dot(p, Sp); x .+= al .* p; res .-= al .* Sp
            rsn = dot(res, res); push!(hist_r, sqrt(rsn)); p .= res .+ (rsn / rs) .* p; rs = rsn
            if k in keep
                snaps[string(k)] = rd.(abs.(x[rowof]), 3)
                rad[string(k)] = maximum(gd[abs.(x) .> 0])
            end
            sqrt(rsn) < 1e-13 && break
        end
        rec["cg"] = Dict("residual" => rd.(hist_r, 3), "snapshots" => snaps, "support_radius" => rad,
                         "final_error" => rd(norm(x - lam) / norm(lam)))
        println("  CG: $(length(hist_r)) its, radius $(rad), final err $(rec["cg"]["final_error"])")
    end

    if r == 1.0
        # --- orderings and fill ---
        M = surrogate(K)
        nat = collect(1:size(K, 1))
        rnd = randperm(Xoshiro(3), size(K, 1))
        amd = amd_perm(M)
        vb, rb, nb = blocks(G, kk, nodes, 5)
        blk, ranges, border = block_order(M, kk, vb, rb, nb)
        ords = Dict("natural" => nat, "random" => rnd, "amd" => amd, "graph" => blk)
        od = Dict{String,Any}()
        for (name, p) in ords
            st = fill_stats(M, p)
            od[name] = Dict("nnzL" => st.nnzL, "flops" => rd(st.flops), "K_density" => density(spones(K)[p, p], 120),
                            "L_density" => density(st.L, 120))
            println("  ordering $name: nnz(L)=$(st.nnzL) flops=$(rd(st.flops))")
        end
        od["graph_blocks"] = Dict("ranges" => [[first(rg), last(rg)] for rg in ranges], "border" => length(border), "nblocks" => nb)
        rec["orderings"] = od
        # --- Schur complement solve (16 blocks) vs direct ---
        zs, ts = schur_solve(K, rhs, kk, vb, rb, nb)
        rec["schur_check"] = Dict("rel_diff_vs_direct" => rd(norm(zs - zdir) / norm(zdir)), "timing" => ts)
        println("  schur vs direct rel diff = $(norm(zs - zdir) / norm(zdir))")
        # --- block-count sweep: work in blocks vs. border ---
        sweep = []
        for B in (20, 10, 5, 4, 2)
            vb2, rb2, nb2 = blocks(G, kk, nodes, B)
            bl, rg, bd = block_order(M, kk, vb2, rb2, nb2)
            fl = Float64[]
            for r_ in rg
                isempty(r_) && continue
                push!(fl, fill_stats(M[bl[r_], bl[r_]], collect(1:length(r_))).flops)
            end
            nbd = length(bd)
            push!(sweep, Dict("B" => B, "nblocks" => nb2, "border" => nbd, "block_flops_total" => rd(sum(fl)),
                "block_flops_max" => rd(maximum(fl)), "schur_flops" => rd(nbd^3 / 3), "max_block_size" => maximum(length.(rg))))
        end
        rec["block_sweep"] = sweep
    end
    out["r=$(r)"] = rec
end

# ================= larger grids: measured time, direct vs. Schur with threads =================
timing = []
for Nn in (40, 60)
    Gm = grid_module(Nn)
    g, nodes, _ = Gm.build_graph(Gm.D, 1.0)
    kk = kkt_from_graph(g); K = kk.K; rhs = vcat(-kk.c, kk.b)
    for rep in 1:2                                   # first rep compiles; keep the second
        td = @elapsed (zd = lu(K) \ rhs)
        for B in (Nn ÷ 2, Nn ÷ 4, Nn ÷ 5, Nn ÷ 10)
            Nn % B == 0 || continue
            vb, rb, nb = blocks(Gm, kk, nodes, B)
            ttot = @elapsed ((zs, ts) = schur_solve(K, rhs, kk, vb, rb, nb))
            rep == 2 && push!(timing, Dict("N" => Nn, "size" => kk.n + kk.m, "B" => B, "nblocks" => nb, "direct_s" => rd(td, 3),
                "schur_total_s" => rd(ttot, 3), "parallel_blocks_s" => rd(ts.t_parallel, 3), "assemble_s" => rd(ts.t_assemble, 3),
                "schur_solve_s" => rd(ts.t_schur, 3), "border" => ts.border, "max_block" => ts.max_block,
                "rel_diff" => rd(norm(zs - zd) / norm(zd), 3)))
            rep == 2 && println("N=$Nn blocks=$nb border=$(ts.border) direct=$(rd(td,3))s schur=$(rd(ttot,3))s (blocks $(rd(ts.t_parallel,3)) assemble $(rd(ts.t_assemble,3)) S $(rd(ts.t_schur,3))) diff=$(rd(norm(zs - zd) / norm(zd),3))")
        end
    end
end
out["timing"] = timing

open(joinpath(@__DIR__, "linalg.json"), "w") do io
    JSON.print(io, out)
end
println("wrote linalg.json")
