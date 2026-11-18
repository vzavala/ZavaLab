# run_distributed.jl
#
# Distributed-memory storage sizing with Plasmo.RemoteOptiGraph + PlasmoBenders.
#   Part 1: reproduce the Plasmo.jl storage-sizing tutorial (T = 20) as a RemoteOptiGraph
#           (planning graph on worker 2, operations graph on worker 3), solve with Benders,
#           record bounds, timing and structure counts.
#   Part 2: scale-up to T = 8760 hourly periods (repeating 24 h price pattern), operations
#           split into K consecutive-period blocks on separate workers, all linked to one
#           planning graph. Compared against a monolithic OptiGraph solved with HiGHS.
#
# Run:  julia --project=. run_distributed.jl         (writes distributed.json)
# Env:  DIST_T2 (default 8760) overrides the part-2 horizon (for quick tests).

const SCRIPT_T0 = time()
const PROJECT = dirname(Base.active_project())
ENV["JULIA_WORKER_TIMEOUT"] = get(ENV, "JULIA_WORKER_TIMEOUT", "600")  # machine may be loaded

using Distributed
using Plasmo, JuMP, HiGHS, JSON, PlasmoBenders
using Printf, Dates

r(x; d = 3) = x === nothing ? nothing : round(Float64(x); digits = d)
load_avg() = try
    s = read(`sysctl -n vm.loadavg`, String)
    parse.(Float64, split(strip(s, ['{', '}', ' ', '\n']))[1:3])
catch
    nothing
end

const QUIET_HIGHS = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false)

# --------------------------------------------------------------------------------------
# Distributed startup (timed separately)
# --------------------------------------------------------------------------------------
const NW_PART1 = 2
const KS = [1, 2, 4]                       # number of operations blocks in part 2
const NW_TOTAL = 1 + maximum(KS)           # planning worker + max blocks

t_addprocs = @elapsed addprocs(NW_TOTAL; exeflags = "--project=$(PROJECT)")
# NOTE: PlasmoBenders must also be loaded on the workers. With only Plasmo/HiGHS loaded
# (as in the tutorial snippet), BendersAlgorithm(...) fails on the first remote call with
#   KeyError: key Base.PkgId(Base.UUID("491f1417-..."), "PlasmoBenders") not found
# because PlasmoBenders closures are deserialized on the workers.
t_using = @elapsed @everywhere workers() begin
    using Plasmo, JuMP, HiGHS, PlasmoBenders
end
println("Distributed startup: addprocs($(NW_TOTAL)) = $(round(t_addprocs, digits=2)) s, ",
        "@everywhere using = $(round(t_using, digits=2)) s; workers = $(workers())")

# Remote build function: one block of operations periods on the worker's local OptiGraph.
@everywhere workers() begin
    function build_ops_block!(lg::OptiGraph, gamma::Vector{Float64}, beta::Vector{Float64},
                              zeta, d_sell, d_save, d_buy, y_bar, first_block::Bool,
                              cap_copy::Bool)
        L = length(gamma)
        @optinode(lg, n[1:L])
        for (j, node) in enumerate(n)
            @variable(node, 0 <= y_stored)
            @variable(node, 0 <= y_sell <= d_sell)
            @variable(node, -d_save <= y_save <= d_save)
            @variable(node, 0 <= x_buy <= d_buy)
            @constraint(node, y_save + y_sell - zeta * x_buy == 0)
            @objective(node, Min, x_buy * beta[j] - y_sell * gamma[j])
        end
        if first_block
            # tutorial: storage fixed at y_bar in period 1, y_save[1] not tied to storage
            @constraint(n[1], n[1][:y_stored] == y_bar)
        else
            # block-local copy of the previous period's storage (period before this block)
            @variable(n[1], s0 >= 0)
            @constraint(n[1], n[1][:y_stored] - s0 == n[1][:y_save])
            lg[:s0] = s0
        end
        @linkconstraint(lg, [i = 1:(L - 1)],
                        n[i + 1][:y_stored] - n[i][:y_stored] == n[i + 1][:y_save])
        lg[:ys] = [n[i][:y_stored] for i in 1:L]
        if cap_copy
            # block-local copy of the storage capacity; y_stored[t] <= cap stays on-worker
            @variable(n[1], cap >= 0)
            @linkconstraint(lg, [i = 2:L], n[i][:y_stored] - cap <= 0)
            @constraint(n[1], n[1][:y_stored] - cap <= 0)
            lg[:cap] = cap
        end
        set_to_node_objectives(lg)
        return nothing
    end
end

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
function graph_struct(rg::RemoteOptiGraph, role::String)
    return Dict(
        "role" => role,
        "worker" => get_worker(rg),
        "num_nodes" => num_local_nodes(rg),
        "num_variables" => num_local_variables(rg),
        # constraints stored in the OptiGraph on the worker (node constraints + RemoteEdge
        # link constraints), excluding variable bounds
        "num_constraints_on_worker" => num_local_constraints(rg) - num_local_link_constraints(rg),
        "num_node_constraints" => num_local_constraints(rg) - num_local_link_constraints(rg) -
                                  num_local_remote_link_constraints(rg),
        "num_remote_edges" => num_local_remote_edges(rg),
        "num_remote_edge_link_constraints" => num_local_remote_link_constraints(rg),
        "num_constraints_incl_bounds" => num_local_constraints(rg; count_variable_in_set_constraints = true) -
                                         num_local_link_constraints(rg),
    )
end

# Monolithic (regular, shared-memory) OptiGraph, same model as the tutorial.
function build_monolithic(gamma, beta, alpha, zeta, d_sell, d_save, d_buy, y_bar)
    T = length(gamma)
    g = OptiGraph()
    @optinode(g, p)
    @variable(p, storage_size >= 0)
    @objective(p, Min, alpha * storage_size)
    @optinode(g, n[1:T])
    for (j, node) in enumerate(n)
        @variable(node, 0 <= y_stored)
        @variable(node, 0 <= y_sell <= d_sell)
        @variable(node, -d_save <= y_save <= d_save)
        @variable(node, 0 <= x_buy <= d_buy)
        @constraint(node, y_save + y_sell - zeta * x_buy == 0)
        @objective(node, Min, x_buy * beta[j] - y_sell * gamma[j])
    end
    @constraint(n[1], n[1][:y_stored] == y_bar)
    @linkconstraint(g, [i = 1:(T - 1)], n[i + 1][:y_stored] - n[i][:y_stored] == n[i + 1][:y_save])
    @linkconstraint(g, [i = 1:T], n[i][:y_stored] <= p[:storage_size])
    set_to_node_objectives(g)
    return g, p
end

function solve_monolithic(gamma, beta, alpha, zeta, d_sell, d_save, d_buy, y_bar)
    t_b0 = time()
    g, p = build_monolithic(gamma, beta, alpha, zeta, d_sell, d_save, d_buy, y_bar)
    t_build = time() - t_b0
    set_optimizer(g, QUIET_HIGHS)
    t_solve = @elapsed optimize!(g)
    return Dict(
        "status" => string(termination_status(g)),
        "objective" => objective_value(g),
        "storage_size" => value(p[:storage_size]),
        "build_time_s" => t_build,
        "solve_time_s" => t_solve,
        "num_variables" => num_variables(g),
        "num_constraints" => num_constraints(g; count_variable_in_set_constraints = false),
    )
end

# Benders bookkeeping
function benders_record(b, t_init, t_run)
    lbs = b.lower_bounds
    ubs = b.upper_bounds
    best = get_upper_bounds(b; monotonic = true)
    return Dict(
        "status" => string(b.status),
        "iterations" => b.current_iter,
        "objective" => b.objective_value,
        "final_lower_bound" => lbs[end],
        "final_best_upper_bound" => b.best_upper_bound,
        "init_time_s" => t_init,
        "run_time_s" => t_run,
        "total_time_s" => t_init + t_run,
        "time_root_solves_s" => b.time_root_problem_solve,
        "time_subproblem_solves_s" => b.time_subproblem_solves,
        "lower_bounds" => lbs,
        "upper_bounds_iterate" => ubs,
        "upper_bounds_best" => best,
        "iteration_times_s" => b.time_iterations,
    )
end

roundrec!(d::Dict) = (for (k, v) in d
    if v isa AbstractFloat
        d[k] = abs(v) >= 100 ? r(v; d = 2) : r(v; d = 4)
    elseif v isa AbstractVector{<:Real} && !(eltype(v) <: Integer)
        d[k] = [abs(x) >= 100 ? r(x; d = 2) : r(x; d = 4) for x in v]
    end
end; d)

# ======================================================================================
# PART 1: tutorial reproduction (T = 20), planning on worker 2, operations on worker 3
# ======================================================================================
println("\n=== PART 1 ===")
part1 = Dict{String, Any}()
let
    T = 20
    gamma = fill(5, T); beta = fill(20, T); alpha = 10; zeta = 2
    gamma[8:10] .= 20; gamma[16:20] .= 50; d_sell = 50; d_save = 20; d_buy = 15; y_bar = 10

    t_build = @elapsed begin
        graph = RemoteOptiGraph(worker = 1)
        planning_graph = RemoteOptiGraph(worker = 2)
        operation_graph = RemoteOptiGraph(worker = 3)
        add_subgraph(graph, planning_graph); add_subgraph(graph, operation_graph)

        @optinode(planning_graph, planning_node)
        @variable(planning_node, storage_size >= 0)
        @objective(planning_node, Min, storage_size * alpha)

        @optinode(operation_graph, operation_nodes[1:T])
        for (j, node) in enumerate(operation_nodes)
            @variable(node, 0 <= y_stored)
            @variable(node, 0 <= y_sell <= d_sell)
            @variable(node, -d_save <= y_save <= d_save)
            @variable(node, 0 <= x_buy <= d_buy)
            @constraint(node, y_save + y_sell - zeta * x_buy == 0)
            @objective(node, Min, x_buy * beta[j] - y_sell * gamma[j])
        end
        @constraint(operation_nodes[1], operation_nodes[1][:y_stored] == y_bar)
        @linkconstraint(operation_graph, [i = 1:(T - 1)],
            operation_nodes[i + 1][:y_stored] - operation_nodes[i][:y_stored] == operation_nodes[i + 1][:y_save])
        @linkconstraint(graph, [i = 1:T], operation_nodes[i][:y_stored] <= planning_node[:storage_size])
        set_to_node_objectives(planning_graph); set_to_node_objectives(operation_graph)
    end

    # ---- structure (counted BEFORE Benders adds copies/slacks/cuts) ----
    iwe = local_edges(graph)
    structure = Dict(
        "top_graph" => Dict(
            "worker" => get_worker(graph),
            "num_nodes_own" => num_local_nodes(graph),
            "num_subgraphs" => num_local_subgraphs(graph),
            "num_interworker_edges" => num_local_edges(graph),
            "num_interworker_link_constraints" => num_local_link_constraints(graph),
            "interworker_edge_types" => unique(string.(typeof.(iwe))),
            "total_nodes" => num_nodes(graph),
            "total_variables" => num_variables(graph),
            "total_link_constraints_all_levels" =>
                num_link_constraints(graph) + num_remote_link_constraints(graph),
        ),
        "planning_graph" => graph_struct(planning_graph, "planning (storage_size)"),
        "operation_graph" => graph_struct(operation_graph, "operations (T = 20 periods)"),
        "link_constraints" => Dict(
            "planning_to_operations_interworker" => num_local_link_constraints(graph),
            "within_operations_remote_edges" => num_local_remote_link_constraints(operation_graph),
            "within_planning_remote_edges" => num_local_remote_link_constraints(planning_graph),
        ),
        "how_counted" => Dict(
            "worker" => "Plasmo.get_worker(rg)",
            "num_nodes" => "Plasmo.num_local_nodes(rg) (nodes in the OptiGraph stored on that worker)",
            "num_variables" => "Plasmo.num_local_variables(rg)",
            "num_constraints_on_worker" => "Plasmo.num_local_constraints(rg) - Plasmo.num_local_link_constraints(rg): constraints of the worker-side OptiGraph (node constraints + its own link constraints), variable bounds excluded",
            "num_node_constraints" => "num_constraints_on_worker - Plasmo.num_local_remote_link_constraints(rg)",
            "num_constraints_incl_bounds" => "same, with count_variable_in_set_constraints = true",
            "num_remote_edges" => "Plasmo.num_local_remote_edges(rg) (OptiEdges inside the worker-side OptiGraph)",
            "num_remote_edge_link_constraints" => "Plasmo.num_local_remote_link_constraints(rg)",
            "num_interworker_edges" => "Plasmo.num_local_edges(graph) on the top-level RemoteOptiGraph (worker 1); element type Plasmo.InterWorkerEdge",
            "num_interworker_link_constraints" => "Plasmo.num_local_link_constraints(graph)",
        ),
    )
    println(JSON.json(structure, 2))

    # ---- Benders ----
    t_init = @elapsed begin
        b = PlasmoBenders.BendersAlgorithm(graph, planning_graph; add_slacks = true,
                                           M = -1e6, solver = QUIET_HIGHS)
    end
    t_run = @elapsed run_algorithm!(b)
    rec = benders_record(b, t_init, t_run)
    rec["storage_size"] = value(b, planning_node[:storage_size])
    rec["build_time_s"] = t_build
    roundrec!(rec)

    mono = solve_monolithic(Float64.(gamma), Float64.(beta), alpha, zeta, d_sell, d_save, d_buy, y_bar)
    roundrec!(mono)
    println("Part 1 Benders objective = ", rec["objective"], "; monolithic = ", mono["objective"])

    part1["data"] = Dict("T" => T, "alpha" => alpha, "beta" => 20, "zeta" => zeta,
        "gamma" => gamma, "d_sell" => d_sell, "d_save" => d_save, "d_buy" => d_buy, "y_bar" => y_bar)
    part1["structure"] = structure
    part1["benders_options"] = Dict("root" => "planning_graph", "add_slacks" => true,
        "M" => -1e6, "solver" => "HiGHS (output_flag = false)", "tol" => 1e-7,
        "max_iters" => 100, "parallelize_benders" => false)
    part1["benders"] = rec
    part1["monolithic_optigraph_check"] = mono
    part1["reference_objective"] = -10700.0
    part1["matches_reference"] = abs(rec["objective"] - (-10700.0)) <= 1e-6 * 10700
    part1["note"] = "Benders times on this tiny instance are dominated by first-call compilation " *
                    "and remote-call latency."
end

# ======================================================================================
# PART 2: scale-up, T hourly periods, K operations blocks
# ======================================================================================
println("\n=== PART 2 ===")
const T2 = parse(Int, get(ENV, "DIST_T2", "8760"))

function price_pattern(T)
    gamma = zeros(T)
    for t in 1:T
        h = mod(t - 1, 24)                       # hour of day 0..23
        gamma[t] = (h <= 6 || h >= 22) ? 6.0 : (h <= 16 ? 18.0 : 45.0)
    end
    return gamma
end

const P2 = (alpha = 10.0, zeta = 2.0, d_sell = 50.0, d_save = 20.0, d_buy = 15.0, y_bar = 10.0)

block_ranges(T, K) = [((k - 1) * div(T, K) + 1):(k == K ? T : k * div(T, K)) for k in 1:K]

"""
Build the RemoteOptiGraph: planning graph on worker `wp`, block k on worker `wk[k]`.
Exact reformulation of the monolithic model (see JSON description).
"""
function build_remote(gamma, beta, K, wp, wk; links::Symbol = :copy)
    T = length(gamma)
    graph = RemoteOptiGraph(worker = 1)
    pg = RemoteOptiGraph(worker = wp)
    add_subgraph(graph, pg)
    @optinode(pg, planning_node)
    @variable(planning_node, storage_size >= 0)
    z = Dict{Int, Any}()
    for k in 2:K
        # z[k] = storage level at the last period of block k-1 (handoff variable)
        z[k] = @variable(planning_node, lower_bound = 0, base_name = "z$(k)")
        @constraint(planning_node, z[k] - storage_size <= 0)   # valid (y_stored <= size)
    end
    @objective(planning_node, Min, P2.alpha * storage_size)
    set_to_node_objectives(pg)

    ranges = block_ranges(T, K)
    blocks = RemoteOptiGraph[]
    for k in 1:K
        bg = RemoteOptiGraph(worker = wk[k])
        add_subgraph(graph, bg)
        push!(blocks, bg)
    end
    # build all blocks on their workers concurrently (one remote call each)
    @sync for k in 1:K
        darray = blocks[k].graph
        gk = gamma[ranges[k]]; bk = beta[ranges[k]]; fb = (k == 1); cc = (links == :copy)
        p = P2
        @async remotecall_wait(wk[k]) do
            build_ops_block!(Plasmo.localpart(darray)[1], gk, bk, p.zeta, p.d_sell,
                             p.d_save, p.d_buy, p.y_bar, fb, cc)
        end
    end
    # inter-worker links (stored as InterWorkerEdges on worker 1)
    for k in 1:K
        ys = blocks[k][:ys]                                  # one remote fetch
        if links == :copy
            cap = blocks[k][:cap]
            @linkconstraint(graph, cap == storage_size)      # 1 inter-worker link per block
        else  # :direct (tutorial style): one inter-worker link per period
            @linkconstraint(graph, [i = 1:length(ys)], ys[i] <= storage_size)
        end
        if k >= 2
            s0 = blocks[k][:s0]
            @linkconstraint(graph, s0 == z[k])               # block k start = handoff
        end
        if k <= K - 1
            @linkconstraint(graph, ys[end] == z[k + 1])      # block k end = handoff
        end
    end
    return graph, pg, blocks, planning_node
end

function run_benders_config(gamma, beta, K, wp, wk; parallel::Bool, M, max_iters = 500,
                            time_limit = 600.0, tol = 1e-6, links::Symbol = :copy)
    t_b0 = time()
    graph, pg, blocks, pn = build_remote(gamma, beta, K, wp, wk; links = links)
    t_build = time() - t_b0
    n_iwe = num_local_edges(graph)
    n_iwlc = num_local_link_constraints(graph)
    t_i0 = time()
    b = PlasmoBenders.BendersAlgorithm(graph, pg; add_slacks = true, M = M,
            solver = QUIET_HIGHS, parallelize_benders = parallel,
            max_iters = max_iters, time_limit = time_limit, tol = tol)
    t_init = time() - t_i0
    t_run = @elapsed run_algorithm!(b; output = false)
    rec = benders_record(b, t_init, t_run)
    rec["build_time_s"] = t_build
    rec["storage_size"] = value(b, pn[:storage_size])
    rec["num_interworker_edges"] = n_iwe
    rec["num_interworker_link_constraints"] = n_iwlc
    rec["block_sizes"] = length.(block_ranges(length(gamma), K))
    rec["block_workers"] = wk
    rec["planning_worker"] = wp
    rec["capacity_links"] = string(links)
    rec["T"] = length(gamma)
    return rec
end

part2 = Dict{String, Any}()
let
    wks = workers()
    wp = wks[1]                       # planning graph worker (2)
    gamma = price_pattern(T2); beta = fill(20.0, T2)
    # valid lower bound on any operations block's cost (incl. nonnegative slack costs):
    # cost_t = beta*x_buy - gamma_t*y_sell >= -gamma_t*d_sell
    Mval = -sum(gamma) * P2.d_sell
    Mval = -10.0^ceil(log10(-Mval))   # round to a power of ten below

    # ---- warm-up (compile everything on all workers with a small instance) ----
    println("warm-up ...")
    t_warm = @elapsed begin
        gw = price_pattern(48); bw = fill(20.0, 48)
        solve_monolithic(gw, bw, P2.alpha, P2.zeta, P2.d_sell, P2.d_save, P2.d_buy, P2.y_bar)
        for K in KS, par in (false, true)
            K == 1 && par && continue
            run_benders_config(gw, bw, K, wp, wks[2:(K + 1)]; parallel = par, M = -1e5)
        end
        run_benders_config(gw, bw, 1, wp, wks[2:2]; parallel = false, M = -1e5, links = :direct)
    end
    println("warm-up done in $(round(t_warm, digits=1)) s")

    # ---- (i) monolithic ----
    println("monolithic T = $T2 ...")
    mono = solve_monolithic(gamma, beta, P2.alpha, P2.zeta, P2.d_sell, P2.d_save, P2.d_buy, P2.y_bar)
    mono["total_time_s"] = mono["build_time_s"] + mono["solve_time_s"]
    roundrec!(mono)
    println("  objective = $(mono["objective"]), size = $(mono["storage_size"]), " *
            "build $(mono["build_time_s"]) s, solve $(mono["solve_time_s"]) s")

    # ---- (ii) Benders configurations ----
    configs = Any[]
    for (K, par) in [(1, false), (2, false), (2, true), (4, false), (4, true)]
        println("Benders K = $K, parallelize_benders = $par ...")
        la = load_avg()
        rec = run_benders_config(gamma, beta, K, wp, wks[2:(K + 1)]; parallel = par, M = Mval)
        rec["K"] = K
        rec["parallelize_benders"] = par
        rec["num_workers_used"] = 1 + K
        rec["load_avg_before"] = la
        rec["objective_rel_diff_vs_monolithic"] =
            abs(rec["objective"] - mono["objective"]) / abs(mono["objective"])
        roundrec!(rec)
        rec["objective_rel_diff_vs_monolithic"] = round(rec["objective_rel_diff_vs_monolithic"], sigdigits = 3)
        # keep the per-iteration history only if short; otherwise summarize
        println("  status $(rec["status"]) iters $(rec["iterations"]) obj $(rec["objective"]) " *
                "LB $(rec["final_lower_bound"]) size $(rec["storage_size"]) " *
                "build $(rec["build_time_s"]) init $(rec["init_time_s"]) run $(rec["run_time_s"])")
        push!(configs, rec)
    end

    # ---- side experiment: tutorial-style per-period capacity links vs. one copy link ----
    Tls = min(720, T2)
    gls = price_pattern(Tls); bls = fill(20.0, Tls)
    link_cmp = Any[]
    for lk in (:direct, :copy)
        println("link-style comparison T = $Tls, K = 1, links = $lk ...")
        rec = run_benders_config(gls, bls, 1, wp, wks[2:2]; parallel = false,
                                 M = -10.0^ceil(log10(sum(gls) * P2.d_sell)), links = lk)
        for key in ("lower_bounds", "upper_bounds_iterate", "upper_bounds_best", "iteration_times_s")
            delete!(rec, key)
        end
        roundrec!(rec)
        println("  iters $(rec["iterations"]) obj $(rec["objective"]) build $(rec["build_time_s"]) " *
                "init $(rec["init_time_s"]) run $(rec["run_time_s"]) IWE $(rec["num_interworker_edges"])")
        push!(link_cmp, rec)
    end
    gm = solve_monolithic(gls, bls, P2.alpha, P2.zeta, P2.d_sell, P2.d_save, P2.d_buy, P2.y_bar)
    part2["link_style_comparison"] = Dict(
        "purpose" => "Shows why part 2 uses one capacity-copy link per block: with the tutorial's per-period links y_stored[t] <= storage_size as InterWorkerEdges, BendersAlgorithm initialization grows with T (PlasmoBenders adds copy/slack variables and constraints per inter-worker link via remote calls).",
        "T" => Tls, "K" => 1,
        "monolithic_objective" => r(gm["objective"]; d = 2),
        "runs" => link_cmp)

    part2["model"] = Dict(
        "T" => T2,
        "price_pattern" => "gamma_t (sell price) = 6 for hours 0-6 and 22-23, 18 for hours 7-16, 45 for hours 17-21 (hour = (t-1) mod 24); beta_t = 20",
        "other_data" => Dict("alpha" => P2.alpha, "zeta" => P2.zeta, "d_sell" => P2.d_sell,
                             "d_save" => P2.d_save, "d_buy" => P2.d_buy, "y_bar" => P2.y_bar),
        "monolithic_model" => "Identical to the tutorial model with T = $(T2): one planning node (storage_size, cost alpha*size), T operation nodes, storage balance y_stored[t+1] - y_stored[t] = y_save[t+1] for t = 1..T-1, y_stored[1] = y_bar, y_stored[t] <= storage_size for all t.",
        "decomposed_model" => "Exact reformulation (same optimal value). Capacity: each block k has a local copy cap_k >= 0 with local constraints y_stored[t] <= cap_k for t in block k (stored on block k's worker), and ONE inter-worker link cap_k = storage_size (instead of the tutorial's one inter-worker link y_stored[t] <= storage_size per period; see link_style_comparison). Operations are split into K blocks of consecutive periods (block k on its own worker). Block 1 is unchanged (y_stored[1] = y_bar). Each block k >= 2 gets a local variable s0_k >= 0 on its first node, and its first balance becomes y_stored[first] - s0_k = y_save[first]. The planning node gets handoff variables z_k >= 0 (k = 2..K) with the redundant valid constraint z_k <= storage_size. Inter-worker link constraints: cap_k = storage_size, y_stored[last of block k-1] = z_k, and s0_k = z_k. Every link involves the planning graph, so the subgraph graph is a star (tree) rooted at planning; consecutive blocks are coupled only through z_k. Benders master variables: storage_size and z_2..z_K. Per block: 1 + (k>1) + (k<K) inter-worker link constraints.",
        "benders_options" => Dict("root" => "planning_graph", "add_slacks" => true,
            "slack_penalty" => 1e6, "M" => Mval,
            "M_justification" => "each block's cost >= -sum_t gamma_t*d_sell = $(-sum(gamma)*P2.d_sell); M rounded down to a power of ten. M = -1e6 would be invalid for T = 8760.",
            "tol" => 1e-6, "max_iters" => 500, "time_limit_s" => 600,
            "solver" => "HiGHS (output_flag = false)"),
        "warm_up" => "Before timing, every configuration and the monolithic solve were run once on a T = 48 instance so that JIT compilation on the main process and all workers is excluded from the reported times. Warm-up took $(round(t_warm, digits=1)) s.",
    )
    part2["monolithic"] = mono
    part2["benders_runs"] = configs
end

# ======================================================================================
# Write JSON
# ======================================================================================
total_runtime = time() - SCRIPT_T0
out = Dict(
    "schema" => Dict(
        "description" => "Results of run_distributed.jl: Plasmo.jl RemoteOptiGraph storage sizing (tutorial reproduction and scale-up). Objectives are costs (min), negative = profit. Times are wall-clock seconds.",
        "environment" => "versions, threads, workers, machine load average (1/5/15 min) at start and end; the machine was shared with other jobs, so timings are noisy",
        "distributed_startup" => "addprocs_s: time of addprocs(n); everywhere_using_s: time of @everywhere using Plasmo, JuMP, HiGHS",
        "part1" => "data; structure (per-graph worker/nodes/variables/constraints and InterWorkerEdge/link counts, with how_counted); benders (status, iterations, objective, final bounds, lower_bounds/upper_bounds_iterate/upper_bounds_best per iteration, iteration_times_s, build/init/run times, storage_size); monolithic_optigraph_check; matches_reference",
        "part2" => "model (data, monolithic and decomposed model description, Benders options, warm-up note); monolithic (objective, storage_size, build/solve times, sizes); benders_runs[] (K, parallelize_benders, num_workers_used, block_workers, planning_worker, block_sizes, num_interworker_edges/link_constraints, build/init/run/total times, iterations, objective, bounds history, storage_size, objective_rel_diff_vs_monolithic, load_avg_before)",
        "total_runtime_s" => "wall time of the whole script from start to just before rmprocs (includes Distributed startup, compilation, warm-up)",
    ),
    "environment" => Dict(
        "julia" => string(VERSION),
        "Plasmo" => string(pkgversion(Plasmo)),
        "PlasmoBenders" => string(pkgversion(PlasmoBenders)),
        "JuMP" => string(pkgversion(JuMP)),
        "HiGHS" => string(pkgversion(HiGHS)),
        "main_threads" => Threads.nthreads(),
        "cpu_threads" => Sys.CPU_THREADS,
        "num_workers" => nworkers(),
        "load_avg_end" => load_avg(),
        "date" => string(now()),
    ),
    "distributed_startup" => Dict("num_workers_added" => NW_TOTAL,
        "addprocs_s" => r(t_addprocs; d = 2), "everywhere_using_s" => r(t_using; d = 2),
        "everywhere_packages" => "Plasmo, JuMP, HiGHS, PlasmoBenders",
        "note" => "All $(NW_TOTAL) workers are added once at the start; part 1 uses workers 2 and 3 only."),
    "issues" => [
        "PlasmoBenders must be loaded on all workers (@everywhere using PlasmoBenders); otherwise BendersAlgorithm fails with 'On worker 3: KeyError: key Base.PkgId(Base.UUID(\"491f1417-53b2-48aa-b9da-44cdd6c031b7\"), \"PlasmoBenders\") not found'.",
        "PlasmoBenders default M = 0 (lower bound on each subproblem cost-to-go) is invalid here because operations costs are negative; M is passed explicitly (part 1: -1e6; part 2: see part2.model.benders_options).",
        "time_subproblem_solves_s is PlasmoBenders internal bookkeeping; in serial mode it appears to time only the remote dispatch (values ~1e-3 s), in parallel mode it includes waiting for the remote solves, so it is not comparable across modes. Use run_time_s.",
    ],
    "part1" => part1,
    "part2" => part2,
    "total_runtime_s" => r(total_runtime; d = 1),
)
open(joinpath(PROJECT, "distributed.json"), "w") do io
    JSON.print(io, out, 2)
end
println("\nwrote distributed.json; total runtime $(round(total_runtime, digits=1)) s")

rmprocs(workers())
println("workers removed: nprocs = ", nprocs())
