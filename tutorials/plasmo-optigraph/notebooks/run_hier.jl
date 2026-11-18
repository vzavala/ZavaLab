# Hierarchical modeling experiments for the tutorial (writes hier.json).
#   julia --project=. run_hier.jl
#
# A. Storage sizing (Cole et al., Math. Prog. Comp. 2026; Plasmo.jl storage tutorial):
#    planning subgraph (storage size) linked to an operations subgraph (T periods).
#    Solved monolithically and with PlasmoBenders (planning graph as root).
# Note: M (lower bound on each cost-to-go) must be negative here, since operations earn revenue.
# B. Nested time blocks: the operations horizon split into a chain of K subgraphs,
#    solved with PlasmoBenders from different roots (root choice sets the stages).
using Plasmo, HiGHS, PlasmoBenders, JSON, JuMP

const OPT = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false)

# --------------------------------------------------------------- data ----
function tutorial_prices(T)
    gamma = fill(5.0, T); beta = fill(20.0, T)
    gamma[8:10] .= 20; gamma[16:20] .= 50
    return gamma, beta
end

"Operations node for one period, exactly as in the Plasmo.jl storage tutorial."
function add_period!(g, γ, β; zeta=2, d_sell=50, d_save=20, d_buy=15)
    n = add_node(g)
    @variable(n, 0 <= y_stored)
    @variable(n, 0 <= y_sell <= d_sell)
    @variable(n, -d_save <= y_save <= d_save)
    @variable(n, 0 <= x_buy <= d_buy)
    @constraint(n, y_save + y_sell - zeta * x_buy == 0)
    @objective(n, Min, x_buy * β - y_sell * γ)
    return n
end

# ----------------------------------------------------- A. sizing model ----
function sizing_graph(T, gamma, beta; alpha=10.0, y_bar=10.0)
    graph = OptiGraph(); planning = OptiGraph(); ops = OptiGraph()
    add_subgraph(graph, planning); add_subgraph(graph, ops)
    pn = add_node(planning)
    @variable(pn, storage_size >= 0)
    @objective(pn, Min, alpha * storage_size)
    on = [add_period!(ops, gamma[t], beta[t]) for t in 1:T]
    @constraint(on[1], on[1][:y_stored] == y_bar)
    @linkconstraint(ops, [t = 1:T-1], on[t+1][:y_stored] - on[t][:y_stored] == on[t+1][:y_save])
    @linkconstraint(graph, [t = 1:T], on[t][:y_stored] <= pn[:storage_size])
    set_to_node_objectives(planning); set_to_node_objectives(ops)
    return graph, planning, ops, pn, on
end

function solve_mono!(graph)
    set_to_node_objectives(graph)
    set_optimizer(graph, OPT)
    t = @elapsed optimize!(graph)
    return objective_value(graph), t
end

T = 20
gamma, beta = tutorial_prices(T)

# monolithic solution + operating profile at the tutorial's alpha = 10
graph, planning, ops, pn, on = sizing_graph(T, gamma, beta)
obj, tm = solve_mono!(graph)
profile = Dict(
    "stored" => [value(graph, n[:y_stored]) for n in on],
    "sell"   => [value(graph, n[:y_sell]) for n in on],
    "buy"    => [value(graph, n[:x_buy]) for n in on],
    "save"   => [value(graph, n[:y_save]) for n in on],
    "gamma"  => gamma, "beta" => beta,
)
size_opt = value(graph, pn[:storage_size])
println("A mono: obj=$obj size=$size_opt t=$tm")

# Benders with the planning subgraph as root
graph, planning, ops, pn, on = sizing_graph(T, gamma, beta)
alg = BendersAlgorithm(graph, planning; solver=OPT, add_slacks=true, max_iters=50, tol=1e-6, M=-1e6)
tb = @elapsed run_algorithm!(alg)
benders_A = Dict("lb" => get_lower_bounds(alg), "ub" => get_upper_bounds(alg), "time" => tb, "mono" => obj)
println("A benders iters=", length(get_lower_bounds(alg)), " last LB=", last(get_lower_bounds(alg)), " UB=", last(get_upper_bounds(alg)))

# planning-cost sweep: how the planning decision responds
sweep = []
for alpha in [0.0, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0]
    g, _, _, p, o = sizing_graph(T, gamma, beta; alpha=alpha)
    v, _ = solve_mono!(g)
    push!(sweep, Dict("alpha" => alpha, "obj" => v, "size" => value(g, p[:storage_size]),
                      "stored" => [value(g, n[:y_stored]) for n in o]))
    println("  alpha=$alpha size=", value(g, p[:storage_size]), " obj=$v")
end

# ------------------------------------------------- B. nested time blocks ----
"Daily price cycle (24 periods/day): cheap at night, expensive in the evening."
function daily_prices(T)
    gamma = [t % 24 in 17:21 ? 45.0 : t % 24 in 7:16 ? 18.0 : 6.0 for t in 1:T]
    beta = fill(20.0, T)
    return gamma, beta
end

function chain_graph(T, K, gamma, beta; S=60.0, y_bar=10.0)
    graph = OptiGraph()
    blocks = [OptiGraph() for _ in 1:K]
    foreach(b -> add_subgraph(graph, b), blocks)
    L = T ÷ K
    nodes = Any[]
    for k in 1:K, j in 1:L
        t = (k - 1) * L + j
        n = add_period!(blocks[k], gamma[t], beta[t])
        @constraint(n, n[:y_stored] <= S)
        push!(nodes, n)
    end
    @constraint(nodes[1], nodes[1][:y_stored] == y_bar)
    for t in 1:T-1
        k1, k2 = (t - 1) ÷ L + 1, t ÷ L + 1
        g = k1 == k2 ? blocks[k1] : graph          # inside a block, or between blocks
        @linkconstraint(g, nodes[t+1][:y_stored] - nodes[t][:y_stored] == nodes[t+1][:y_save])
    end
    foreach(set_to_node_objectives, blocks)
    return graph, blocks
end

TB = 96
gB, bB = daily_prices(TB)
nested = []
for K in [2, 4, 8]
    g, _ = chain_graph(TB, K, gB, bB)
    mono, _ = solve_mono!(g)
    for root in unique([1, (K ÷ 2) + (K > 2 ? 0 : 0)])
        g, blocks = chain_graph(TB, K, gB, bB)
        a = BendersAlgorithm(g, blocks[root]; solver=OPT, add_slacks=true, max_iters=60, tol=1e-6, M=-1e6)
        t = @elapsed run_algorithm!(a)
        stages = maximum(abs(k - root) for k in 1:K) + 1
        push!(nested, Dict("K" => K, "root" => root, "stages" => stages, "mono" => mono,
                           "lb" => get_lower_bounds(a), "ub" => get_upper_bounds(a), "time" => t))
        println("B K=$K root=$root stages=$stages iters=", length(get_lower_bounds(a)),
                " LB=", last(get_lower_bounds(a)), " UB=", last(get_upper_bounds(a)), " mono=$mono")
    end
end

open(joinpath(@__DIR__, "hier.json"), "w") do io
    JSON.print(io, Dict("T" => T, "mono" => obj, "size" => size_opt, "profile" => profile,
                        "benders" => benders_A, "sweep" => sweep, "nested" => nested,
                        "TB" => TB, "gammaB" => gB))
end
println("wrote hier.json")
