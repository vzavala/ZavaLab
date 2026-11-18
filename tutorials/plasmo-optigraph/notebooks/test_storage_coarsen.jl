# The same generic coarsen() on a different model: the storage sizing problem
# (planning + operations), coarsened in TIME by merging periods into blocks.
#   julia --project=. test_storage_coarsen.jl
include("graph_coarsening.jl")
using .GraphCoarsening, Plasmo, JuMP, HiGHS, JSON

const OPT = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false)

"Storage sizing graph (Plasmo.jl tutorial data) with a record of what each element is."
function storage_graph(; T=20, alpha=10.0, zeta=2, d_sell=50, d_save=20, d_buy=15, y_bar=10)
    gamma = fill(5.0, T); beta = fill(20.0, T); gamma[8:10] .= 20; gamma[16:20] .= 50
    graph = OptiGraph(); planning = OptiGraph(); ops = OptiGraph()
    add_subgraph(graph, planning); add_subgraph(graph, ops)
    pn = add_node(planning)
    @variable(pn, storage_size >= 0)
    op = [add_node(ops) for _ in 1:T]
    role = IdDict{Any,Any}()          # variable/constraint -> (kind, period)
    for (t, n) in enumerate(op)
        @variable(n, 0 <= y_stored); @variable(n, 0 <= y_sell <= d_sell)
        @variable(n, -d_save <= y_save <= d_save); @variable(n, 0 <= x_buy <= d_buy)
        for s in (:y_stored, :y_sell, :y_save, :x_buy); role[n[s]] = (s, t); end
        c = @constraint(n, n[:y_save] + n[:y_sell] - zeta * n[:x_buy] == 0); role[c] = (:conversion, t)
    end
    c = @constraint(op[1], op[1][:y_stored] == y_bar); role[c] = (:initial, 1)
    for t in 1:T-1
        c = @linkconstraint(ops, op[t+1][:y_stored] - op[t][:y_stored] == op[t+1][:y_save]); role[c] = (:balance, t + 1)
    end
    for t in 1:T
        c = @linkconstraint(graph, op[t][:y_stored] <= pn[:storage_size]); role[c] = (:capacity, t)
    end
    graph[:size_var] = pn[:storage_size]
    @objective(graph, Min, alpha * pn[:storage_size] +
                           sum(beta[t] * op[t][:x_buy] - gamma[t] * op[t][:y_sell] for t in 1:T))
    return graph, op, role
end

function solve!(g)
    set_optimizer(g, OPT); optimize!(g)
    return objective_value(g)
end

g, op, role = storage_graph()
exact = solve!(g)
exact_sol = Dict("stored" => [value(g, n[:y_stored]) for n in op], "sell" => [value(g, n[:y_sell]) for n in op],
                 "buy" => [value(g, n[:x_buy]) for n in op], "size" => value(g, g[:size_var]),
                 "gamma" => [5.0 for _ in 1:20], "rows" => 60, "vars" => 81)
exact_sol["gamma"][8:10] .= 20; exact_sol["gamma"][16:20] .= 50
println("exact cost = $exact  (profit $(-exact))")

out = []
for L in [1, 2, 4, 5, 10, 20]
    local g, op, role
    g, op, role = storage_graph()
    blk(t) = (t - 1) ÷ L + 1
    opnode = IdDict(n => t for (t, n) in enumerate(op))
    # merge each block's buy, sell and save; keep stored levels; sum each block's rows
    node_group(n) = haskey(opnode, n) ? (:block, blk(opnode[n])) : n
    var_group(v) = (r = get(role, v, nothing);
                    r !== nothing && r[1] in (:x_buy, :y_sell, :y_save) && !(r[1] == :y_save && r[2] == 1) ?
                    (r[1], blk(r[2])) : v)
    con_group(c) = (r = get(role, c, nothing);
                    r !== nothing && r[1] in (:conversion, :balance) ? (r[1], blk(r[2])) : c)
    cg, info = coarsen(g; node_group, var_group, con_group)
    lb = solve!(cg)
    # coarse solution: per-block totals of buy/sell/save, per-period stored levels, storage size
    xv(k) = haskey(info.xhat, k) ? value(cg, info.xhat[k]) : 0.0
    nb = cld(length(op), L)
    sol = Dict(
        "buy"  => [xv((:x_buy, b)) for b in 1:nb],
        "sell" => [xv((:y_sell, b)) for b in 1:nb],
        "stored" => [xv(op[t][:y_stored]) for t in eachindex(op)],
        "size" => xv(g[:size_var]),
        "rows" => info.report.rows_after, "nodes" => info.report.nodes_after, "links" => info.report.links_after)
    println("block length L=$L: lower bound on cost = $lb  (profit ≤ $(-lb))  ", info.report)
    push!(out, Dict("L" => L, "lb" => lb, "vars" => info.report.vars_after, "rows" => info.report.rows_after, "sol" => sol))
end

# An invalid grouping is rejected: merging stored levels inside a block would
# need equal coefficients in the summed balance rows, which they do not have.
g, op, role = storage_graph()
bad = try
    coarsen(g; var_group = v -> (r = get(role, v, nothing); r !== nothing && r[1] == :y_stored ? (:y_stored, (r[2] - 1) ÷ 4) : v),
               con_group = c -> (r = get(role, c, nothing); r !== nothing && r[1] == :balance ? (:balance, (r[2] - 1) ÷ 4) : c))
    "accepted"
catch e
    sprint(showerror, e)
end
println("invalid grouping: ", bad)

open(joinpath(@__DIR__, "storage_coarsen.json"), "w") do io
    JSON.print(io, Dict("exact" => exact, "exact_sol" => exact_sol, "runs" => out, "invalid_message" => bad))
end
