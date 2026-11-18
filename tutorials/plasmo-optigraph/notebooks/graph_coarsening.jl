# Generic graph coarsening for linear OptiGraphs (LP / MILP).
#
#   cg, info = coarsen(g; node_group, var_group, con_group)
#
# Builds a RELAXATION of `g` by aggregation, so the optimal value of `cg` bounds
# the optimal value of `g` (an upper bound for Max, a lower bound for Min):
#
#   * con_group(c): constraints with the same key are ADDED together
#     (row aggregation; always a relaxation; ≥ rows are flipped to ≤ first,
#      and a group that mixes == with ≤ becomes ≤).
#   * var_group(v): variables with the same key are MERGED into one variable
#     equal to their sum (column aggregation). This is exact on every row where
#     all members have the same coefficient, which is checked; bounds add up,
#     integrality is kept if every member is integer, and the objective uses
#     the most favorable member coefficient (requires members ≥ 0 when the
#     coefficients differ).
#   * node_group(n): coarse optinode that receives the variables of node n.
#     Rows touching one coarse node become node constraints, others link
#     constraints, so the result is again an OptiGraph.
#
# Variable groups left in no row after aggregation are eliminated at their best
# bound value. Any grouping that would not give a relaxation raises an error
# naming the offending row and group.

module GraphCoarsening

using Plasmo, JuMP
const MOI = JuMP.MOI

export coarsen

const AffF = GenericAffExpr{Float64,NodeVariableRef}

struct Row
    terms::Dict{NodeVariableRef,Float64}
    eq::Bool          # true: == rhs ; false: <= rhs
    rhs::Float64
end

"Collect every affine constraint of `g` (node and link) as normalized rows."
function extract_rows(g::OptiGraph)
    rows = Pair{Any,Row}[]
    for (F, S) in list_of_constraint_types(g)
        F == AffF || continue
        S <: Union{MOI.EqualTo{Float64},MOI.LessThan{Float64},MOI.GreaterThan{Float64}} ||
            error("coarsen: constraint set $S is not supported")
        # Loop over elements: Plasmo's all_constraints(graph, F, S) splats one
        # array per element into vcat, which overflows the stack on large graphs.
        cons = Any[]
        for e in Plasmo.all_elements(g)
            append!(cons, all_constraints(e, F, S))
        end
        for c in cons
            co = constraint_object(c)
            t = Dict{NodeVariableRef,Float64}()
            for (v, a) in co.func.terms
                t[v] = get(t, v, 0.0) + a
            end
            rhs = MOI.constant(co.set) - co.func.constant
            if S == MOI.GreaterThan{Float64}           # a ≥ b  ->  -a ≤ -b
                foreach(k -> t[k] = -t[k], collect(keys(t)))
                rhs = -rhs
            end
            push!(rows, c => Row(t, S == MOI.EqualTo{Float64}, rhs))
        end
    end
    return rows
end

bounds(v) = (is_fixed(v) ? fix_value(v) : has_lower_bound(v) ? lower_bound(v) : -Inf,
             is_fixed(v) ? fix_value(v) : has_upper_bound(v) ? upper_bound(v) : Inf)
isint(v) = is_integer(v) || is_binary(v)
_label(k) = k isa JuMP.ConstraintRef ?
    "constraint `" * replace(string(k), r"g[0-9a-f]{8}-[0-9a-f-]{27}\." => "") * "`" : "row group " * repr(k)
_bounds01(v) = is_binary(v) ? (max(0.0, bounds(v)[1]), min(1.0, bounds(v)[2])) : bounds(v)

function coarsen(g::OptiGraph; node_group=identity, var_group=identity, con_group=identity, tol=1e-9)
    sense = objective_sense(g)
    sense in (MOI.MAX_SENSE, MOI.MIN_SENSE) || error("coarsen: graph needs a Min or Max objective")
    obj = objective_function(g)
    obj isa AffF || error("coarsen: only affine objectives are supported (got $(typeof(obj)))")
    better = sense == MOI.MAX_SENSE ? max : min

    # ---- variable groups ----
    vars = all_variables(g)
    vgroups = Dict{Any,Vector{NodeVariableRef}}()
    for v in vars
        push!(get!(vgroups, var_group(v), NodeVariableRef[]), v)
    end
    gof = Dict{NodeVariableRef,Any}()
    for (k, mem) in vgroups, v in mem
        gof[v] = k
    end
    cobj = Dict{NodeVariableRef,Float64}()
    for (v, a) in obj.terms
        cobj[v] = get(cobj, v, 0.0) + a
    end

    # ---- row groups (sum) ----
    rgroups = Dict{Any,Row}()
    order = Any[]
    for (c, r) in extract_rows(g)
        k = con_group(c)
        if haskey(rgroups, k)
            R = rgroups[k]
            for (v, a) in r.terms
                R.terms[v] = get(R.terms, v, 0.0) + a
            end
            rgroups[k] = Row(R.terms, R.eq && r.eq, R.rhs + r.rhs)
        else
            rgroups[k] = Row(copy(r.terms), r.eq, r.rhs); push!(order, k)
        end
    end

    # ---- rewrite each summed row on merged variables (exactness check) ----
    crow = Pair{Any,Tuple{Dict{Any,Float64},Bool,Float64}}[]
    used = Set{Any}()
    for k in order
        R = rgroups[k]
        coef = Dict{Any,Float64}()
        for gk in unique(gof[v] for v in keys(R.terms))
            mem = vgroups[gk]
            a = [get(R.terms, v, 0.0) for v in mem]
            maximum(a) - minimum(a) <= tol * max(1.0, maximum(abs, a)) ||
                error("coarsen: $(_label(k)) uses the variables of group $(repr(gk)) " *
                      "with different coefficients $(unique(round.(a, digits=6))); merging them would not be a relaxation")
            abs(a[1]) > tol && (coef[gk] = a[1]; push!(used, gk))
        end
        if isempty(coef)
            (R.eq ? abs(R.rhs) > 1e-7 : R.rhs < -1e-7) &&
                @warn "coarsen: aggregated $(_label(k)) is infeasible, so the original problem is infeasible"
            continue
        end
        push!(crow, k => (coef, R.eq, R.rhs))
    end

    # ---- merged variables: bounds, integrality, objective coefficient ----
    info_vars = Dict{Any,NamedTuple}()
    constant = obj.constant
    for (gk, mem) in vgroups
        lbs = [_bounds01(v)[1] for v in mem]; ubs = [_bounds01(v)[2] for v in mem]
        cs = [get(cobj, v, 0.0) for v in mem]
        if length(mem) > 1 && maximum(cs) - minimum(cs) > tol
            minimum(lbs) >= 0 ||
                error("coarsen: group $(repr(gk)) has different objective coefficients, so its members must be ≥ 0")
        end
        c = reduce(better, cs)
        lb, ub = sum(lbs), sum(ubs)
        if !(gk in used)                     # appears in no row: fix at its best bound
            val = c == 0 ? 0.0 : (better(c * lb, c * ub))
            isfinite(val) || error("coarsen: eliminated group $(repr(gk)) is unbounded in the objective")
            constant += val
            continue
        end
        nodes = unique(node_group(get_node(v)) for v in mem)
        length(nodes) == 1 || error("coarsen: members of group $(repr(gk)) map to different coarse nodes $nodes")
        info_vars[gk] = (lb=lb, ub=ub, int=all(isint, mem), c=c, node=nodes[1], n=length(mem))
    end

    # ---- build the coarse OptiGraph ----
    cg = OptiGraph()
    cnode = Dict{Any,Any}()
    xhat = Dict{Any,NodeVariableRef}()
    for (gk, d) in info_vars
        nd = get!(() -> add_node(cg), cnode, d.node)
        x = @variable(nd, base_name = "x", integer = d.int)
        isfinite(d.lb) && set_lower_bound(x, d.lb)
        isfinite(d.ub) && set_upper_bound(x, d.ub)
        xhat[gk] = x
    end
    nlink = 0
    for (k, (coef, eq, rhs)) in crow
        ex = zero(AffF)
        for (gk, a) in coef
            add_to_expression!(ex, a, xhat[gk])
        end
        touched = unique(info_vars[gk].node for gk in keys(coef))
        if length(touched) == 1
            nd = cnode[touched[1]]
            eq ? @constraint(nd, ex == rhs) : @constraint(nd, ex <= rhs)
        else
            eq ? @linkconstraint(cg, ex == rhs) : @linkconstraint(cg, ex <= rhs)
            nlink += 1
        end
    end
    oex = zero(AffF)
    for (gk, d) in info_vars
        d.c != 0 && add_to_expression!(oex, d.c, xhat[gk])
    end
    @objective(cg, sense, oex + constant)

    report = (vars_before=length(vars), vars_after=length(xhat), rows_before=sum(1 for _ in extract_rows(g)),
              rows_after=length(crow), nodes_before=num_nodes(g), nodes_after=num_nodes(cg),
              links_after=nlink, eliminated=length(vgroups) - length(xhat), constant=constant)
    return cg, (xhat=xhat, report=report)
end

end # module
