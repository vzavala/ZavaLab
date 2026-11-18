# Sizes of two graph views of the same model: the variable–constraint bipartite graph and the OptiGraph.
#   julia --project=. run_bipartite_stats.jl national_plastic_data  -> bipartite_stats.json
include("plastic_model.jl")

out = Dict{String,Any}("levels" => [])
for K in [NC, 300, 30]
    A = aggregate(assign[K])
    g, reg, arc = build(A)
    nv = num_variables(g)
    ncons = 0; nnz_ = 0; nlink = 0; maxdeg = 0
    deg = Dict{Any,Int}()
    for e in Plasmo.all_elements(g)
        islink = !(e isa OptiNode)
        for (F, S) in [(AffExpr, MOI.EqualTo{Float64}), (AffExpr, MOI.LessThan{Float64}), (AffExpr, MOI.GreaterThan{Float64})]
            for c in all_constraints(e, F, S)
                ts = [v for (v, a) in constraint_object(c).func.terms if a != 0]
                ncons += 1; nnz_ += length(ts); islink && (nlink += 1)
                for v in ts; deg[v] = get(deg, v, 0) + 1; end
            end
        end
    end
    nodes = length(all_nodes(g)); edges = length(all_edges(g))
    r = Dict("K" => K, "variables" => nv, "constraints" => ncons, "nonzeros" => nnz_,
             "bipartite_vertices" => nv + ncons, "bipartite_edges" => nnz_,
             "optinodes" => nodes, "optiedges" => edges, "link_constraints" => nlink,
             "max_var_degree" => maximum(values(deg)), "mean_var_degree" => rd(sum(values(deg)) / length(deg), 3))
    println(r); flush(stdout)
    push!(out["levels"], r)
end
open(joinpath(@__DIR__, "bipartite_stats.json"), "w") do io; JSON.print(io, out); end
