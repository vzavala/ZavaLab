# Degeneracy and scale symmetry in the national plastic model, and two exact fixes.
#   julia --project=. run_symmetry.jl national_plastic_data <time_limit_s> <mip_gap> <K> <variant> [log]
#     variant: base | nodump | dominance | both          -> symmetry_<K>_<variant>.json (+ HiGHS log if "log")
#
# nodump    Recyclables (bid 0) can be bought and dumped (bid 0) at no cost: a zero-cost loop that makes the LP
#           massively degenerate. Fixing dem[recyclables] = 0 loses nothing (shipping before dumping only adds
#           cost). Dumping plastic bales is never optimal either: bales come only from MRFs, which cost money
#           to run, so producing bales to dump them is dominated. Fix dem[bales] = 0.
# dominance A large plant is always cheaper than the same capacity built from small plants of the same technology
#           (capacity ratio r_t = size_large / size_small, an integer, and cost_large < r_t * cost_small).
#           So an optimal plan never needs r_t or more small plants in a region unless every site there already
#           has a large plant. Exact encoding with one binary y per region and technology:
#              z_small <= (r_t - 1) + Ns * y,   z_large >= Ns * y.
include("plastic_model.jl")
const TL = COUNTY_TL
const K = parse(Int, ARGS[4]); const VARIANT = ARGS[5]; const LOG = length(ARGS) >= 6 && ARGS[6] == "log"

ratio = [round(Int, tsize[t, 2] / tsize[t, 1]) for t in 1:NT]
for t in 1:NT
    @assert isapprox(tsize[t, 2], ratio[t] * tsize[t, 1]; rtol=1e-9) "scale ratio not integer for $(tname[t])"
    @assert tcost[t, 2] < ratio[t] * tcost[t, 1] "large plant not cheaper for $(tname[t])"
end
println("scale ratios: ", Dict(zip(tname, ratio)))

A = aggregate(assign[K])
g, reg, arcn = build(A)
nadd = 0
if VARIANT in ("nodump", "both")
    for r in 1:A.K, p in (1, 2)
        fix(reg[r][:dem][p], 0.0; force=true); global nadd += 1
    end
end
if VARIANT in ("dominance", "both")
    for r in 1:A.K, t in 1:NT
        A.Ns[r, t] > 0 || continue
        n = reg[r]
        y = @variable(n, binary = true)
        @constraint(n, n[:z][t, 1] <= (ratio[t] - 1) + A.Ns[r, t] * y)
        @constraint(n, n[:z][t, 2] >= A.Ns[r, t] * y)
        global nadd += 1
    end
end
logfile = joinpath(@__DIR__, "symmetry_$(K)_$(VARIANT).highs.log")
set_optimizer(g, optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => LOG, "log_to_console" => false,
    "log_file" => LOG ? logfile : "", "time_limit" => TL, "mip_rel_gap" => GAP, "threads" => 1))
t = @elapsed optimize!(g)
obj = hasvals(g) ? objective_value(g) : NaN
bnd = try objective_bound(g) catch; obj end
nodes = try MOI.get(backend(g), MOI.NodeCount()) catch; -1 end
res = Dict("K" => K, "variant" => VARIANT, "time_s" => rd(t, 4), "status" => string(termination_status(g)),
           "welfare" => rd(obj, 8), "bound" => rd(bnd, 8), "gap" => rd((bnd - obj) / abs(bnd), 4),
           "vars" => num_variables(g), "added" => nadd, "nodes" => nodes, "mip_gap" => GAP, "time_limit_s" => TL)
println(res)
open(joinpath(@__DIR__, "symmetry_$(K)_$(VARIANT).json"), "w") do io; JSON.print(io, res); end
