include("../src/setup.jl")

J = 10
SIZES = [1, 2, 3, 4, 5, 10, 20]

inst, days = nord_case(delta = 10.0, pi = 40)
ev = solve_saa(inst, mean(days; dims = 1); gap = 1e-4)
ev_profit = profits(inst, ev.first, days)
eev = mean(ev_profit)

rng = MersenneTwister(SEED)
runs = []
for N in SIZES, j in 1:J
    sample = rand(rng, axes(days, 1), N)
    sol = solve_saa(inst, days[sample, :]; gap = 1e-4)
    push!(runs, (N = N, j = j, bound = sol.bound, saa_value = sol.value, ev_in_sample = mean(ev_profit[sample]),
                 true_value = mean(profits(inst, sol.first, days)), quota = sum(sol.first.x1), time = sol.time,
                 status = string(sol.status)))
    @printf("N = %d, j = %d: bound %.2f, value on all days %.2f\n", N, j, runs[end].bound, runs[end].true_value)
end
save_table("saa_runs", runs)

table = []
for N in SIZES
    r = [x for x in runs if x.N == N]
    t = quantile(TDist(J - 1), 0.975) / sqrt(J)
    gaps = [x.bound - x.ev_in_sample for x in r]
    values = [x.true_value for x in r]
    push!(table, (N = N, eev = eev, upper = eev + mean(gaps), upper_hw = t * std(gaps), value = mean(values),
                  value_hw = t * std(values), best = maximum(values)))
end
save_table("saa", table)
