const SEED = 228
const GAP = 1e-3

function save_table(name, rows)
    mkpath(RESULTS)
    names = collect(keys(rows[1]))
    writedlm(joinpath(RESULTS, name * ".csv"), vcat(permutedims(string.(names)), [r[n] for r in rows, n in names]), ',')
end

function run_point(name, inst, days; beta, alpha, N, J = 4, share_starts = false)
    rows = []
    profit = []
    function add!(decision, quotas, j, sol)
        p = profits(inst, sol.first, days)
        c = cvar(p, alpha)
        push!(rows, (decision = decision, quotas = quotas, j = j, quota = sum(sol.first.x1), mean = mean(p), cvar = c,
                     worst = minimum(p), value = (1 - beta) * mean(p) + beta * c, saa_value = sol.value,
                     bound = sol.bound, status = string(sol.status), time = sol.time))
        push!(profit, p)
        @printf("%s %s: quotas %.1f, mean %.2f, CVaR %.2f, %s\n", name, decision, sum(sol.first.x1), mean(p), c, sol.status)
    end

    lam = mean(days; dims = 1)
    ev_without = solve_saa(inst, lam; quotas = false, gap = GAP)
    ev = solve_saa(inst, lam; start = ev_without.first, gap = GAP)
    full = solve_saa(inst, lam; fixed_quotas = inst.e).first
    whole = solve_saa(inst, lam; fixed_quotas = full.x1)
    add!("ev_without", false, 0, ev_without)
    add!("ev", true, 0, ev)
    add!("whole_volume", true, 0, whole)

    starts = [ev.first]
    if share_starts
        append!(starts, [solve_saa(inst, lam; fixed_quotas = s .* full.x1).first for s in [0.25, 0.5, 0.75]])
        push!(starts, whole.first)
    end
    rng = MersenneTwister(SEED)
    for j in 1:J
        sample = days[rand(rng, axes(days, 1), N), :]
        add!("saa$(j)_without", false, j, solve_saa(inst, sample; beta, alpha, quotas = false, start = ev_without.first, gap = GAP))
        values = [(1 - beta) * mean(p) + beta * cvar(p, alpha) for p in [profits(inst, x, sample) for x in starts]]
        add!("saa$j", true, j, solve_saa(inst, sample; beta, alpha, start = starts[argmax(values)], gap = GAP))
    end

    save_table(name, rows)
    writedlm(joinpath(RESULTS, name * "_days.csv"), vcat(permutedims([r.decision for r in rows]), reduce(hcat, profit)), ',')
end
