struct Evaluator
    inst::Instance
    first::FirstStage
    dayahead::Float64
    need::Vector{Float64}
    tables::Vector{Matrix{Float64}}
end

function hour_table(inst, first, t)
    D, H, E = directions(), hubs(inst), edges(inst)
    bids = [(d, i) for d in D for i in H if first.xb[d, i, t] > 1e-7]
    c2 = [realtime_price(inst, d, first.level[d, i, t], t) for d in D, i in H]
    lp = new_model()
    @variable(lp, 0 <= f[eachindex(E)] <= inst.fmax)
    @variable(lp, 0 <= x[D, H] <= 0)
    @variable(lp, 0 <= s[D, i in H] <= slack_bound(inst, i, t))
    for i in H
        @constraint(lp, flow_in(f, E, i) - flow_out(f, E, i) + x[1, i] + s[1, i] - x[2, i] - s[2, i] ==
                        net(inst, i, t) - first.x1[1, i, t] + first.x1[2, i, t])
    end
    @objective(lp, Min, inst.cT * sum(f) + sum(sgn(d) * c2[d, i] * x[d, i] for d in D, i in H) + inst.c_s[t] * sum(s))
    rows = Vector{Vector{Float64}}()
    for pattern in 0:(2^length(bids)-1)
        accepted = digits(pattern; base = 2, pad = length(bids))
        for (b, (d, i)) in enumerate(bids)
            set_upper_bound(x[d, i], accepted[b] * first.xb[d, i, t])
        end
        optimize!(lp)
        x2 = value.(x)
        placed = [sum(x2[d, :]) for d in D]
        if any(sum(first.x1[d, :, t]) + placed[d] > inst.G + 1e-7 for d in D)
            continue
        end
        revenue = sum(sgn(d) * c2[d, i] * x2[d, i] for d in D, i in H)
        volume = sum(sgn(d) * x2[d, i] for d in D, i in H)
        push!(rows, [revenue, volume, placed[1], placed[2]])
    end
    return permutedims(hcat(rows...))
end

function Evaluator(inst::Instance, first::FirstStage)
    D, H, T = directions(), hubs(inst), hours(inst)
    dayahead = sum(sgn(d) * (inst.P[t, first.level[d, i, t]] - inst.lam_hat[t]) * first.x1[d, i, t] for d in D, i in H, t in T)
    need = [inst.W[d] - sum(first.x1[d, :, :]) for d in D]
    tables = [hour_table(inst, first, t) for t in T]
    return Evaluator(inst, first, dayahead, need, tables)
end

function best_choice(ev, prices)
    model = new_model()
    T = eachindex(ev.tables)
    pick = [@variable(model, [1:size(ev.tables[t], 1)], Bin) for t in T]
    @variable(model, w[directions()] >= 0)
    for t in T
        @constraint(model, sum(pick[t]) == 1)
    end
    for d in directions()
        @constraint(model, sum(ev.tables[t][a, 2+d] * pick[t][a] for t in T for a in eachindex(pick[t])) + w[d] >= ev.need[d])
    end
    margin = sum((ev.tables[t][a, 1] - prices[t] * ev.tables[t][a, 2]) * pick[t][a] for t in T for a in eachindex(pick[t]))
    @objective(model, Max, margin - ev.inst.pi * sum(w))
    optimize!(model)
    return objective_value(model)
end

function scenario_profit(ev, prices)
    total = 0.0
    placed = [0.0, 0.0]
    for t in eachindex(ev.tables)
        table = ev.tables[t]
        margin = table[:, 1] .- prices[t] .* table[:, 2]
        a = argmax(margin .+ 1e-9 .* (table[:, 3] .+ table[:, 4]))
        total += margin[a]
        placed .+= table[a, 3:4]
    end
    if placed[1] >= ev.need[1] - 1e-9 && placed[2] >= ev.need[2] - 1e-9
        return ev.dayahead + total
    end
    return ev.dayahead + best_choice(ev, prices)
end

function profits(inst, first, days)
    ev = Evaluator(inst, first)
    return [scenario_profit(ev, days[k, :]) for k in axes(days, 1)]
end

function cvar(profit, alpha)
    p = sort(profit)
    n = length(p)
    best, below = -Inf, 0.0
    for j in 1:n
        best = max(best, p[j] - ((j - 1) * p[j] - below) / (n * (1 - alpha)))
        below += p[j]
    end
    return best
end
