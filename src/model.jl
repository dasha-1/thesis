function new_model()
    model = Model(CPLEX.Optimizer)
    set_silent(model)
    set_attribute(model, "CPX_PARAM_TILIM", 3600)
    set_attribute(model, "CPX_PARAM_EPRHS", 1e-9)
    set_attribute(model, "CPX_PARAM_EPOPT", 1e-9)
    set_attribute(model, "CPX_PARAM_EPINT", 1e-9)
    set_attribute(model, "CPX_PARAM_EPGAP", 1e-9)
    set_attribute(model, "CPX_PARAM_EPAGAP", 1e-9)
    set_attribute(model, "CPX_PARAM_NUMERICALEMPHASIS", 1)
    return model
end

struct FirstStage
    level::Array{Int,3}
    Q::Array{Float64,3}
    x1::Array{Float64,3}
    xb::Array{Float64,3}
end

flow_in(f, E, i) = sum(f[a] for a in eachindex(E) if E[a][2] == i)
flow_out(f, E, i) = sum(f[a] for a in eachindex(E) if E[a][1] == i)

function complementarity!(model, a, U, b, M)
    on = @variable(model, binary = true)
    @constraint(model, a <= U * (1 - on))
    @constraint(model, b <= M * on)
end

function level_product!(model, y, z, x, U)
    @constraint(model, [l in eachindex(y)], y[l] <= U * z[l])
    @constraint(model, sum(y) == x)
end

function add_grid!(model, inst, K, quotas)
    D, H, T, L = directions(), hubs(inst), hours(inst), levels(inst)
    @variable(model, z[D, H, T, L], Bin)
    @variable(model, 0 <= Q[d in D, i in H, t in T] <= inst.e[d, i, t])
    @variable(model, u[D, H, T, K], Bin)
    for d in D, i in H, t in T
        @constraint(model, sum(z[d, i, t, :]) == 1)
        for l in L
            if !allowed(inst, d, l)
                fix(z[d, i, t, l], 0.0; force = true)
            end
        end
    end
    for i in H, j in H, t in T
        @constraint(model, sum(l * z[1, j, t, l] for l in L) >= sum(l * z[2, i, t, l] for l in L) + 1)
    end
    for d in D, t in T
        @constraint(model, sum(Q[d, i, t] for i in H) <= inst.G)
    end
    if !quotas
        fix.(Q, 0.0; force = true)
    end
end

function add_dayahead_hubs!(model, inst)
    D, H, T, L, E = directions(), hubs(inst), hours(inst), levels(inst), edges(inst)
    A = eachindex(E)
    z, Q = model[:z], model[:Q]
    @variable(model, 0 <= x1[d in D, i in H, t in T] <= inst.e[d, i, t])
    @variable(model, 0 <= xb[d in D, i in H, t in T] <= bid_bound(inst, d, t))
    @variable(model, 0 <= f1[A, T] <= inst.fmax)
    @variable(model, -inst.c_s[t] <= nu1[H, t in T] <= inst.c_s[t])
    @variable(model, 0 <= rho_x1[D, H, t in T] <= mult_bound(inst, t))
    @variable(model, 0 <= rho_b[D, H, t in T] <= mult_bound(inst, t))
    @variable(model, 0 <= mu_q[D, H, t in T] <= mult_bound(inst, t))
    @variable(model, 0 <= rho_f1[A, t in T] <= mult_bound(inst, t))
    @variable(model, 0 <= mu_f1[A, t in T] <= mult_bound(inst, t))
    @variable(model, 0 <= yq[d in D, i in H, t in T, L] <= inst.e[d, i, t])
    @variable(model, 0 <= yb[d in D, i in H, t in T, L] <= bid_bound(inst, d, t))
    for i in H, t in T
        @constraint(model, flow_in(f1[:, t], E, i) - flow_out(f1[:, t], E, i) +
                           x1[1, i, t] + xb[1, i, t] - x1[2, i, t] - xb[2, i, t] == net(inst, i, t))
        for d in D
            c1 = sum(inst.P[t, l] * z[d, i, t, l] for l in L)
            chat = sum(inst.chat[d, t, l] * z[d, i, t, l] for l in L)
            @constraint(model, x1[d, i, t] <= Q[d, i, t])
            @constraint(model, rho_x1[d, i, t] == sgn(d) * (c1 - nu1[i, t]) + mu_q[d, i, t])
            @constraint(model, rho_b[d, i, t] == sgn(d) * (chat - nu1[i, t]))
            complementarity!(model, x1[d, i, t], inst.e[d, i, t], rho_x1[d, i, t], mult_bound(inst, t))
            complementarity!(model, Q[d, i, t] - x1[d, i, t], inst.e[d, i, t], mu_q[d, i, t], mult_bound(inst, t))
            complementarity!(model, xb[d, i, t], bid_bound(inst, d, t), rho_b[d, i, t], mult_bound(inst, t))
            level_product!(model, yq[d, i, t, :], z[d, i, t, :], x1[d, i, t], inst.e[d, i, t])
            level_product!(model, yb[d, i, t, :], z[d, i, t, :], xb[d, i, t], bid_bound(inst, d, t))
        end
    end
    for a in A, t in T
        i, j = E[a]
        @constraint(model, rho_f1[a, t] == inst.cT + nu1[i, t] - nu1[j, t] + mu_f1[a, t])
        complementarity!(model, f1[a, t], inst.fmax, rho_f1[a, t], mult_bound(inst, t))
        complementarity!(model, inst.fmax - f1[a, t], inst.fmax, mu_f1[a, t], mult_bound(inst, t))
    end
    for t in T
        @constraint(model, sum(x1[1, i, t] + xb[1, i, t] for i in H) <= bid_bound(inst, 1, t))
        hub_cost = sum(inst.cT * f1[a, t] for a in A) +
                   sum(sgn(d) * (inst.P[t, l] * yq[d, i, t, l] + inst.chat[d, t, l] * yb[d, i, t, l]) for d in D, i in H, l in L)
        dual_value = sum(nu1[i, t] * net(inst, i, t) for i in H) - sum(inst.fmax * mu_f1[a, t] for a in A)
        @constraint(model, hub_cost <= dual_value)
    end
end

function add_realtime_hubs!(model, inst, K)
    D, H, T, L, E = directions(), hubs(inst), hours(inst), levels(inst), edges(inst)
    A = eachindex(E)
    z, u, x1, xb = model[:z], model[:u], model[:x1], model[:xb]
    @variable(model, 0 <= x2[d in D, i in H, t in T, K] <= bid_bound(inst, d, t))
    @variable(model, 0 <= acc[d in D, i in H, t in T, K] <= bid_bound(inst, d, t))
    @variable(model, 0 <= s[D, i in H, t in T, K] <= slack_bound(inst, i, t))
    @variable(model, 0 <= f2[A, T, K] <= inst.fmax)
    @variable(model, -inst.c_s[t] <= nu2[H, t in T, K] <= inst.c_s[t])
    @variable(model, 0 <= rho_x2[D, H, t in T, K] <= mult_bound(inst, t))
    @variable(model, 0 <= mu_acc[D, H, t in T, K] <= mult_bound(inst, t))
    @variable(model, 0 <= rho_s[D, H, t in T, K] <= mult_bound(inst, t))
    @variable(model, 0 <= rho_f2[A, t in T, K] <= mult_bound(inst, t))
    @variable(model, 0 <= mu_f2[A, t in T, K] <= mult_bound(inst, t))
    @variable(model, 0 <= y2[d in D, i in H, t in T, L, K] <= bid_bound(inst, d, t))
    for k in K, i in H, t in T
        @constraint(model, flow_in(f2[:, t, k], E, i) - flow_out(f2[:, t, k], E, i) +
                           x2[1, i, t, k] + s[1, i, t, k] - x2[2, i, t, k] - s[2, i, t, k] +
                           x1[1, i, t] - x1[2, i, t] == net(inst, i, t))
        for d in D
            U = bid_bound(inst, d, t)
            c2 = sum(realtime_price(inst, d, l, t) * z[d, i, t, l] for l in L)
            @constraint(model, acc[d, i, t, k] <= U * u[d, i, t, k])
            @constraint(model, acc[d, i, t, k] <= xb[d, i, t])
            @constraint(model, acc[d, i, t, k] >= xb[d, i, t] - U * (1 - u[d, i, t, k]))
            @constraint(model, x2[d, i, t, k] <= acc[d, i, t, k])
            @constraint(model, rho_x2[d, i, t, k] == sgn(d) * (c2 - nu2[i, t, k]) + mu_acc[d, i, t, k])
            @constraint(model, rho_s[d, i, t, k] == inst.c_s[t] - sgn(d) * nu2[i, t, k])
            complementarity!(model, x2[d, i, t, k], U, rho_x2[d, i, t, k], mult_bound(inst, t))
            complementarity!(model, acc[d, i, t, k] - x2[d, i, t, k], U, mu_acc[d, i, t, k], mult_bound(inst, t))
            complementarity!(model, s[d, i, t, k], slack_bound(inst, i, t), rho_s[d, i, t, k], mult_bound(inst, t))
            level_product!(model, y2[d, i, t, :, k], z[d, i, t, :], x2[d, i, t, k], U)
        end
    end
    for k in K, a in A, t in T
        i, j = E[a]
        @constraint(model, rho_f2[a, t, k] == inst.cT + nu2[i, t, k] - nu2[j, t, k] + mu_f2[a, t, k])
        complementarity!(model, f2[a, t, k], inst.fmax, rho_f2[a, t, k], mult_bound(inst, t))
        complementarity!(model, inst.fmax - f2[a, t, k], inst.fmax, mu_f2[a, t, k], mult_bound(inst, t))
    end
    for k in K, d in D, t in T
        @constraint(model, sum(x1[d, i, t] + x2[d, i, t, k] for i in H) <= inst.G)
    end
end

function add_objective!(model, inst, lam, beta, alpha)
    D, H, T, L = directions(), hubs(inst), hours(inst), levels(inst)
    K = axes(lam, 1)
    n = length(K)
    x1, x2, yq, y2 = model[:x1], model[:x2], model[:yq], model[:y2]
    @variable(model, w[D, K] >= 0)
    for d in D, k in K
        @constraint(model, sum(x1[d, i, t] + x2[d, i, t, k] for i in H, t in T) + w[d, k] >= inst.W[d])
    end
    dayahead = @expression(model, sum(sgn(d) * (inst.P[t, l] * yq[d, i, t, l]) for d in D, i in H, t in T, l in L) -
                                  sum(sgn(d) * inst.lam_hat[t] * x1[d, i, t] for d in D, i in H, t in T))
    @expression(model, profit[k in K], dayahead +
        sum(sgn(d) * realtime_price(inst, d, l, t) * y2[d, i, t, l, k] for d in D, i in H, t in T, l in L) -
        sum(sgn(d) * lam[k, t] * x2[d, i, t, k] for d in D, i in H, t in T) -
        inst.pi * (w[1, k] + w[2, k]))
    expected = sum(profit) / n
    if beta == 0
        @objective(model, Max, expected)
        return
    end
    @variable(model, eta)
    @variable(model, v[K] >= 0)
    @constraint(model, [k in K], v[k] >= eta - profit[k])
    @objective(model, Max, (1 - beta) * expected + beta * (eta - sum(v) / (n * (1 - alpha))))
end

function build_model(inst, lam; beta = 0.0, alpha = 0.9, quotas = true)
    model = new_model()
    K = axes(lam, 1)
    add_grid!(model, inst, K, quotas)
    add_dayahead_hubs!(model, inst)
    add_realtime_hubs!(model, inst, K)
    add_objective!(model, inst, lam, beta, alpha)
    return model
end

clean(v, ub) = v < 1e-9 ? 0.0 : min(v, ub)

function first_stage(model, inst)
    D, H, T = directions(), hubs(inst), hours(inst)
    z, Q, x1, xb = value.(model[:z]), value.(model[:Q]), value.(model[:x1]), value.(model[:xb])
    level = [argmax(z[d, i, t, :]) for d in D, i in H, t in T]
    Qv = [clean(Q[d, i, t], inst.e[d, i, t]) for d in D, i in H, t in T]
    x1v = [clean(x1[d, i, t], inst.e[d, i, t]) for d in D, i in H, t in T]
    xbv = [clean(xb[d, i, t], bid_bound(inst, d, t)) for d in D, i in H, t in T]
    return FirstStage(level, Qv, x1v, xbv)
end

function solve_saa(inst, lam; beta = 0.0, alpha = 0.9, quotas = true, fixed_quotas = nothing, start = nothing, gap = 1e-9)
    started = time()
    model = build_model(inst, lam; beta, alpha, quotas)
    D, H, T = directions(), hubs(inst), hours(inst)
    function fix_first!(level, Q)
        a = [@constraint(model, model[:z][d, i, t, level[d, i, t]] == 1) for d in D, i in H, t in T]
        b = [@constraint(model, model[:Q][d, i, t] == Q[d, i, t]) for d in D, i in H, t in T]
        return vcat(vec(a), vec(b))
    end
    set_attribute(model, MOI.RelativeGapTolerance(), gap)
    if fixed_quotas !== nothing
        best = [(d == 1 ? maximum : minimum)(l for l in levels(inst) if allowed(inst, d, l)) for d in D, i in H, t in T]
        fix_first!(best, fixed_quotas)
    end
    if start !== nothing
        fixed = fix_first!(start.level, start.Q)
        optimize!(model)
        x = has_values(model) ? value.(all_variables(model)) : nothing
        delete(model, fixed)
        x === nothing || set_start_value.(all_variables(model), x)
    end
    optimize!(model)
    return (value = objective_value(model), bound = objective_bound(model), first = first_stage(model, inst),
            time = time() - started, status = termination_status(model))
end
