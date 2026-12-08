struct Instance
    nhub::Int
    nhour::Int
    e::Array{Float64,3}
    cT::Float64
    fmax::Float64
    lam_hat::Vector{Float64}
    P::Matrix{Float64}
    delta::Float64
    c_s::Vector{Float64}
    G::Float64
    W::Vector{Float64}
    pi::Float64
    chat::Array{Float64,3}
end

directions() = Base.OneTo(2)
hubs(inst) = Base.OneTo(inst.nhub)
hours(inst) = Base.OneTo(inst.nhour)
levels(inst) = axes(inst.P, 2)
edges(inst) = [(i, j) for i in hubs(inst) for j in hubs(inst) if i != j]
sgn(d) = d == 1 ? 1.0 : -1.0
net(inst, i, t) = inst.e[1, i, t] - inst.e[2, i, t]
bid_bound(inst, d, t) = sum(max(sgn(d) * net(inst, i, t), 0.0) for i in hubs(inst))
slack_bound(inst, i, t) = inst.e[1, i, t] + inst.e[2, i, t]
mult_bound(inst, t) = 2 * inst.c_s[t] + inst.cT
offset(inst, l) = inst.P[1, l] - inst.lam_hat[1]

function allowed(inst, d, l)
    if d == 1
        return offset(inst, l) >= -1e-9 && offset(inst, l) + inst.delta <= offset(inst, size(inst.P, 2)) + 1e-9
    end
    return offset(inst, l) <= 1e-9 && offset(inst, l) - inst.delta >= offset(inst, 1) - 1e-9
end

function realtime_price(P, delta, d, l)
    if d == 1
        return min(P[l] + delta, P[end])
    end
    return max(P[l] - delta, P[1])
end

realtime_price(inst::Instance, d, l, t) = realtime_price(view(inst.P, t, :), inst.delta, d, l)

function believed_prices(days, P, delta, c_s)
    nhour, nlevel = size(P)
    chat = zeros(2, nhour, nlevel)
    for t in 1:nhour, l in 1:nlevel
        c_buy = realtime_price(view(P, t, :), delta, 1, l)
        c_sell = realtime_price(view(P, t, :), delta, 2, l)
        q_buy = mean(days[:, t] .<= c_buy + 1e-9)
        q_sell = mean(days[:, t] .>= c_sell - 1e-9)
        chat[1, t, l] = q_buy * c_buy + (1 - q_buy) * c_s[t]
        chat[2, t, l] = q_sell * c_sell - (1 - q_sell) * c_s[t]
    end
    return chat
end

function read_hubs(path)
    table = readdlm(path, ',', Float64; skipstart = 1)
    nhour = size(table, 1)
    nhub = (size(table, 2) - 1) ÷ 2
    e = zeros(2, nhub, nhour)
    for i in 1:nhub, t in 1:nhour
        e[1, i, t] = table[t, 2i]
        e[2, i, t] = table[t, 2i+1]
    end
    return e
end

hour_net(e) = [sum(e[1, :, t]) - sum(e[2, :, t]) for t in axes(e, 3)]

function daily_targets(e, share)
    net = hour_net(e)
    need = [sum(max.(net, 0.0)), sum(max.(-net, 0.0))]
    cents = round.(Int, 100 .* need)
    return round.(Int, share .* cents, RoundNearestTiesUp) ./ 100
end

function read_prices(path)
    table = readdlm(path, ',', Any; skipstart = 1)
    by_day = Dict{Date,Dict{Int,Float64}}()
    for r in axes(table, 1)
        get!(by_day, Date(string(table[r, 1])), Dict{Int,Float64}())[Int(table[r, 2])] = Float64(table[r, 3])
    end
    complete = sort([day for (day, h) in by_day if sort(collect(keys(h))) == collect(1:24)])
    return permutedims(hcat([[by_day[day][t] for t in 1:24] for day in complete]...))
end

function instance(e, lam_hat, days; Delta = 20.0, delta = 10.0, cT = 2.0, fmax = 100.0, G = 100.0, pi = 40.0, W_share = 0.5,
                  cs_gap = 40.0)
    offsets = sort(unique([-Delta, -(Delta - delta), 0.0, Delta - delta, Delta]))
    P = lam_hat .+ offsets'
    c_s = lam_hat .+ cs_gap
    chat = believed_prices(days, P, delta, c_s)
    W = daily_targets(e, W_share)
    return Instance(size(e, 2), size(e, 3), e, cT, fmax, lam_hat, P, delta, c_s, G, W, pi, chat)
end

function nord_case(; settings...)
    e = read_hubs(joinpath(DATA, "hubs.csv"))
    days = read_prices(joinpath(DATA, "prezzi_nord.csv"))
    lam_hat = vec(mean(days; dims = 1))
    return instance(e, lam_hat, days; settings...), days
end

function forecast_case(name; settings...)
    e = read_hubs(joinpath(DATA, "hubs.csv"))
    errors = readdlm(joinpath(DATA, name * "_test.csv"), ',', Float64)
    lam_hat = fill(120.0, size(errors, 2))
    days = lam_hat' .+ errors
    return instance(e, lam_hat, days; settings...), days
end
