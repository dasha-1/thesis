include("../src/setup.jl")

for beta in [0.0, 0.25, 0.5, 0.75, 1.0]
    penalties = beta == 0 ? [0, 5, 10, 15, 20, 30, 40, 120] : [0, 10, 20, 40, 120]
    for pi in penalties
        inst, days = nord_case(delta = 5.0, pi = pi)
        run_point("penalty_beta$(beta)_pi$(pi)", inst, days; beta = beta, alpha = 0.9, N = 20)
    end
end
