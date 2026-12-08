include("../src/setup.jl")

for N in [5, 10, 20, 30, 40], alpha in [0.5, 0.7, 0.8, 0.9]
    inst, days = nord_case(delta = 5.0, pi = 40)
    run_point("alpha$(alpha)_N$(N)", inst, days; beta = 1.0, alpha = alpha, N = N, share_starts = true)
end
