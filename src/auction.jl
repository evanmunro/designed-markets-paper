# Uniform-price auction simulation (Tables 1-2): bids are values, the top half of bidders win, the treatment multiplies
# values by 1.5, and the outcome is bidder surplus.
using Random, Distributions, Statistics, DataFrames, CSV, GLM, QuadGK, Roots, Printf

const AUCTION_NS = [500, 1000, 10000]
const AUCTION_P = 20
const AUCTION_TREES = 500

wins(V, p) = (V .> p)
surplus(V, p) = (V .> p) .* (V .- p)

struct Auction
    X::DataFrame
    V1::Vector{Float64}
    V0::Vector{Float64}
    V::Vector{Float64}
    W::Vector{Int}
end

# X ~ U(0, 1)^p, W ~ Bernoulli(Φ(X1 - 0.5X2 + 0.5X3)), control values V0 ~ F(μ(X)) and treated values 1.5 V0
function draw_auction(n, p, F)
    X = rand(Uniform(0, 1), (n, p))
    π = cdf.(Normal(0, 1), X[:, 1] - 0.5*X[:, 2] + 0.5*X[:, 3])
    μ = 0.8 .*X[:, 1] -0.3*X[:, 2] - 0.2*X[:, 3]
    W = [rand(Bernoulli(π[i]), 1)[1] for i in 1:n]
    V0 = [rand(F(μ[i])) for i in 1:n]
    V1 = V0.*1.5
    return Auction(DataFrame(X, :auto), V1, V0, W.*V1 .+ (1 .- W).*V0, W)
end
lognormal_values(μ) = LogNormal(μ, 0.3)
weibull_values(μ) = Weibull(2.0, exp(μ))

function finite_gte(a::Auction; capacity=0.5)
    pstar1 = quantile(a.V1, 1-capacity)
    pstar0 = quantile(a.V0, 1-capacity)
    return mean(surplus(a.V1, pstar1)) - mean(surplus(a.V0, pstar0))
end

# smallest cutoff p in [0, 10] at which the share f(p) of winners equals q
function clearing_price(f, q)
    pstar = 0.0
    if f(0) > q && f(10) < q
        pstar = find_zero(p -> ( (p < 0.0)*(-p) + (p==0.0) * max(f(p) - q, 0.0) + (p > 0.0)*(f(p) - q)), (0,10), Bisection())
    end
    return pstar
end

function auction_gte(z0, z1, y0, y1; capacity=0.5)
    p0 = clearing_price(p -> mean(z0(p)), capacity)
    p1 = clearing_price(p -> mean(z1(p)), capacity)
    return mean(y1(p1)) - mean(y0(p0))
end

function ols_predict(X::DataFrame, Y::Vector, Xpred::DataFrame)
    model = lm(hcat(Matrix(X), ones(length(Y))), Y)
    return GLM.predict(model, hcat(Matrix(Xpred), ones(size(Xpred)[1]))), std(residuals(model))
end

expected_surplus(F, p) = quadgk(v -> pdf(F, v)*(v > p)* (v - p), p, Inf)[1]
expected_surplus(F::Vector, p) = [expected_surplus(Fi, p) for Fi in F]

auction_dr_ate(V, X, W; capacity=0.5) = grf_ate(surplus(V, quantile(V, 1 - capacity)), W, X; trees=AUCTION_TREES)

function auction_sm_gte(V, X::DataFrame, W)
    Y = log.(V)
    μ̂1, σ̂1 = ols_predict(X[W .==1, :], Y[W .==1], X)
    μ̂0, σ̂0 = ols_predict(X[W .==0, :], Y[W .==0], X)
    F̂0 = [LogNormal(μ̂0[i], σ̂0) for i in 1:length(V)]
    F̂1 = [LogNormal(μ̂1[i], σ̂1) for i in 1:length(V)]
    return auction_gte(p -> 1 .- cdf.(F̂0, p), p -> 1 .- cdf.(F̂1, p), p -> expected_surplus(F̂0, p), p -> expected_surplus(F̂1, p))
end

auction_forest(Y, X, Xpred) = grf_regression(Y, X, Xpred; trees=AUCTION_TREES)

function auction_pilot_cutoffs(V, X, W, capacity)
    π = crossfit(auction_forest, W, X, 2)
    p̃0 = clearing_price(p -> mean((1 .- W) .* wins(V, p) ./ (1 .- π)), capacity)
    p̃1 = clearing_price(p -> mean(W .* wins(V, p) ./ π), capacity)
    return (p̃0, p̃1)
end

function auction_ldr_gte(V, X, W; capacity=0.5)
    n = length(W)
    π = zeros(n); μd0 = zeros(n); μd1 = zeros(n); μy0 = zeros(n); μy1 = zeros(n)
    for f in ldr_folds(n)
        p̃0, p̃1 = auction_pilot_cutoffs(V[f.pilot], X[f.pilot, :], W[f.pilot], capacity)
        π[f.ψ] .= auction_forest(W[f.e], X[f.e, :], X[f.ψ, :])
        i0 = (W .== 0) .&& f.μ; i1 = (W .== 1) .&& f.μ
        D0 = wins(V[i0], p̃0); D1 = wins(V[i1], p̃1)
        0 < mean(D0) < 1 && (μd0[f.ψ] .= auction_forest(D0, X[i0, :], X[f.ψ, :]))
        0 < mean(D1) < 1 && (μd1[f.ψ] .= auction_forest(D1, X[i1, :], X[f.ψ, :]))
        μy0[f.ψ] .= auction_forest(surplus(V[i0], p̃0), X[i0, :], X[f.ψ, :])
        μy1[f.ψ] .= auction_forest(surplus(V[i1], p̃1), X[i1, :], X[f.ψ, :])
    end
    z1(p) = μd1 .+ W .* (wins(V, p) .- μd1) ./ π
    z0(p) = μd0 .+ (1 .- W) .* (wins(V, p) .- μd0) ./ (1 .- π)
    y1(p) = μy1 .+ W.* (surplus(V, p) .- μy1)./ π
    y0(p) = μy0 .+ (1 .- W) .* (surplus(V, p) .- μy0) ./ (1 .- π)
    return auction_gte(z0, z1, y0, y1)
end

const AUCTION_ESTIMATORS = [("DR-ATE", auction_dr_ate), ("SM-GTE", auction_sm_gte), ("LDR-GTE", auction_ldr_gte)]
const AUCTION_DGPS = [("lognormal", lognormal_values, 0), ("weibull", weibull_values, 1)]
auction_seed(dgp_index, n, s) = 1_000_000 * dgp_index + n + s

function auction_simulation(S::Int; outdir="output")
    rows = DataFrame(dgp=String[], n=Int[], s=Int[], estimator=String[], estimate=Float64[], tau_bar=Float64[])
    for (dgp, F, index) in AUCTION_DGPS, n in AUCTION_NS
        t0 = time()
        for s in 1:S
            seeded!(auction_seed(index, n, s))
            a = draw_auction(n, AUCTION_P, F)
            τ̄ = finite_gte(a)
            for (name, estimator) in AUCTION_ESTIMATORS
                push!(rows, (dgp, n, s, name, estimator(a.V, a.X, a.W), τ̄))
            end
        end
        @printf("auction %s n = %d: %.1f s per replicate\n", dgp, n, (time() - t0) / S)
    end
    CSV.write(joinpath(outdir, "sim_auction_draws.csv"), rows)
    return rows
end
