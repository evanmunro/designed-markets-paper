# Every call to R: generalized random forests from the grf package (Tables 1-4, Figures 1-2).
using RCall, Random, DataFrames

seeded!(seed::Int) = (Random.seed!(seed); R"set.seed($seed)")

# predictions at Xpred, or out-of-bag predictions; the forest's seed is drawn from R's random stream
function grf_regression(Y, X::DataFrame, Xpred::Union{DataFrame, Nothing}=nothing; trees::Int)
    Yr = Float64.(Y)
    R"rf = grf::regression_forest(data.frame($X), as.numeric($Yr), num.trees=$trees, sample.fraction = 0.5)"
    Xpred === nothing && return rcopy(R"predict(rf)$predictions")
    return rcopy(R"predict(rf, data.frame($Xpred))$predictions")
end

# AIPW average treatment effect from a causal forest (auction DR-ATE); the forest's seed is drawn from R's random stream.
function grf_ate(Y, W, X::DataFrame; trees::Int)
    ate = rcopy(R"""
        tau.forest <- grf::causal_forest(data.frame($X), as.numeric($Y), as.numeric($W), mtry=4, num.trees=$trees)
        resultL <- grf::average_treatment_effect(tau.forest, method="AIPW")
        c(resultL[1], resultL[2])
    """)
    return ate[1]
end

# causal forest of Y on W and the covariate matrix X with an explicit seed, kept in R as cf (Chile)
function grf_causal_forest(X, Y, W; trees::Int, seed::Int)
    Xm = Matrix{Float64}(X)
    R"cf <- grf::causal_forest($Xm, as.numeric($Y), as.numeric($W), num.trees=$trees, num.threads=6, seed=$seed)"
end

# AIPW average treatment effect on the subgroup G with its standard error and per-unit doubly robust scores (Chile DR-ATE)
function grf_aipw(Y::Vector{Float64}, W, X::DataFrame, G::AbstractVector{Bool}; trees::Int=500, seed::Int)
    grf_causal_forest(X, Y, W; trees=trees, seed=seed)
    Gb = collect(G)
    r = rcopy(R"""
        est <- grf::average_treatment_effect(cf, subset=as.logical($Gb))
        list(est=unname(est[1]), se=unname(est[2]), scores=as.numeric(grf::get_scores(cf, subset=as.logical($Gb))))
    """)
    return (est=Float64(first(r[:est])), se=Float64(first(r[:se])), scores=Vector{Float64}(vec(r[:scores])))
end

# conditional average treatment effect at Xpred from a causal forest (Chile direct-effect rule)
function grf_cate(X, Y, W, Xpred; trees::Int=500, seed::Int)
    grf_causal_forest(X, Y, W; trees=trees, seed=seed)
    Xp = Matrix{Float64}(Xpred)
    return Vector{Float64}(rcopy(R"predict(cf, $Xp)$predictions"))
end
