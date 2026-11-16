# Empirical welfare maximization over logistic treatment rules π_β(x) = σ(β0 + β'x), shared by the simulation (Figure C)
# and the application (Figure 2).
using Optim, NearestNeighbors, LinearAlgebra, Statistics

# β0 = +Inf / -Inf gives exactly π ≡ 1 / π ≡ 0
function logistic_rule(β, X::AbstractMatrix)
    η = fill(Float64(β[1]), size(X, 1))
    for k in 2:length(β)
        η .+= β[k] .* X[:, k - 1]
    end
    return 1 ./ (1 .+ exp.(-η))
end
boxed(θ, bounds) = bounds .* tanh.(θ)
unboxed(β, bounds) = atanh.(clamp.(β ./ bounds, -0.999, 0.999))
corner_betas(p) = (vcat(Inf, zeros(p)), vcat(-Inf, zeros(p)))

function ewm_starts(n_random, rng; bounds)
    p = length(bounds) - 1
    starts = [zeros(p + 1), vcat(4.0, zeros(p)), vcat(-4.0, zeros(p))]
    for j in 1:p, b in (5.0, -5.0), t in (-1.0, 0.0, 1.0)
        β = zeros(p + 1); β[1] = -t * b; β[j + 1] = b
        push!(starts, β)
    end
    for _ in 1:n_random
        β = bounds .* (2 .* rand(rng, p + 1) .- 1)
        for k in 2:p + 1; rand(rng) < 0.3 && (β[k] = 0.0); end
        push!(starts, β)
    end
    return starts
end

# best rule among the starts, Nelder-Mead runs from the best n_nm distinct starts, and the two corners
function rule_search(f, X, starts; bounds, n_nm, nm_calls)
    best = (β=copy(starts[1]), value=-Inf)
    function g(β)
        v = f(logistic_rule(β, X))
        v > best.value && (best = (β=copy(β), value=v))
        return v
    end
    sv = [g(β) for β in starts]
    from = Vector{Float64}[]
    for i in sortperm(sv; rev=true)
        (any(isinf, starts[i]) || any(b -> norm(b .- starts[i]) < 1e-6, from)) && continue
        push!(from, starts[i]); length(from) == n_nm && break
    end
    for β0 in from
        Optim.optimize(θ -> -g(boxed(θ, bounds)), unboxed(β0, bounds), NelderMead(), Optim.Options(f_calls_limit=nm_calls, iterations=10nm_calls))
    end
    foreach(g, corner_betas(size(X, 2)))
    return (β=best.β, value=best.value)
end

# nuisances fitted once on the selection sample: the IPW weights and each unit's nearest neighbours in each arm
struct EWMCache
    m::Market
    ipw1::Vector{Float64}; ipw0::Vector{Float64}
    NN1::Matrix{Int32}; NN0::Matrix{Int32}
end

function loo_knn(Xt::Matrix{Float64}, pool::Vector{Int}, k::Int)
    n = size(Xt, 2); k = min(k, length(pool) - 1)
    idxs, _ = knn(KDTree(Xt[:, pool]), Xt, k + 1, true)
    NN = Matrix{Int32}(undef, k, n)
    for i in 1:n
        g = pool[idxs[i]]; j = findfirst(==(i), g)
        NN[:, i] = j === nothing ? g[1:k] : deleteat!(g, j)
    end
    return NN
end

function build_ewm_cache(m::Market; k_arm=nothing, propensity=nothing)
    n = length(m.applicants); W = m.W; Xt = permutedims(Matrix{Float64}(m.X))
    e = propensity === nothing ? vec(mean(W[loo_knn(Xt, collect(1:n), knn_k(n))], dims=1)) : propensity
    ipw1, ipw0 = ipw_weights(W, e)
    i1 = findall(W .== 1); i0 = findall(W .== 0)
    NN1 = loo_knn(Xt, i1, k_arm === nothing ? knn_k(length(i1)) : k_arm)
    NN0 = loo_knn(Xt, i0, k_arm === nothing ? knn_k(length(i0)) : k_arm)
    return EWMCache(m, ipw1, ipw0, NN1, NN0)
end
colmeans(Y, NN) = [mean(view(Y, view(NN, :, i))) for i in 1:size(NN, 2)]

# LDR value of rule π with the once-fitted nuisances: neighbour averages of the outcomes and assignments at the rule's
# pilot cutoffs (the capacity perturbation is accumulated directly instead of through n x J demand matrices)
function ewm_value(π, c::EWMCache)
    m = c.m; n = length(π)
    p̃ = clear_market(m.applicants, mixture_weights(π, c.ipw1, c.ipw0), m.capacities, m.n_ref)
    D = assignment(m.applicants, p̃); Y = outcome(m.applicants, p̃)
    k1, k0 = size(c.NN1, 1), size(c.NN0, 1); s1 = sum(c.ipw1); s0 = sum(c.ipw0); adj = zeros(length(m.capacities))
    @inbounds for i in 1:n
        a1 = π[i] * (1 / n - c.ipw1[i] / s1) / k1; a0 = (1 - π[i]) * (1 / n - c.ipw0[i] / s0) / k0
        for l in 1:k1; j = D[c.NN1[l, i]]; j > 0 && (adj[j] += a1); end
        for l in 1:k0; j = D[c.NN0[l, i]]; j > 0 && (adj[j] += a0); end
    end
    return dr_value(π, m, c.ipw1, c.ipw0, adj, colmeans(Y, c.NN1), colmeans(Y, c.NN0)).value
end
