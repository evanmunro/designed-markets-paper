# LDR estimator of the value of a treatment rule in a deferred-acceptance market, its plug-in standard error, and the
# k-NN learners of the simulation (school-choice exhibits).
using Statistics, LinearAlgebra, SparseArrays, NearestNeighbors, DataFrames

const PROPENSITY_CLIP = (0.1, 0.9)
knn_k(n) = max(1, round(Int, sqrt(n) / 2))
se_mean(ψ) = sqrt(var(ψ) / length(ψ))

knn_idx(X, Xpred, k) = first(knn(KDTree(permutedims(Matrix{Float64}(X))), permutedims(Matrix{Float64}(Xpred)), k, false))
knn_reg(Y, X, Xpred; k=knn_k(nrow(X))) = (y = Float64.(Y); [mean(view(y, ix)) for ix in knn_idx(X, Xpred, k)])
function knn_demand(D, X, Xpred; J=maximum(D), k=knn_k(nrow(X)))
    idxs = knn_idx(X, Xpred, k)
    I = repeat(1:length(idxs), inner=k); Jd = D[reduce(vcat, idxs)]; nz = Jd .> 0
    return sparse(I[nz], Jd[nz], fill(1 / k, count(nz)), length(idxs), J)
end

# out-of-fold predictions of Y over K random folds
function crossfit(estimate, Y, X, K)
    split = rand(collect(1:K), length(Y)); out = zeros(length(Y))
    for k in 1:K
        out[split .== k] .= estimate(Y[split .!= k], X[split .!= k, :], X[split .== k, :])
    end
    return out
end

# Five random folds: for evaluation fold k (ψ) the pilot cutoffs come from folds k+1, k+2, the propensity from the
# other four folds (e) and the regressions localized at the pilot cutoffs from folds k+3, k+4 (μ).
function ldr_folds(n)
    K = 5; split = rand(collect(1:K), n)
    pair(k, a, b) = (split .== mod1(k + a, K)) .|| (split .== mod1(k + b, K))
    return [(ψ=split .== k, pilot=pair(k, 1, 2), e=split .!= k, μ=pair(k, 3, 4)) for k in 1:K]
end

ipw_weights(W, e) = (e = clamp.(e, PROPENSITY_CLIP...); (W ./ e, (1 .- W) ./ (1 .- e)))
mixture_weights(π, ipw1, ipw0) = (ω = π .* ipw1 .+ (1 .- π) .* ipw0; ω ./ sum(ω))
hajek(ipw, C) = length(C) / sum(ipw .* C)
# doubly robust scores of the outcomes Y, Hajek-normalized over the welfare group C
dr_score(Y, μ, ipw, C) = C .* μ ./ mean(C) .+ hajek(ipw, C) .* ipw .* (Y .- μ) .* C

function ldr_nuisances(π, m::Market; estimate_e, estimate_d, estimate_y)
    X = m.X; W = m.W; J = length(m.capacities); n = length(W)
    e = zeros(n); μy1 = zeros(n); μy0 = zeros(n)
    μd0 = spzeros(n, J); μd1 = spzeros(n, J)
    for f in ldr_folds(n)
        p̃π = pilot_cutoffs(π, m, f.pilot, estimate_e)
        e[f.ψ] .= estimate_e(W[f.e], X[f.e, :], X[f.ψ, :])
        for (t, μd, μy) in ((0, μd0, μy0), (1, μd1, μy1))
            arm = (W .== t) .&& f.μ
            μd[f.ψ, :] = estimate_d(assignment(m.applicants[arm], p̃π), X[arm, :], X[f.ψ, :]; J=J)
            μy[f.ψ] .= estimate_y(outcome(m.applicants[arm], p̃π), X[arm, :], X[f.ψ, :])
        end
    end
    return ipw_weights(W, e)..., μd1, μd0, μy1, μy0
end

# cutoffs of the market reweighted to rule π by a 2-fold IPW on the applicants in `idx`
function pilot_cutoffs(π, m::Market, idx::AbstractVector{Bool}, estimate_e)
    W = m.W[idx]
    ipw1, ipw0 = ipw_weights(W, crossfit(estimate_e, W, m.X[idx, :], 2))
    w = zeros(length(m.applicants))
    w[idx] = mixture_weights(π[idx], ipw1, ipw0)
    return clear_market(m.applicants, w, m.capacities, m.n_ref)
end

# Value of rule π given its nuisances: clearing at the IPW mixture weights with the capacities perturbed by adj, then the
# doubly robust average over group C (y1 and y0 give the scores at any cutoffs).
function dr_value(π, m::Market, ipw1, ipw0, adj, μy1, μy0)
    q = max.(m.capacities .- adj, 0)
    weights = mixture_weights(π, ipw1, ipw0)
    pπ = clear_market(m.applicants, weights, q, m.n_ref)
    y1(p) = dr_score(outcome(m.applicants, p), μy1, ipw1, m.C)
    y0(p) = dr_score(outcome(m.applicants, p), μy0, ipw0, m.C)
    return (value=mean(π .* y1(pπ)) + mean((1 .- π) .* y0(pπ)), pπ=pπ, q=q, weights=weights, y1=y1, y0=y0)
end

# LDR value of rule π with cross-fitted nuisances; the capacity perturbation is the demand correction of the DR moment.
function ldr_value(π, m::Market; nuisances)
    n = length(m.applicants)
    ipw1, ipw0, μd1, μd0, μy1, μy0 = nuisances(π, m)
    adj0 = vec(sum((1 .- π) .* μd0./n .- (1 .- π) .* μd0 .* ipw0./sum(ipw0), dims=1))
    adj1 = vec(sum(π .* μd1./n .- π .* μd1 .* ipw1./sum(ipw1), dims=1))
    d = dr_value(π, m, ipw1, ipw0, adj0 .+ adj1, μy1, μy0)
    return merge(d, (ipw1=ipw1, ipw0=ipw0, μd1=μd1, μd0=μd0, μy1=μy1, μy0=μy0))
end

function onehot(D::Vector{Int}, J::Int)
    idx = findall(>(0), D)
    return sparse(idx, D[idx], ones(length(idx)), length(D), J)
end

# Transposed Jacobian Jt[a, b] = ∂z_b/∂p_a of the clearing function (demand weights w) and gradient g = ∂V/∂p (outcome
# weights u), by central differences of size ε over the applicants within ε of a cutoff.
function cutoff_jacobian(applicants, J::Int, p::Vector{Float64}, w::Vector{Float64}, u::Vector{Float64}; ε::Float64=0.05)
    rows = Int[]; cols = Int[]; vals = Float64[]
    g = zeros(J)
    h = 1 / (2ε)
    for (i, s) in enumerate(applicants)
        r = s.ranking; sc = s.scores; Y = s.Y
        wi = w[i]; ui = u[i]
        (wi == 0 && ui == 0) && continue
        posD = first_admitted(s, p)
        Di = posD == 0 ? 0 : r[posD]
        yD = posD == 0 ? 0.0 : Y[posD]
        if Di > 0 && sc[posD] <= p[Di] + ε
            posK = first_admitted(s, p, posD + 1)
            k = posK == 0 ? 0 : r[posK]; yk = posK == 0 ? 0.0 : Y[posK]
            push!(rows, Di); push!(cols, Di); push!(vals, -wi * h)
            if k > 0
                push!(rows, Di); push!(cols, k); push!(vals, wi * h)
            end
            g[Di] += ui * (yk - yD) * h
        end
        last = posD == 0 ? length(r) : posD - 1
        for l in 1:last
            j = r[l]
            if sc[l] <= p[j] && sc[l] > p[j] - ε
                push!(rows, j); push!(cols, j); push!(vals, -wi * h)
                if Di > 0
                    push!(rows, j); push!(cols, Di); push!(vals, wi * h)
                end
                g[j] += ui * (yD - Y[l]) * h
            end
        end
    end
    return sparse(rows, cols, vals, J, J), g
end

function minnorm_solve(A::Matrix{Float64}, b::Vector{Float64})
    F = svd(A; alg=LinearAlgebra.QRIteration())
    keep = F.S .> maximum(F.S) * eps() * minimum(size(A))
    x = F.V[:, keep] * ((F.U[:, keep]' * b) ./ F.S[keep])
    resid = norm(A * x .- b) / norm(b)
    resid <= 1e-8 || error("singular cutoff Jacobian with an inconsistent system (relative residual $(round(resid; sigdigits=3)))")
    return x, count(.!keep)
end

# Sensitivity vector ν on the binding contracts; contracts with no applicant near their cutoff are dropped, and a
# singular system (a closed set of contracts) is solved with the minimum-norm ν.
function sensitivity_vector(Jt::SparseMatrixCSC, g::Vector{Float64}, sel::BitVector)
    active = copy(sel)
    rowmass = vec(sum(abs.(Jt), dims=2))
    dropped = count(sel .& (rowmass .== 0))
    active[rowmass .== 0] .= false
    idx = findall(active)
    A = Jt[idx, idx]
    deficiency = 0
    ν_sel = try
        A \ g[idx]
    catch err
        err isa SingularException || rethrow(err)
        x, deficiency = minnorm_solve(Matrix(A), g[idx])
        x
    end
    ν = zeros(length(g)); ν[idx] = ν_sel
    return ν, active, dropped, deficiency
end

# Equilibrium-adjusted scores Γ^q_i of rule π (the asymptotic normality theorem of the paper) from the output d of ldr_value.
function influence_scores(π::Vector{Float64}, m::Market, d; ε::Float64=0.05)
    n = length(π); J = length(m.capacities)
    p = d.pπ
    w = d.weights
    Γy = π .* d.y1(p) .+ (1 .- π) .* d.y0(p)
    u = (π .* hajek(d.ipw1, m.C) .* d.ipw1 .+ (1 .- π) .* hajek(d.ipw0, m.C) .* d.ipw0) .* m.C ./ n
    D = assignment(m.applicants, p)
    a1 = n .* π .* d.ipw1 ./ sum(d.ipw1); a0 = n .* (1 .- π) .* d.ipw0 ./ sum(d.ipw0)
    Zeta = spdiagm(0 => π .- a1) * d.μd1 + spdiagm(0 => (1 .- π) .- a0) * d.μd0 + spdiagm(0 => n .* w) * onehot(D, J)
    Jt, g = cutoff_jacobian(m.applicants, J, p, w, u; ε=ε)
    sel = BitVector((p .> 0) .& (p .< 7) .& (d.q .> 0))
    ν, active, dropped, deficiency = sensitivity_vector(Jt, g, sel)
    idx = findall(active)
    Γq = Γy .- (Zeta[:, idx] * ν[idx] .- dot(m.capacities[idx], ν[idx]))
    return (Γq=Vector{Float64}(Γq), ν=ν, dropped=dropped, deficiency=deficiency)
end

# GTE and its plug-in standard error from the all-treated and all-control outputs of ldr_value; inference fails (an error)
# when a sensitivity exceeds ν_max.
function gte_inference(m::Market, d1, d0; ε::Float64=0.05, ν_max::Float64=Inf)
    n = length(m.applicants)
    s1 = influence_scores(ones(n), m, d1; ε=ε)
    s0 = influence_scores(zeros(n), m, d0; ε=ε)
    ψ = s1.Γq .- s0.Γq
    nu_max = max(maximum(abs, s1.ν; init=0.0), maximum(abs, s0.ν; init=0.0))
    nu_max > ν_max && error("ill-conditioned cutoff Jacobian: max |ν| = $(round(nu_max; sigdigits=3)) > $ν_max")
    return (τ=mean(ψ), se=se_mean(ψ), se_v1=se_mean(s1.Γq), se_v0=se_mean(s0.Γq), ψ=ψ)
end
