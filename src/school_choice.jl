# Appendix school-choice simulation (Figures A-C): J schools in local submarkets of M schools, students who rank K of
# their submarket's schools, a treatment that shifts preferences towards school quality, and a test-score outcome.
using Random, Distributions, Statistics, LinearAlgebra, DataFrames, StatsBase, CSV, Printf

const DA = (K=4, M=10, σ=0.7, ρ=-0.5, a=(1.2, 0.4, 0.3), α=(0.3, -0.8, 0.8, 0.5), e=(0.0, 0.4, 0.4), e_range=(0.3, 0.7),
            σ_y=0.25, u_scale=3.0)
const DA_JS = [10, 100, 500]
const DA_CS = [20, 50, 100, 200]
const DA_N_REF = 10_000_000
const DA_N_RULE = 1_000_000
const Z_SHIFT = 3.5
const NO_X = Union{Float64,Missing}[]
const NU_MAX = 1e3
const EWM_SIM_BOUNDS = [8.0, 8.0, 8.0]
const EWM_BUDGET = (n_random=20, n_nm=2, nm_calls=40)
const VBAR_DRAWS = 100
const DIRECT_GRID = (h=0.1, lim=4.0, M=20_000)

da_seed(J, c, s) = 1_000_000 * J + 2_000 * c + s
eps_for(c) = min(0.3, 0.8 * c^(-1 / 3))
Φ(x) = cdf(Normal(), x)
propensity(X::AbstractMatrix) = DA.e_range[1] .+ (DA.e_range[2] - DA.e_range[1]) .* Φ.(DA.e[1] .+ DA.e[2] .* X[:, 1] .+ DA.e[3] .* X[:, 2])
shortmsg(err) = replace(first(sprint(showerror, err), 160), r"\s+" => " ")

function schools(J)
    zq = randn(J)
    return (J=J, q=Φ.(zq), f=Φ.(DA.ρ .* zq .+ sqrt(1 - DA.ρ^2) .* randn(J)))
end

function da_market(sch, n; B=1_000_000)
    s1 = Student[]; s0 = Student[]; X = zeros(n, 2); W = zeros(Int, n); e = zeros(n)
    for lo in 1:B:n
        idx = lo:min(lo + B - 1, n)
        sh = draw_shocks(sch, length(idx))
        X[idx, :] = sh.x; e[idx] = propensity(sh.x); W[idx] = sh.uW .< e[idx]
        b1, b0 = sim_students(sch, sh.x, sh)
        append!(s1, b1); append!(s0, b0)
    end
    return (s1=s1, s0=s0, s=[W[i] == 1 ? s1[i] : s0[i] for i in 1:n], X=X, W=W, e=e)
end

function draw_shocks(sch, m)
    J = sch.J; M = DA.M; K = min(DA.K, M); nsub = J ÷ M
    x = randn(m, 2); ua = randn(m); vα = randn(m); uW = rand(m)
    sub = nsub == 1 ? ones(Int, m) : rand(1:nsub, m)
    cons = (sub .- 1) .* M .+ reduce(vcat, [sample(1:M, K; replace=false)' for _ in 1:m])
    ε = -log.(-log.(rand(m, K)))
    η = randn(m)
    z = clamp.(repeat(η, 1, K), -3.4, 3.4) .+ Z_SHIFT
    return (x=x, ua=ua, vα=vα, uW=uW, cons=cons, ε=ε, z=z, ynoise=randn(m, K))
end

function block_arrays(sch, x, sh)
    a = exp.(x * [DA.a[1], DA.a[2]] .+ DA.a[3] .* sh.ua)
    α = Φ.(DA.α[1] .+ x * [DA.α[2], DA.α[3]] .+ DA.α[4] .* sh.vα)
    u1 = DA.u_scale .* (α .* a .* sch.q[sh.cons] .+ (1 .- α) .* sch.f[sh.cons]) .+ sh.ε
    return u1, a .* sch.q[sh.cons] .+ DA.σ_y .* sh.ynoise
end

function sim_students(sch, x, sh)
    u1, y = block_arrays(sch, x, sh)
    st(i, o) = Student(sh.cons[i, o], sh.z[i, o], y[i, o], NO_X)
    m = size(x, 1)
    return [st(i, sortperm(u1[i, :]; rev=true)) for i in 1:m], [st(i, sortperm(sh.ε[i, :]; rev=true)) for i in 1:m]
end

sim_market(mk, caps) = Market(mk.s, mk.W, DataFrame(x1=mk.X[:, 1], x2=mk.X[:, 2]), ones(length(mk.W)), caps)
sim_nuisances(π, m) = ldr_nuisances(π, m; estimate_e=knn_reg, estimate_y=knn_reg, estimate_d=knn_demand)
sim_starts() = ewm_starts(EWM_BUDGET.n_random, Random.default_rng(); bounds=EWM_SIM_BOUNDS)
first_students(mk, N) = (s1=mk.s1[1:N], s0=mk.s0[1:N], X=mk.X[1:N, :], e=mk.e[1:N])
sim_search(f, X, starts) = rule_search(f, X, starts; bounds=EWM_SIM_BOUNDS, n_nm=EWM_BUDGET.n_nm, nm_calls=EWM_BUDGET.nm_calls)

# τ* = E[q_1 - q_0] and V_A = Var(q_1 - q_0) on a reference market
function continuum_market(mk, J; ε=0.02)
    N = length(mk.s1); caps = fill(DA.σ / J, J); w = fill(1 / N, N)
    function arm(s)
        p = clear_market(s, w, caps, N, 0.1 / N)
        ν, _, _ = sensitivity_vector(cutoff_jacobian(s, J, p, w, w; ε=ε)..., BitVector((p .> 0) .& (p .< 7)))
        D = assignment(s, p); y = outcome(s, p)
        return y .- [j > 0 ? ν[j] : 0.0 for j in D] .+ dot(ν, caps)
    end
    δ = arm(mk.s1) .- arm(mk.s0)
    return (tau_star=mean(δ), V_A=var(δ))
end

# cutoffs of the market in which student i enters with mass π_i/n as treated and (1 - π_i)/n as control, and the value
# of rule π on it
function mixture_cutoffs(π, mk, caps, tol=1e-6)
    n = length(π); w = vcat(π, 1 .- π) ./ n; keep = w .> 0
    return clear_market(vcat(mk.s1, mk.s0)[keep], w[keep], caps, n, tol)
end
mixture_value(π, mk, caps) = (p = mixture_cutoffs(π, mk, caps); mean(π .* outcome(mk.s1, p) .+ (1 .- π) .* outcome(mk.s0, p)))

function continuum_rule(mk, J)
    N = length(mk.s1); caps = fill(DA.σ / J, J)
    v1 = mixture_value(ones(N), mk, caps)
    r = sim_search(π -> mixture_value(π, mk, caps), mk.X, sim_starts())
    return (β=r.β, gain=r.value - v1)
end

# With a single lottery, DA is serial dictatorship in score order; the clamped scores are the only ties.
struct SDMarket
    order::Vector{Int}; score::Vector{Float64}; tied::BitVector
    rank1::Matrix{Int}; rank0::Matrix{Int}; y1::Matrix{Float64}; y0::Matrix{Float64}
    seats::Vector{Int}; caps::Vector{Float64}; s1::Vector{Student}; s0::Vector{Student}
end

function sd_market(mk, caps)
    s1, s0 = mk.s1, mk.s0; n = length(s1)
    seats = round.(Int, caps .* n)
    sc = [s.scores[1] for s in s1]; order = sortperm(sc; rev=true); score = sc[order]
    tied = falses(n)
    for k in 2:n
        score[k] == score[k-1] && (tied[k] = tied[k-1] = true)
    end
    cols(f, s) = reduce(hcat, [f(s[i]) for i in order])
    return SDMarket(order, score, tied, cols(st -> st.ranking, s1), cols(st -> st.ranking, s0), cols(st -> st.Y, s1),
                    cols(st -> st.Y, s0), seats, Vector{Float64}(caps), s1, s0)
end

function da_draw_outcomes(treated, sm::SDMarket)
    n = length(treated); drawn = [treated[i] ? sm.s1[i] : sm.s0[i] for i in 1:n]
    return outcome(drawn, clear_market(drawn, fill(1 / n, n), sm.caps))
end

# R treatment draws as a Latin hypercube: U_ir = (S[r, i] + V_i) / R with S[:, i] a random permutation of 0, ..., R - 1
function treatment_draws(n, R=VBAR_DRAWS)
    S = Matrix{UInt8}(undef, R, n)
    for i in 1:n
        S[:, i] .= randperm(R) .- 1
    end
    return (V=rand(n), S=S, R=R)
end
draw_uniform(D, r, i) = (D.S[r, i] + D.V[i]) / D.R

# finite-market value \bar V_n(π): the average outcome over the treatment draws D (one draw for a 0/1 rule), each
# cleared exactly
function finite_value(π::AbstractVector, sm::SDMarket, draws)
    n = length(π)
    D = all(p -> p == 0 || p == 1, π) ? (V=zeros(n), S=zeros(UInt8, 1, n), R=1) : draws
    R = D.R; K = size(sm.rank1, 1); J = length(sm.seats)
    left = repeat(sm.seats', R); last = fill(NaN, R, J)
    acc = zeros(R); bad = falses(R)
    @inbounds for k in 1:n
        i = sm.order[k]; πi = π[i]; s = sm.score[k]; tk = sm.tied[k]
        for r in 1:R
            bad[r] && continue
            t = draw_uniform(D, r, i) < πi
            rk = t ? sm.rank1 : sm.rank0; yk = t ? sm.y1 : sm.y0
            for o in 1:K
                j = rk[o, k]
                if left[r, j] > 0
                    left[r, j] -= 1; acc[r] += yk[o, k]; tk && (last[r, j] = s); break
                elseif tk && last[r, j] == s
                    bad[r] = true; break
                end
            end
        end
    end
    for r in findall(bad)
        treated = [draw_uniform(D, r, i) < π[i] for i in 1:n]
        acc[r] = sum(da_draw_outcomes(treated, sm))
    end
    return sum(acc) / (R * n)
end

# cutoffs p*_e of the continuum observed market (W ~ Bernoulli(e(X)))
observed_cutoffs(mk, J) = mixture_cutoffs(mk.e, mk, fill(DA.σ / J, J), 0.1 / length(mk.e))

# τ*_DIR(x) = E[y(B(1), p*_e) - y(B(0), p*_e) | X = x] on a grid, by Monte Carlo over students whose shocks every node shares
function direct_effect_grid(sch, p_e; h=DIRECT_GRID.h, lim=DIRECT_GRID.lim, M=DIRECT_GRID.M)
    sh = draw_shocks(sch, M)
    g = collect(range(-lim, lim; step=h)); G = length(g)
    adm = p_e[sh.cons] .< sh.z
    o0 = [best_admissible(view(sh.ε, i, :), view(adm, i, :)) for i in 1:M]
    τ = zeros(G, G)
    Threads.@threads :dynamic for a in 1:G
        d = zeros(M)
        for b in 1:G
            u1, y = block_arrays(sch, repeat([g[a] g[b]], M), sh)
            for i in 1:M
                o1 = best_admissible(view(u1, i, :), view(adm, i, :))
                d[i] = (o1 == 0 ? 0.0 : y[i, o1]) - (o0[i] == 0 ? 0.0 : y[i, o0[i]])
            end
            τ[a, b] = mean(d)
        end
    end
    return (g=g, tau=τ, h=h, lim=lim)
end
best_admissible(u, adm) = (best = 0; for o in eachindex(u); adm[o] && (best == 0 || u[o] > u[best]) && (best = o); end; best)

function direct_rule(X::AbstractMatrix, gr)
    G = length(gr.g); out = zeros(size(X, 1))
    for i in axes(X, 1)
        f1 = (clamp(X[i, 1], -gr.lim, gr.lim) + gr.lim) / gr.h; f2 = (clamp(X[i, 2], -gr.lim, gr.lim) + gr.lim) / gr.h
        a = clamp(floor(Int, f1) + 1, 1, G - 1); b = clamp(floor(Int, f2) + 1, 1, G - 1); t1 = f1 - (a - 1); t2 = f2 - (b - 1)
        out[i] = (1 - t1) * (1 - t2) * gr.tau[a, b] + t1 * (1 - t2) * gr.tau[a+1, b] + (1 - t1) * t2 * gr.tau[a, b+1] + t1 * t2 * gr.tau[a+1, b+1]
    end
    return Float64.(out .> 0)
end

# the simulated market of replicate s in cell (J, c): n students, c seats per school
function replicate_market(J, c, s, sch)
    Random.seed!(da_seed(J, c, s))
    n = round(Int, J * c / DA.σ)
    return n, fill(c / n, J), da_market(sch, n)
end

function coverage_replicate(J, c, s, sch)
    n, caps, mk = replicate_market(J, c, s, sch); w = fill(1 / n, n)
    p1 = clear_market(mk.s1, w, caps); p0 = clear_market(mk.s0, w, caps)
    τ̄ = mean(outcome(mk.s1, p1)) - mean(outcome(mk.s0, p0))
    row = (J=J, c=c, n=n, s=s, tau_bar=τ̄, tau_hat=NaN, se_hat=NaN, note="")
    try
        m = sim_market(mk, caps)
        state = copy(Random.default_rng())                   # both corners use the same cross-fitting draws
        d1 = ldr_value(ones(n), m; nuisances=sim_nuisances)
        copy!(Random.default_rng(), state)
        d0 = ldr_value(zeros(n), m; nuisances=sim_nuisances)
        inf = gte_inference(m, d1, d0; ε=eps_for(c), ν_max=NU_MAX)
        isfinite(inf.se) || error("non-finite plug-in SE")
        row = merge(row, (tau_hat=inf.τ, se_hat=inf.se))
    catch err
        row = merge(row, (note=shortmsg(err),))
    end
    return row
end

function ewm_replicate(J, c, s, sch, β_cont, grid)
    n, caps, mk = replicate_market(J, c, s, sch); X = mk.X; sm = sd_market(mk, caps)
    D_search = treatment_draws(n); D_report = treatment_draws(n); starts = sim_starts()
    report(π) = finite_value(π, sm, D_report)
    v1 = report(ones(n))
    row = (J=J, c=c, n=n, s=s, gain_oracle=NaN, gain_ewm=NaN, gain_cont=report(logistic_rule(β_cont, X)) - v1,
           gain_direct=report(direct_rule(X, grid)) - v1, note="")
    β̂ = nothing
    try
        cache = build_ewm_cache(sim_market(mk, caps))
        β̂ = sim_search(π -> ewm_value(π, cache), X, starts).β
        row = merge(row, (gain_ewm=report(logistic_rule(β̂, X)) - v1,))
    catch err
        row = merge(row, (note=shortmsg(err),))
    end
    extra = Vector{Float64}[]; β̂ === nothing || push!(extra, β̂); push!(extra, Vector{Float64}(β_cont))
    r = sim_search(π -> finite_value(π, sm, D_search), X, vcat(starts, extra))
    return merge(row, (gain_oracle=report(logistic_rule(r.β, X)) - v1,))
end

function threaded_cells(replicate, S, pop)
    rows = []
    for J in DA_JS
        sch = pop[J].sch
        for c in DA_CS
            out = Vector{Any}(undef, S); t0 = time()
            Threads.@threads :dynamic for s in 1:S
                out[s] = replicate(J, c, s, sch)
            end
            append!(rows, out)
            @printf("J = %d, c = %d: %.1f s per replicate\n", J, c, (time() - t0) / S)
        end
    end
    return DataFrame(identity.(rows))
end

# schools, continuum GTE, continuum-optimal rule and direct-effect grid of each J, all drawn after one seed per J; the
# rule and the observed-market cutoffs use the first DA_N_RULE students of the reference market
function school_choice_population(; outdir="output")
    pop = Dict{Int,Any}()
    for J in DA_JS
        t0 = time(); Random.seed!(J)
        sch = schools(J)
        cm, ref = let mk = da_market(sch, DA_N_REF)
            continuum_market(mk, J), first_students(mk, DA_N_RULE)
        end
        cr = continuum_rule(ref, J)
        grid = direct_effect_grid(sch, observed_cutoffs(ref, J))
        pop[J] = (sch=sch, tau_star=cm.tau_star, V_A=cm.V_A, β_cont=cr.β, gain_cont_star=cr.gain, grid=grid)
        @printf("continuum J = %d: tau* = %.4f (%.0f s)\n", J, cm.tau_star, time() - t0)
    end
    CSV.write(joinpath(outdir, "da_continuum.csv"), DataFrame([(J=J, tau_star=p.tau_star, V_A=p.V_A, bc0=p.β_cont[1], bc1=p.β_cont[2],
                                                                bc2=p.β_cont[3], gain_cont_star=p.gain_cont_star) for (J, p) in sort(collect(pop))]))
    CSV.write(joinpath(outdir, "da_direct_rule.csv"), vcat([DataFrame(J=J, x1=repeat(p.grid.g, outer=length(p.grid.g)),
                                                                   x2=repeat(p.grid.g, inner=length(p.grid.g)), tau_dir=vec(p.grid.tau))
                                                         for (J, p) in sort(collect(pop))]...))
    return pop
end

function school_choice_coverage(S::Int, pop; outdir="output")
    draws = threaded_cells(coverage_replicate, S, pop)
    draws.tau_star = [pop[J].tau_star for J in draws.J]; draws.V_A = [pop[J].V_A for J in draws.J]
    CSV.write(joinpath(outdir, "da_sim_draws.csv"), draws)
    return draws
end

function school_choice_ewm(S::Int, pop; outdir="output")
    draws = threaded_cells((J, c, s, sch) -> ewm_replicate(J, c, s, sch, pop[J].β_cont, pop[J].grid), S, pop)
    CSV.write(joinpath(outdir, "da_ewm_draws.csv"), draws)
    return draws
end
