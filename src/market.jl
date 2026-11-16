# Applicants, markets and student-proposing deferred acceptance with weighted applicants (school-choice exhibits).
using DataFrames

struct Student
    ranking::Vector{Int}
    scores::Vector{Float64}
    Y::Vector{Float64}
    X::Vector{Union{Float64, Missing}}
end

struct Market
    applicants::Vector{Student}
    W::Vector{Int}
    X::DataFrame
    C::Vector
    capacities::Vector{Float64}
    n_ref::Int
end

Market(applicants, W, X, C, capacities) = Market(applicants, W, X, C, capacities, length(applicants))
subset_market(m::Market, idx) = Market(m.applicants[idx], m.W[idx], m.X[idx, :], m.C[idx], m.capacities, m.n_ref)

# Sub-atom score offset: far above the float resolution of scores on the 0-7 scale, far below the gap between two applicants.
const ATOM_OFFSET = 1e-9

# An applicant with mass w enters as K = ceil(n w) atoms (rounded up to an odd number) with symmetric score offsets.
function atomize(as, weights::AbstractVector{<:Real}, n::Int)
    total = sum(weights)
    total > 0 || error("weights must have positive total mass")
    K = [w > 0 ? (k = max(1, ceil(Int, n * w / total - 1e-9)); iseven(k) ? k + 1 : k) : 0 for w in weights]
    δ = maximum(K) > 1 ? ATOM_OFFSET : 0.0
    A = sum(K)
    app = Vector{Int}(undef, A); mass = Vector{Float64}(undef, A); off = Vector{Float64}(undef, A)
    a = 0
    @inbounds for i in eachindex(weights)
        K[i] == 0 && continue
        wi = weights[i] / total
        for k in 1:K[i]
            a += 1
            app[a] = i; mass[a] = wi / K[i]; off[a] = K[i] == 1 ? 0.0 : δ * (k / K[i] - 0.5)
        end
    end
    return app, mass, off
end

function clear_atoms(as, app::Vector{Int}, mass::Vector{Float64}, off::Vector{Float64},
                     capacities::AbstractVector{<:Real}, tol::Real)
    J = length(capacities); A = length(app)
    cutoffs = zeros(Float64, J)
    @inbounds for j in 1:J
        capacities[j] == 0 && (cutoffs[j] = 7.0)
    end
    pos = ones(Int, A)
    props = [Int[] for _ in 1:J]
    score(a) = as[app[a]].scores[pos[a]] + off[a]
    seen = falses(J)
    touched = Int[]
    function propose!(a)
        j = as[app[a]].ranking[pos[a]]
        push!(props[j], a)
        seen[j] || (seen[j] = true; push!(touched, j))
    end
    @inbounds for a in 1:A
        pos[a] <= length(as[app[a]].ranking) && propose!(a)
    end
    rejected = Int[]
    while !isempty(touched)
        empty!(rejected)
        @inbounds for j in touched
            seen[j] = false
            P = props[j]
            total = 0.0
            for a in P
                total += mass[a]
            end
            if total > capacities[j] + tol && capacities[j] > 0
                sort!(P; by=score, rev=true)
                cum = 0.0
                for a in P
                    cum += mass[a]
                    if cum > capacities[j] + tol
                        # the crossing atom is admitted when more than half of it fits
                        capacities[j] - (cum - mass[a]) >= 0.5 * mass[a] && continue
                        s = score(a)
                        s > cutoffs[j] && (cutoffs[j] = s)
                        break
                    end
                end
            end
            c = cutoffs[j]
            keep = 0
            for a in P
                if score(a) > c
                    keep += 1; P[keep] = a
                else
                    push!(rejected, a)
                end
            end
            resize!(P, keep)
        end
        empty!(touched)
        @inbounds for a in rejected
            pos[a] += 1
            pos[a] <= length(as[app[a]].ranking) && propose!(a)
        end
    end
    @inbounds for j in 1:J
        capacities[j] > 0 && isempty(props[j]) && (cutoffs[j] = 7.0)
    end
    return cutoffs
end

# Cutoffs (7 = nobody admitted) of the market with applicant masses `weights`, per-capita `capacities` and atom mass 1/n.
function clear_market(as, weights::AbstractVector{<:Real}, capacities::AbstractVector{<:Real}, n::Int=length(as), tol::Real=1e-6)
    app, mass, off = atomize(as, weights, n)
    return clear_atoms(as, app, mass, off, capacities, tol)
end
clear_market(m::Market) = clear_market(m.applicants, ones(length(m.applicants))/length(m.applicants), m.capacities, length(m.applicants))

# position in s's ranking of the first contract (from position `from` on) whose cutoff s clears; 0 if none
function first_admitted(s::Student, p::AbstractVector{Float64}, from::Int=1)
    r = s.ranking; sc = s.scores
    for l in from:length(r)
        sc[l] > p[r[l]] && return l
    end
    return 0
end

assignment(s::Student, p::AbstractVector{Float64}) = (l = first_admitted(s, p); l == 0 ? 0 : s.ranking[l])
outcome(s::Student, p::AbstractVector{Float64}) = (l = first_admitted(s, p); l == 0 ? 0.0 : s.Y[l])
assignment(students::Vector{Student}, p::AbstractVector{Float64}) = [assignment(s, p) for s in students]
outcome(students::Vector{Student}, p::AbstractVector{Float64}) = [outcome(s, p) for s in students]
