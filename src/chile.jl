# Chilean application (Tables 3-5, Figures 1-2): 9th-grade applicants to the 2020 school admission process. The
# treatment is a parent knowing the performance category of the child's school (non-respondents are controls), the
# outcome is assignment to a school in the top half of 10th-grade test scores, and welfare averages over low-income families.
using DataFrames, CSV, CategoricalArrays, Impute, Statistics, Random

const CHILE_FILES = (offer="A1_Oferta_Establecimientos_etapa_regular_2019", applicants="B1_Postulantes_etapa_regular_2019",
                     applications="C1_Postulaciones_etapa_regular_2019", survey="simce8b2019_cpad_final_SEG",
                     students="simce8b2019_alu_privada_final-SEG", schools="simce2m2018_rbd_privada_final")
chile_file(datadir, name) = joinpath(datadir, only(filter(f -> startswith(f, name) && endswith(f, ".csv"), readdir(datadir))))
chile_data_available(datadir) = isdir(datadir) && all(name -> any(f -> startswith(f, name), readdir(datadir)), CHILE_FILES)

recode_missing(q) = replace(q, 99 => missing, 0 => missing)
recode_yes_no(q) = replace(q, 99 => missing, 0 => missing, 2 => 0)
parse_decimal(s) = parse(Float64, replace(s, "," => "."))

function read_parent_survey(fn)
    df = DataFrame(CSV.File(fn))
    df.W = replace(df.cpad_p30_03, 99 => 0, 0 => 0, 2 => 0, missing => 0)
    df.income = recode_missing(df.cpad_p11)
    df.ma_educ = recode_missing(df.cpad_p06)
    df.pa_educ = recode_missing(df.cpad_p05)
    df.hhsize = recode_missing(df.cpad_p03)
    df.ma_indig = recode_yes_no(df.cpad_p07_02)
    df.pa_indig = recode_yes_no(df.cpad_p07_01)
    return df
end

# the agency's file has a malformed header line; idalumno and mrun are its 3rd and 32nd columns
read_student_ids(fn) = rename!(CSV.read(fn, DataFrame; delim='|', header=false, skipto=2, select=[3, 32]), [:idalumno, :mrun])

function read_school_quality(fn)
    df = DataFrame(CSV.File(fn))
    df.quality = cut(df.prom_mate2m_rbd .+ df.prom_lect2m_rbd, 4; labels=["D", "C", "B", "A"])
    return df
end

read_grade9(fn) = (df = DataFrame(CSV.File(fn)); df[df.cod_nivel .== 9, :])
# grade-9 programs with the quality of their school; this join sets the order of the contracts
read_offer(fn, quality) = leftjoin(read_grade9(fn), quality[:, [:rbd, :quality]], on=:rbd)

function read_applicants(fn)
    df = read_grade9(fn)
    df.lat_con_error = parse_decimal.(df.lat_con_error)
    df.lon_con_error = parse_decimal.(df.lon_con_error)
    return df
end

function read_applications(fn)
    df = read_grade9(fn)
    df.orden_pie = normalize_special_rank.(df.orden_pie)
    df.orden_alta_exigencia_transicion = normalize_special_rank.(df.orden_alta_exigencia_transicion)
    df.loteria_scaled = scale_lottery(df.loteria_original)
    return df
end

normalize_special_rank(::Missing) = missing
normalize_special_rank(value::Integer) = iszero(value) ? missing : Int(value)
function normalize_special_rank(value::AbstractString)
    text = strip(value)
    (isempty(text) || text == "0") && return missing
    return parse(Int, text)
end

function scale_lottery(values)
    lottery = Float64.(values)
    lower, upper = extrema(lottery)
    return (lottery .- lower .+ 0.5) ./ (upper - lower + 1.0)
end

priority_flag(value) = !ismissing(value) && value == 1
# special rank (normalized by read_applications) of an application at contract q
special_rank_for_contract(a, q) = q == 1 ? a.orden_pie : q == 2 ? a.orden_alta_exigencia_transicion : missing

# priority class (1 = highest) of an application at contract q: 1 PIE, 2 high achievement, 3 priority, 4 regular seats
function weak_priority(a, q)
    current = priority_flag(a.prioridad_matriculado)
    sibling = priority_flag(a.prioridad_hermano)
    employee = priority_flag(a.prioridad_hijo_funcionario)
    former = priority_flag(a.prioridad_exalumno)
    if q in (1, 2)
        current && return 1
        !ismissing(special_rank_for_contract(a, q)) && return 2
        sibling && return 3
        employee && return 4
        former && return 5
        return 6
    elseif q == 3
        disadvantaged = priority_flag(a.prioritario)
        current && return 1
        sibling && return 2
        disadvantaged && return 3
        employee && return 4
        former && return 5
        return 6
    elseif q == 4
        current && return 1
        sibling && return 2
        employee && return 3
        former && return 4
        return 5
    end
    throw(ArgumentError("quota must be between 1 and 4"))
end

function contract_preference_order(a)
    current = priority_flag(a.prioridad_matriculado)
    disadvantaged = priority_flag(a.prioritario)
    special = priority_flag(a.es_pie) || !ismissing(a.orden_pie)
    sibling = priority_flag(a.prioridad_hermano)
    if current
        disadvantaged && special && return [1, 3, 4, 2]
        disadvantaged && return [3, 4, 2, 1]
        special && return [1, 4, 3, 2]
        return [4, 3, 2, 1]
    end
    disadvantaged && return [1, 2, 3, 4]
    sibling && return [1, 2, 4, 3]
    return [1, 2, 3, 4]
end

function special_rank_maxima(apps)
    maxima = Dict{Tuple{Int64, Int64, Int64}, Int64}()
    for a in eachrow(apps)
        for q in 1:2
            rank = special_rank_for_contract(a, q)
            if !ismissing(rank)
                key = (Int64(a.rbd), Int64(a.cod_curso), Int64(q))
                maxima[key] = max(get(maxima, key, 0), Int64(rank))
            end
        end
    end
    return maxima
end

# score on the 0-7 scale: 7 minus the priority class, minus the lottery (or the special rank) within the class
function contract_score(a, q, priority, rank_maxima)
    lottery = Float64(a.loteria_scaled)
    rank = special_rank_for_contract(a, q)
    within_priority_loss = lottery
    if q <= 2 && priority == 2 && !ismissing(rank)
        within_priority_loss = (Int64(rank) - 1 + lottery) / rank_maxima[(Int64(a.rbd), Int64(a.cod_curso), Int64(q))]
    end
    return (7.0 - priority) - within_priority_loss
end

# four contracts per program (PIE, high-achievement, priority and regular seats): seats and index
function chile_contracts(offer)
    seats = Float64[]; index = Dict{Tuple{Int,Int,Int},Int}()
    for p in eachrow(offer)
        for (q, s) in enumerate((p.vacantes_pie, p.vacantes_alta_exigencia_t + p.vacantes_alta_exigencia_r, p.vacantes_prioritarios, p.vacantes_regular))
            push!(seats, s); index[(p.rbd, p.cod_curso, q)] = length(seats)
        end
    end
    return seats, index
end

function chile_students(students_raw, apps, contract)
    rank_maxima = special_rank_maxima(apps)
    lists = Dict{Int,DataFrame}()
    for a in eachrow(apps)
        l = get!(() -> DataFrame(idx=Int64[], order=Int64[], contract_order=Int64[], score=Float64[], Y=Union{Missing, Float64}[]), lists, a.mrun)
        contract_order = contract_preference_order(a)
        for q in 1:4
            push!(l, (contract[(a.rbd, a.cod_curso, q)], a.preferencia_postulante, findfirst(==(q), contract_order),
                      contract_score(a, q, weak_priority(a, q), rank_maxima), isequal(a.quality, "A") + isequal(a.quality, "B")))
        end
    end
    Xvars = [:income, :prioritario, :ma_educ, :pa_educ, :ma_indig, :pa_indig, :hhsize, :lat_con_error, :lon_con_error]
    students = Student[]
    for s in eachrow(students_raw)
        l = sort!(lists[s.mrun], [:order, :contract_order])
        push!(students, Student(l.idx, l.score, l.Y, Vector{Union{Float64, Missing}}(s[Xvars])))
    end
    X = Impute.knn(transpose(reduce(hcat, [s.X for s in students])))
    X = dropmissing!(DataFrame(X, string.(Xvars)))
    return students, [s.W for s in eachrow(students_raw)], X, [Int64(s.prioritario) for s in eachrow(students_raw)]
end

function load_chile_market(datadir)
    file(name) = chile_file(datadir, name)
    survey = read_parent_survey(file(CHILE_FILES.survey))
    ids = read_student_ids(file(CHILE_FILES.students))
    quality = read_school_quality(file(CHILE_FILES.schools))
    students_raw = read_applicants(file(CHILE_FILES.applicants))
    apps = read_applications(file(CHILE_FILES.applications))
    survey = leftjoin(survey, ids[:, [:mrun, :idalumno]], on=:idalumno)
    students_raw = leftjoin(students_raw, survey[:, [:mrun, :W, :income, :ma_educ, :pa_educ, :ma_indig, :pa_indig, :hhsize]], on=:mrun)
    replace!(students_raw.W, missing => 0)
    seats, contract = chile_contracts(read_offer(file(CHILE_FILES.offer), quality))
    apps = leftjoin(apps, students_raw[:, [:mrun, :prioritario]], on=:mrun)
    apps = leftjoin(apps, quality[:, [:rbd, :quality]], on=:rbd)
    students, W, X, C = chile_students(students_raw, apps, contract)
    capacities = seats ./ length(students)
    return Market(students, W, X, C, capacities, round(Int, sum(seats) / sum(capacities)))
end

# Table 5: covariates as answered (before imputation) in reported units, by treatment
function summary_statistics(m::Market; outdir="output")
    X = DataFrame(permutedims(reduce(hcat, [s.X for s in m.applicants])), names(m.X))[:, Not(:prioritario)]
    function moments(X)
        X = deepcopy(X)
        replace!(X.income, 1 => 0, 2 => 150000, 3=> 250000, 4=> 350000, 5=> 450000, 6 => 550000, 7 => 700000,
                                8=> 900000, 9 => 1.1e6, 10 => 1.3e6, 11 => 1.5e6, 12 => 1.7e6, 13 => 1.9e6, 14 => 2.1e6,
                                15 => 2.2e6)
        X.ma_educ = X.ma_educ .- 1
        X.pa_educ = X.pa_educ .- 1
        X.hhsize = X.hhsize .+ 1
        replace!(X.ma_educ, 17 => 14, 18=> 16)
        replace!(X.pa_educ, 17 => 14, 18 => 16)
        X.income = X.income./1e5
        return names(X), [mean(skipmissing(x)) for x in eachcol(X)], [std(skipmissing(x)) for x in eachcol(X)]
    end
    vars, tm, ts = moments(X[m.W .== 1, :]); _, cm, cs = moments(X[m.W .== 0, :])
    df = DataFrame(var=vars, treated_mean=tm, treated_sd=ts, control_mean=cm, control_sd=cs)
    CSV.write(joinpath(outdir, "summary_stats.csv"), df)
    return df
end

# numbers in the text of Section 6: applicants, treatment and non-response shares (percent), the share of untreated
# low-income families ranking a top-half school first, and the schools that reject an applicant at the observed cutoffs
function chile_descriptives(m::Market, datadir; outdir="output")
    file(name) = chile_file(datadir, name)
    survey = leftjoin(read_parent_survey(file(CHILE_FILES.survey))[:, [:idalumno, :cpad_p30_03]],
                      read_student_ids(file(CHILE_FILES.students)), on=:idalumno)
    answer = leftjoin(read_grade9(file(CHILE_FILES.applicants))[:, [:mrun]], survey[:, [:mrun, :cpad_p30_03]], on=:mrun).cpad_p30_03
    school = read_offer(file(CHILE_FILES.offer), read_school_quality(file(CHILE_FILES.schools))).rbd   # by program
    p = clear_market(m); rejecting = Set{Int}()
    for s in m.applicants
        l = first_admitted(s, p); assigned = l == 0 ? 0 : school[cld(s.ranking[l], 4)]
        for k in 1:(l == 0 ? length(s.ranking) : l - 1)
            r = school[cld(s.ranking[k], 4)]
            r != assigned && push!(rejecting, r)
        end
    end
    G0 = (m.C .== 1) .& (m.W .== 0)
    rows = DataFrame(quantity=["applicants", "treated", "nonresponse", "first_choice_top50_low_income_untreated", "schools",
                               "schools_rejecting_an_applicant"],
                     value=[length(m.applicants), 100 * mean(m.W), 100 * mean(a -> !(isequal(a, 1) || isequal(a, 2)), answer),
                            100 * mean(Float64(s.Y[1]) for s in m.applicants[G0]), length(unique(school)), length(rejecting)])
    CSV.write(joinpath(outdir, "chile_descriptives.csv"), rows)
    return rows
end

chile_forest(Y, X, Xpred) = grf_regression(Y, X, Xpred; trees=50)
chile_nuisances(π, m) = ldr_nuisances(π, m; estimate_e=chile_forest, estimate_y=chile_forest,
                                      estimate_d=(D, X, Xpred; J) -> knn_demand(D, X, Xpred; J=J, k=1))

# Tables 3-4 and Figure 1, in percent (LDR values: mean over seeds, plug-in SE of the first seed)
function chile_effects(m::Market; seeds=[11, 12, 13], outdir="output")
    n = length(m.applicants); G = m.C .== 1
    p_obs = clear_market(m)
    v1 = Float64[]; v0 = Float64[]; μ1 = Float64[]; μ0 = Float64[]; inf = nothing
    for seed in seeds
        seeded!(seed); d1 = ldr_value(ones(n), m; nuisances=chile_nuisances)
        seeded!(seed); d0 = ldr_value(zeros(n), m; nuisances=chile_nuisances)
        push!(v1, d1.value); push!(v0, d0.value); push!(μ1, mean(d1.y1(p_obs))); push!(μ0, mean(d0.y0(p_obs)))
        inf === nothing && (inf = gte_inference(m, d1, d0; ε=0.05))
    end
    gte = mean(v1 .- v0)
    dr = grf_aipw(outcome(m.applicants, p_obs), m.W, m.X, G; seed=seeds[1])
    ψdr = zeros(n); ψdr[G] .= dr.scores ./ mean(G)
    fc = grf_aipw([Float64(s.Y[1]) for s in m.applicants], m.W, m.X, G; seed=seeds[1])
    ll = grf_aipw([length(s.ranking) / 4 for s in m.applicants], m.W, m.X, G; seed=seeds[1])
    rows = DataFrame(quantity=["V1_all_treated", "V0_all_control", "LDR_GTE", "mu1_observed_eq", "mu0_observed_eq",
                               "DR_ATE_assigned", "ATE_bias", "DR_ATE_first_choice", "DR_ATE_list_length"],
                     estimate=[100 * mean(v1), 100 * mean(v0), 100 * gte, 100 * mean(μ1), 100 * mean(μ0), 100 * dr.est,
                               100 * (dr.est - gte), 100 * fc.est, ll.est],
                     se=[100 * inf.se_v1, 100 * inf.se_v0, 100 * inf.se, NaN, NaN, 100 * dr.se,
                         100 * se_mean(ψdr .- inf.ψ), 100 * fc.se, ll.se])
    CSV.write(joinpath(outdir, "chile_effects.csv"), rows)
    return rows
end

const RULE_COVARIATES = [:prioritario, :income, :ma_educ, :lat_con_error]
const SANTIAGO_LAT = -33.45
const CHILE_EWM_BOUNDS = [6.0, 8.0, 5.0, 5.0, 5.0]
const TARGETING_PAIRS = (("all_treated", "all_control"), ("ewm", "all_control"), ("direct", "all_control"),
                         ("ewm", "all_treated"), ("direct", "all_treated"), ("ewm", "direct"))

# rule covariates, standardized on the full sample
function rule_covariates(m::Market)
    F = zeros(length(m.applicants), length(RULE_COVARIATES))
    for (k, f) in enumerate(RULE_COVARIATES)
        col = Float64.(m.X[!, f])
        F[:, k] = f == :lat_con_error ? abs.(col .- SANTIAGO_LAT) : col
    end
    return (F .- vec(mean(F, dims=1))') ./ vec(std(F, dims=1))'
end

make_folds(n::Int, K::Int, seed::Int) = shuffle(MersenneTwister(seed), repeat(1:K, cld(n, K)))[1:n]

# Figure 2: rules learned on one random half of the sample and evaluated on the other half
function chile_targeting(m::Market; seed=2020, eval_seeds=[11, 12, 13], outdir="output")
    n = length(m.applicants)
    X̃ = rule_covariates(m)
    folds = make_folds(n, 2, seed)
    idx_sel = findall(folds .!= 1); idx_k = findall(folds .== 1)
    m_sel = subset_market(m, idx_sel); m_k = subset_market(m, idx_k)
    seeded!(seed + 1)
    cache = build_ewm_cache(m_sel; propensity=grf_regression(m_sel.W, m_sel.X; trees=50), k_arm=1)
    β̂ = rule_search(π -> ewm_value(π, cache), X̃[idx_sel, :], ewm_starts(60, Xoshiro(seed + 1); bounds=CHILE_EWM_BOUNDS);
                     bounds=CHILE_EWM_BOUNDS, n_nm=3, nm_calls=60).β
    y_obs = outcome(m.applicants, clear_market(m))
    τ̂ = grf_cate(m_sel.X, y_obs[idx_sel], m_sel.W, m_k.X; seed=seed + 1)
    rules = [("all_control", zeros(length(idx_k))), ("all_treated", ones(length(idx_k))),
             ("ewm", logistic_rule(β̂, X̃[idx_k, :])), ("direct", Float64.(τ̂ .> 0))]
    nk = length(idx_k)
    rows = DataFrame(seed=Int[], rule=String[], value=Float64[], se=Float64[])
    for s in eval_seeds
        Γ = Dict{String,Vector{Float64}}(); v = Dict{String,Float64}()
        for (name, π) in rules
            seeded!(s); d = ldr_value(π, m_k; nuisances=chile_nuisances)
            Γ[name] = try influence_scores(π, m_k, d; ε=0.05).Γq catch; fill(NaN, nk) end
            v[name] = d.value
            push!(rows, (s, name, d.value, se_mean(Γ[name])))
        end
        for (a, b) in TARGETING_PAIRS
            push!(rows, (s, "$(a)_minus_$(b)", v[a] - v[b], se_mean(Γ[a] .- Γ[b])))
        end
    end
    CSV.write(joinpath(outdir, "targeting_rules.csv"), rows)
    return rows
end
