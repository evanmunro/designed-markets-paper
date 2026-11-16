# Runs the empirical application (Tables 3-5, Figures 1-2) on facsimile SIMCE data (see README.md):
# julia --project=. -t auto facsimile.jl
cd(@__DIR__)
include("src/market.jl")
include("src/estimation.jl")
include("src/policy.jl")
include("src/grf.jl")
include("src/auction.jl")
include("src/school_choice.jl")
include("src/chile.jl")
include("src/exhibits.jl")

# Facsimiles of the three SIMCE files for the grade-9 applicants, in the same format as the real data. 
# A random share `response` of the applicants answers the parent survey, every answer is drawn uniformly from the
# question's answer codes in the agency's codebook, and the school scores are random. 
function write_simce_facsimile(saedir, dir; seed=1, response=0.76)
    Random.seed!(seed)
    mrun = read_grade9(chile_file(saedir, CHILE_FILES.applicants)).mrun
    rbd = unique(read_grade9(chile_file(saedir, CHILE_FILES.offer)).rbd)
    n = length(mrun); id = shuffle(1:n); r = findall(rand(n) .< response)
    survey = DataFrame(idalumno=id[r])
    for (q, codes) in pairs((cpad_p03=1:8, cpad_p04=1:9, cpad_p05=1:21, cpad_p06=1:21, cpad_p07_01=1:2, cpad_p07_02=1:2,
                             cpad_p11=1:15, cpad_p30_03=1:2))
        survey[!, q] = rand(codes, length(r))
    end
    CSV.write(joinpath(dir, CHILE_FILES.survey * ".csv"), survey; delim='|')
    students = DataFrame(["column$k" => fill(missing, n) for k in 1:32])   # idalumno and mrun are the 3rd and 32nd columns
    students[!, 3] = id; students[!, 32] = mrun
    CSV.write(joinpath(dir, CHILE_FILES.students * ".csv"), rename!(students, 3 => :idalumno, 32 => :mrun); delim='|')
    score() = round.(Int, 250 .+ 40 .* randn(length(rbd)))
    CSV.write(joinpath(dir, CHILE_FILES.schools * ".csv"), DataFrame(rbd=rbd, prom_lect2m_rbd=score(), prom_mate2m_rbd=score()); delim='|')
end

datadir, outdir, dir = mkpath.(joinpath.("facsimile", ["data", "output", "exhibits"]))
for name in (CHILE_FILES.offer, CHILE_FILES.applicants, CHILE_FILES.applications)
    f = chile_file("data", name)
    cp(f, joinpath(datadir, basename(f)); force=true)
end
write_simce_facsimile(datadir, datadir)
@time "Tables 3-5, Figures 1-2 (facsimile)" begin
    m = load_chile_market(datadir)
    chile_exhibits(chile_effects(m; outdir=outdir), summary_statistics(m; outdir=outdir), chile_targeting(m; outdir=outdir); dir=dir)
    chile_descriptives(m, datadir; outdir=outdir)
end
