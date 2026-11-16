# Reproduces every table and figure of the paper (see README.md): julia --project=. -t auto replicate.jl
cd(@__DIR__)
include("src/market.jl")
include("src/estimation.jl")
include("src/policy.jl")
include("src/grf.jl")
include("src/auction.jl")
include("src/school_choice.jl")
include("src/chile.jl")
include("src/exhibits.jl")
mkpath("output"); mkpath("exhibits")
Threads.nthreads() == 1 && @warn "running on one thread; start Julia with -t auto for the school-choice simulation"

# Tables 1-2: uniform-price auction
@time "Tables 1-2" auction_tables(auction_simulation(100))

# Appendix Figures A-C: school choice with J schools
@time "Appendix figures" begin
    pop = school_choice_population()
    school_choice_figures(school_choice_coverage(1000, pop), school_choice_ewm(100, pop))
end

# Tables 3-5 and Figures 1-2: Chilean school choice, from the files listed in data/README.md
if chile_data_available("data")
    @time "Tables 3-5, Figures 1-2" begin
        m = load_chile_market("data")
        chile_exhibits(chile_effects(m), summary_statistics(m), chile_targeting(m))
        chile_descriptives(m, "data")
    end
else
    @warn "the Chilean data are not in data/ (see data/README.md): Tables 3-5 and Figures 1-2 are skipped"
end
