# Installs the Julia packages at the versions of Manifest.toml and the R package grf: julia install.jl
using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()
using RCall
R"if (!requireNamespace('grf', quietly = TRUE)) install.packages('grf', repos = 'https://cloud.r-project.org')"
