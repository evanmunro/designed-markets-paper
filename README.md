## Overview

This folder contains the code and instructions to replicate the tables and figures of the paper "Causal Inference
under Interference through Designed Markets" by Evan Munro. One main file, `replicate.jl`, runs all of the code that
produces the five tables and five figures of the paper. The simulations should be expected to take several hours on a multiple core computer. The
empirical application takes less than 10 minutes. 

The code requires a current [Julia](https://julialang.org/downloads/) installation and an R installation with the
package `grf`.

## Data Availability and Provenance Statements

### Statement about Rights

- [x] I certify that the author(s) of the manuscript have legitimate access to and permission to use the data used in this manuscript.

### Summary of Availability

- [ ] All data **are** publicly available.
- [x] Some data **are** publicly available.
- [x] Some data **cannot be made** publicly available.

### Details on the Data

The simulations (Tables 1-2 and the three appendix figures) use no data. The empirical application (Tables 3-5 and
Figures 1-2) uses data on the 2020 admission process to 9th grade in Chile, linked to the 2019 SIMCE parent
questionnaire. The admission data are public but the SIMCE data are confidential. 

The School Admission System (Sistema de Admisión Escolar, SAE) files of the 2019 process (admission 2020) are open data
of the Chilean Ministry of Education, available for download at [datosabiertos.mineduc.cl](https://datosabiertos.mineduc.cl)
(section Sistema de Admisión Escolar). The following files of the regular round are used:
- `A1_Oferta_Establecimientos_etapa_regular_2019_Admisión_2020.csv`: seats offered by each school, by grade and type of seat
- `B1_Postulantes_etapa_regular_2019_Admisión_2020_PUBL.csv`: applicants, with their priority status and location
- `C1_Postulaciones_etapa_regular_2019_Admisión_2020_PUBL.csv`: applications, with each applicant's ranking of schools, priorities and lottery number

The SIMCE files (national standardized tests and questionnaires) contain student identifiers and must be requested from
the Agencia de Calidad de la Educación. The following files are used:
- `simce8b2019_cpad_final_SEG.csv`: 2019 8th-grade parent questionnaire (treatment and covariates)
- `simce8b2019_alu_privada_final-SEG.csv`: 2019 8th-grade student file, which links the questionnaire to the student identifier `mrun` of the SAE files
- `simce2m2018_rbd_privada_final.csv`: 2018 10th-grade results by school (used for school quality measures)

Save the six files in the folder `data/`. If the data are missing, `replicate.jl` produces the simulation exhibits and
skips the empirical exhibits, Tables 3-5 and Figures 1-2.

Without the SIMCE data, `facsimile.jl` runs the empirical application on facsimile versions of the three SIMCE files,
which it writes for the applicants in the three SAE files: a random 76 percent of the applicants answer the parent
questionnaire, every answer is drawn at random from the answer codes of the question, and the school scores are random.
The facsimile results differ from those of the paper.

## Computational requirements

### Software Requirements

The code was last run with the following versions:

- Julia 1.12.6
  - `CSV` 0.10.16
  - `CategoricalArrays` 1.1.1
  - `DataFrames` 1.8.2
  - `Distributions` 0.25.126
  - `GLM` 1.9.5
  - `Impute` 0.6.12
  - `LaTeXStrings` 1.4.1
  - `NearestNeighbors` 0.4.27
  - `Optim` 2.1.0
  - `Plots` 1.41.6
  - `QuadGK` 2.11.3
  - `RCall` 0.14.13
  - `Roots` 3.0.8
  - `StatsBase` 0.34.12
  - the standard libraries `LinearAlgebra`, `Printf`, `Random`, `SparseArrays` and `Statistics`
- R 4.6.1
  - `grf` 2.6.1

`Project.toml` and `Manifest.toml` record the exact versions of all Julia packages, so `julia install.jl` installs the
same versions. R's random forests come from `grf`, version 2.4 or later.

### Controlled Randomness


- Tables 1-2: the Julia and R seeds are set once per simulated market (`auction_seed`, `src/auction.jl`).
- Appendix figures: one Julia seed per number of schools J (schools, reference markets, direct-effect grid) and one per replicate (`da_seed`, `src/school_choice.jl`).
- Tables 3-4 and Figures 1-2: the Julia and R seeds are set before each estimate. (`src/chile.jl`).

Due to some quirks with `grf` described [here](https://grf-labs.github.io/grf/REFERENCE.html#forests-predict-different-values-depending-on-the-platform-even-though-the-seed-is-the-same), the replication still may differ slightly across operating systems and chip architectures. This should not adjust results by more than a handful of decimal places. 


### Memory, Runtime, Storage Requirements

The code was last run on an Apple M4 Max with 16 cores and 128 GB of memory, running macOS 15.6. Run times of the last
full run with `-t auto` (16 threads):

| Exhibits | Run time |
|---|---|
| Tables 1-2 | 36 minutes |
| Appendix figures: continuum markets (needed by all three figures) | 51 minutes |
| Appendix Figures A-B (1,000 replicates per cell) | 1.4 hours |
| Appendix Figure C (100 replicates per cell) | 37 minutes |
| Tables 3-5 and Figures 1-2 | 5 minutes |
| Total | 3 hours 36 minutes |

`facsimile.jl` takes 6 minutes.

The run needs about 30 GB of memory at its peak, during the school-choice simulation. The outputs need less than 25 MB of
storage.

### License

The code is licensed under the MIT License (see `LICENSE`).

## Instructions to Replicators

#### 1. Install the software

Install Julia 1.12 (for example with [juliaup](https://github.com/JuliaLang/juliaup)) and R. Then, from this folder, run

```
julia install.jl
```

which installs the Julia packages at the versions in `Manifest.toml` and the R package `grf`.

#### 2. Add the data

Save the six data files listed above in `data/`.

#### 3. Reproduce all figures and tables

From this folder, run

```
julia --project=. -t auto replicate.jl
```

The tables and figures are saved in `exhibits/`; the intermediate results (simulation draws and estimates) are saved
as CSV files in `output/`.

#### 4. Reproduce the empirical application on facsimile data

Without the SIMCE data, save the three SAE files in `data/` and run

```
julia --project=. -t auto facsimile.jl
```

The facsimile data, tables, figures and intermediate results are saved in `facsimile/`.

## Code

`replicate.jl` calls functions from the files in `src/`:

- `market.jl`: applicants, markets and deferred acceptance with weighted applicants
- `estimation.jl`: the LDR estimator of the value of a treatment rule and its standard error
- `policy.jl`: empirical welfare maximization over logistic treatment rules
- `grf.jl`: the random forests from R's `grf` (the only R code)
- `auction.jl`: the uniform-price auction simulation (Tables 1-2)
- `school_choice.jl`: the school-choice simulation (appendix figures)
- `chile.jl`: the Chilean application (Tables 3-5, Figures 1-2)
- `exhibits.jl`: the tables and figures

`facsimile.jl` writes the facsimile SIMCE files and calls the same functions.

## List of tables and figures

- Table 1 is saved as `exhibits/table1.tex`
- Table 2 is saved as `exhibits/table2.tex`
- Table 3 is saved as `exhibits/table3.tex`
- Table 4 is saved as `exhibits/table4.tex`
- Figure 1 is saved as `exhibits/bias_breakdown.pdf`
- Figure 2 is saved as `exhibits/targeting_rules_direct.pdf`
- Appendix Figure (finite-market and continuum GTE) is saved as `exhibits/da_sim_finite.pdf`
- Appendix Figure (LDR estimator in the school-choice simulation) is saved as `exhibits/da_sim_estimator.pdf`
- Appendix Figure (targeting rules in the school-choice simulation) is saved as `exhibits/da_sim_ewm.pdf`
- Table 5 in the Appendix is saved as `exhibits/table5.tex`
- The numbers in the text of Section 6 (applicants, treatment and non-response shares, schools) are saved in `output/chile_descriptives.csv`
