# Tables (.tex) and figures (.pdf) of the paper, written to exhibits/.
using CSV, DataFrames, Statistics, Plots, Printf, LaTeXStrings

const COL_BASE = RGB(0x2a / 255, 0x78 / 255, 0xd6 / 255)
const COL_EWM = RGB(0xeb / 255, 0x68 / 255, 0x34 / 255)
const COL_LOW = RGB(0x1b / 255, 0xaf / 255, 0x7a / 255)
const COL_TEXT = RGB(0.04, 0.04, 0.04)
const COL_MUTED = RGB(0.32, 0.32, 0.30)
const COL_GRID = RGB(0.88, 0.88, 0.87)
const COL_BIAS = RGB(0.94, 0.58, 0.58)
const DA_FONTSIZE = 11
const DA_LEGEND_FONTSIZE = 9
axis_style() = (grid=:y, gridalpha=0.6, gridcolor=COL_GRID, foreground_color_axis=COL_MUTED, foreground_color_text=COL_TEXT,
                foreground_color_border=COL_GRID, framestyle=:box, tickfontsize=8, guidefontsize=9, legendfontsize=8,
                left_margin=9Plots.mm, bottom_margin=7Plots.mm, top_margin=2Plots.mm)

mc_summary(x) = (mean=mean(x), rmse=sqrt(mean(abs2, x)), p5=quantile(x, 0.05), p95=quantile(x, 0.95))
covers(est, half, target) = mean(abs.(est .- target) .< half)

fmt3(x) = @sprintf("%.3f", x)
fmt_n(n::Int) = replace(string(n), r"(\d)(?=(\d{3})+$)" => s"\1{,}")

function auction_tables(draws::DataFrame; dir="exhibits")
    for (dgp, file, label) in (("lognormal", "table1.tex", "Table 1 (tab:sim1): log-normal values"),
                               ("weibull", "table2.tex", "Table 2 (tab:sim2): Weibull values"))
        d = draws[draws.dgp .== dgp, :]
        open(joinpath(dir, file), "w") do io
            println(io, "% ", label, "; bias and RMSE against the finite-market GTE over ", maximum(d.s), " replicates.")
            println(io, "\\begin{tabular}{l", "cc"^length(AUCTION_NS), "}\n\\toprule")
            println(io, " & ", join(["\\multicolumn{2}{c}{\$n = $(fmt_n(n))\$}" for n in AUCTION_NS], " & "), " \\\\")
            println(io, join(["\\cmidrule(lr){$(2k)-$(2k + 1)}" for k in 1:length(AUCTION_NS)], ""))
            println(io, " & ", join(repeat(["\\textbf{Bias}", "\\textbf{RMSE}"], length(AUCTION_NS)), " & "), " \\\\\n\\midrule")
            for (name, _) in AUCTION_ESTIMATORS
                cells = String[]
                for n in AUCTION_NS
                    g = d[(d.estimator .== name) .& (d.n .== n), :]
                    m = mc_summary(g.estimate .- g.tau_bar)
                    push!(cells, fmt3(m.mean), fmt3(m.rmse))
                end
                println(io, "\\texttt{\\footnotesize ", name, "} & ", join(cells, " & "), " \\\\")
            end
            println(io, "\\bottomrule\n\\end{tabular}")
        end
    end
end

function coverage_summary(d::DataFrame)
    rows = map(collect(groupby(d, [:J, :c]; sort=true))) do g
        hA = 1.96 .* sqrt.(g.V_A ./ g.n); A = mc_summary(g.tau_bar .- g.tau_star)
        gb = g[isfinite.(g.tau_hat), :]; hB = 1.96 .* gb.se_hat; B = mc_summary(gb.tau_hat .- gb.tau_bar)
        (J=g.J[1], c=g.c[1], bias_A=A.mean, p5_A=A.p5, p95_A=A.p95, coverage_A=covers(g.tau_bar, hA, g.tau_star),
         bias_B=B.mean, p5_B=B.p5, p95_B=B.p95, coverage_B=covers(gb.tau_hat, hB, gb.tau_bar),
         coverage_B_star=covers(gb.tau_hat, hB, gb.tau_star))
    end
    return DataFrame(rows)
end

function ewm_summary(d::DataFrame)
    rows = map(collect(groupby(d, [:J, :c]; sort=true))) do g
        cols = Pair{Symbol,Float64}[]
        for (r, x) in (("oracle", g.gain_oracle), ("ewm", filter(isfinite, g.gain_ewm)), ("cont", g.gain_cont), ("direct", g.gain_direct))
            m = mc_summary(x)
            push!(cols, Symbol(r, "_mean") => m.mean, Symbol(r, "_p5") => m.p5, Symbol(r, "_p95") => m.p95)
        end
        (; J=g.J[1], c=g.c[1], cols...)
    end
    return DataFrame(rows)
end

function coverage_figure(sm::DataFrame; which::Symbol, path::String)
    sfx = which == :A ? "_A" : "_B"
    Js = sort(unique(sm.J)); cs = sort(unique(sm.c))
    xkw = (xscale=:log10, xticks=(cs, string.(cs)), xlims=(cs[1] / 1.4, cs[end] * 1.4))
    lo = min(minimum(sm[!, "p5" * sfx]), 0); hi = max(maximum(sm[!, "p95" * sfx]), 0); pad = 0.08 * (hi - lo)
    covs = which == :B ? vcat(sm.coverage_B, sm.coverage_B_star) : sm.coverage_A
    fkw = (titlefontsize=DA_FONTSIZE, guidefontsize=DA_FONTSIZE, legendfontsize=DA_LEGEND_FONTSIZE)
    panels = Plots.Plot[]
    for row in 1:2, J in Js
        g = sort(sm[sm.J .== J, :], :c); lead = J == Js[1]
        if row == 1
            p = plot(title="J = $J schools", ylims=(lo - pad, hi + pad), legend=:topright,
                     ylabel=lead ? (which == :A ? L"\bar{\tau}_{\mathrm{GTE}} - \tau^*_{\mathrm{GTE}}" : L"\hat{\tau}_{\mathrm{GTE}} - \bar{\tau}_{\mathrm{GTE}}") : "";
                     xkw..., axis_style()..., fkw...)
            hline!(p, [0.0], color=COL_MUTED, linewidth=0.8, label="")
            plot!(p, g.c, g[!, "p95" * sfx], fillrange=g[!, "p5" * sfx], fillalpha=0.18, linealpha=0, color=COL_BASE, label="5th–95th percentile")
            plot!(p, g.c, g[!, "bias" * sfx], color=COL_BASE, linewidth=2, marker=:circle, markersize=5, markerstrokecolor=:white, label="Mean")
        else
            p = plot(xlabel="Seats per school", ylims=(max(0.0, minimum(covs) - 0.08), 1.0), legend=which == :B ? :bottomright : false,
                     ylabel=lead ? (which == :A ? L"Coverage of $\tau^*_{\mathrm{GTE}}$" : "Coverage") : "";
                     xkw..., axis_style()..., fkw...)
            hline!(p, [0.95], color=COL_MUTED, linestyle=:dot, linewidth=1.2, label="")
            plot!(p, g.c, g[!, "coverage" * sfx], color=COL_BASE, linewidth=2, marker=:circle, markersize=5, markerstrokecolor=:white, label=L"\bar{\tau}_{\mathrm{GTE}}")
            which == :B && plot!(p, g.c, g.coverage_B_star, color=COL_LOW, linestyle=:dash, linewidth=1.5, marker=:diamond, markersize=4,
                                 markerstrokecolor=:white, label=L"\tau^*_{\mathrm{GTE}}")
        end
        push!(panels, p)
    end
    savefig(plot(panels..., layout=(2, length(Js)), size=(440 * length(Js), 640), background_color=:white, dpi=200), path)
end

function ewm_figure(sm::DataFrame; path::String)
    Js = sort(unique(sm.J)); cs = sort(unique(sm.c))
    series = [("oracle", COL_LOW, :diamond, "Finite-Market Logistic"), ("ewm", COL_EWM, :square, "EWM Logistic"),
              ("cont", COL_BASE, :circle, "Continuum-Market Logistic"), ("direct", COL_MUTED, :utriangle, "Direct-Effect Threshold")]
    offs = range(-0.3, 0.3, length=length(series))
    xkw = (xticks=(1:length(cs), string.(cs)), xlims=(0.5, length(cs) + 0.5))
    lo = min(minimum(minimum(sm[!, s * "_p5"]) for (s, _) in series), 0.0); hi = max(maximum(maximum(sm[!, s * "_p95"]) for (s, _) in series), 0.0)
    pad = 0.08 * (hi - lo)
    panels = Plots.Plot[]
    for J in Js
        g = sort(sm[sm.J .== J, :], :c)
        p = plot(title="J = $J schools", titlefontsize=10, xlabel="Seats per school", ylims=(lo - pad, hi + pad),
                 legend=J == Js[end] ? :bottomright : false, ylabel=J == Js[1] ? "Gain over All-Treated" : ""; xkw..., axis_style()...)
        for i in 2:2:length(cs)
            vspan!(p, [i - 0.5, i + 0.5], color=COL_GRID, alpha=0.45, linealpha=0, label="")
        end
        hline!(p, [0.0], color=COL_MUTED, linewidth=0.8, label="")
        for ((s, col, mk, lab), off) in zip(series, offs)
            m = g[!, s * "_mean"]; x = [findfirst(==(c), cs) + off for c in g.c]
            scatter!(p, x, m; yerror=(m .- g[!, s * "_p5"], g[!, s * "_p95"] .- m), color=col, marker=mk, markersize=5,
                     markerstrokecolor=col, linewidth=1.5, label=lab)
        end
        push!(panels, p)
    end
    savefig(plot(panels..., layout=(1, length(Js)), size=(440 * length(Js), 340), background_color=:white, dpi=200), path)
end

function school_choice_figures(coverage::DataFrame, ewm::DataFrame; dir="exhibits")
    sm = coverage_summary(coverage)
    coverage_figure(sm; which=:A, path=joinpath(dir, "da_sim_finite.pdf"))
    coverage_figure(sm; which=:B, path=joinpath(dir, "da_sim_estimator.pdf"))
    ewm_figure(ewm_summary(ewm); path=joinpath(dir, "da_sim_ewm.pdf"))
end

lookup(eff::DataFrame, q::String) = eff[findfirst(==(q), eff.quantity), :]

function bracket!(p, x, ylo, yhi; dir=1, w=0.025, color=:black, lw=2.0, label="", fs=8)
    ym = (ylo + yhi) / 2
    plot!(p, [x + dir * w, x, x, x + dir * w], [ylo, ylo, yhi, yhi], color=color, linewidth=lw, label="")
    plot!(p, [x, x - dir * w], [ym, ym], color=color, linewidth=lw, label="")
    annotate!(p, x - dir * (w + 0.02), ym, text(label, fs, dir > 0 ? :right : :left, COL_TEXT))
end

function curly_brace!(p, x, ylo, yhi; w=0.05, color=:black, lw=3.0, label="", fs=8)
    rx = w / 2; ry = min((yhi - ylo) / 4, 0.08); ym = (ylo + yhi) / 2
    arc(cx, cy, θs) = (cx .+ rx .* cos.(θs), cy .+ ry .* sin.(θs))
    pieces = (arc(x, ylo + ry, range(-π / 2, 0, length=12)), arc(x + 2rx, ym - ry, range(π, π / 2, length=12)),
              arc(x + 2rx, ym + ry, range(3π / 2, π, length=12)), arc(x, yhi - ry, range(0, π / 2, length=12)))
    plot!(p, reduce(vcat, first.(pieces)), reduce(vcat, last.(pieces)), color=color, linewidth=lw, label="")
    annotate!(p, x + 2rx + 0.03, ym, text(label, fs, :left, COL_TEXT))
end

# Figure 1
function bias_figure(eff::DataFrame; path::String)
    v1 = lookup(eff, "V1_all_treated").estimate; v0 = lookup(eff, "V0_all_control").estimate
    μ1 = lookup(eff, "mu1_observed_eq").estimate; μ0 = lookup(eff, "mu0_observed_eq").estimate
    ys = [v0, μ0, μ1, v1]
    p = plot(xticks=(1:3, ["Control Eq", "Observed Eq", "Treated Eq"]), xlims=(0.8, 3.2),
             ylims=(floor(2 * (minimum(ys) - 0.5)) / 2, ceil(2 * (maximum(ys) + 0.3)) / 2), ylabel="Percent Allocated to Good Schools",
             legend=:topright)
    hline!(p, [v0, v1], color=:black, linestyle=:dot, linewidth=1.2, label="")
    scatter!(p, [1, 2], [v0, μ0], color=palette(:default)[1], label="Control")
    scatter!(p, [2, 3], [μ1, v1], color=palette(:default)[2], label="Treated")
    bracket!(p, 1.86, min(μ0, μ1), max(μ0, μ1); dir=1, label="Direct Effect")
    bracket!(p, 2.05, min(μ1, v1), max(μ1, v1); dir=-1, color=COL_BIAS, label="Bias")
    bracket!(p, 2.05, min(μ0, v0), max(μ0, v0); dir=-1, color=COL_BIAS, label="Bias")
    curly_brace!(p, 2.55, min(v0, v1), max(v0, v1); label="Global Effect")
    savefig(p, path)
end

function effect_tables(eff::DataFrame; dir="exhibits")
    q(name) = lookup(eff, name)
    open(joinpath(dir, "table3.tex"), "w") do io
        println(io, "% Table 3 (tab:dte): DR-ATE on the rankings submitted by low-income families.")
        println(io, "\\begin{tabular}{lcc}\n    \\toprule")
        println(io, "    & \\textbf{Top 50\\% School Ranked First} & \\textbf{Length of Application List} \\\\\n    \\midrule")
        @printf(io, "\\texttt{DR-ATE}  & %.1f\\%%  & %.2f \\\\\n", q("DR_ATE_first_choice").estimate, q("DR_ATE_list_length").estimate)
        @printf(io, "    & (%.2f) & (%.2f) \\\\ \n", q("DR_ATE_first_choice").se, q("DR_ATE_list_length").se)
        println(io, "    \\bottomrule\n  \\end{tabular}")
    end
    open(joinpath(dir, "table4.tex"), "w") do io
        println(io, "% Table 4 (tab:results): LDR-GTE and DR-ATE on assignment to a good school for low-income families; ATE-Bias = DR-ATE - LDR-GTE.")
        println(io, "\\begin{tabular}{ | r | r | } \n\\hline")
        println(io, "\\textbf{Estimator}  & \\textbf{Treatment Effect Estimate} \\textbf{(s.e.)}  \\\\ \n\\hline ")
        for (lab, name) in (("\\texttt{LDR-GTE}", "LDR_GTE"), ("\\texttt{DR-ATE}", "DR_ATE_assigned"), ("ATE-Bias", "ATE_bias"))
            @printf(io, "%s  &  %.2f\\%% (%.2f)   \\\\ \n", lab, q(name).estimate, q(name).se)
        end
        println(io, "\\hline\n\\end{tabular} ")
    end
end

const SUMMARY_LABELS = ["income" => "income", "ma_educ" => "ma\\_educ", "pa_educ" => "pa\\_educ", "ma_indig" => "ma\\_indig",
                        "pa_indig" => "pa\\_indig", "hhsize" => "hhsize", "lat_con_error" => "latitude", "lon_con_error" => "longitude"]
function summary_table(st::DataFrame; dir="exhibits")
    open(joinpath(dir, "table5.tex"), "w") do io
        println(io, "% Table 5 (tab:summary_stats): parent-survey covariates by treatment, missing answers skipped.")
        println(io, "\\begin{tabular}{lcc}\n    \\toprule\n    \\textbf{Variable} & \\textbf{Treated} & \\textbf{Control} \\\\\n    \\midrule")
        for (v, lab) in SUMMARY_LABELS
            r = st[findfirst(==(v), st.var), :]
            @printf(io, "    %s & %.2f & %.2f \\\\\n     & (%.2f) & (%.2f) \\\\\n", lab, r.treated_mean, r.control_mean, r.treated_sd, r.control_sd)
        end
        println(io, "    \\bottomrule\n  \\end{tabular}")
    end
end

# Figure 2: the full-sample GTE and the hold-out gains of the targeted rules (mean over seeds, SE of the first seed)
function targeting_figure(eff::DataFrame, rules::DataFrame; path::String)
    s1 = minimum(rules.seed)
    holdout(r) = (100 * mean(rules.value[rules.rule .== r]), 100 * rules.se[(rules.rule .== r) .& (rules.seed .== s1)][1])
    pts = [(lookup(eff, "LDR_GTE").estimate, lookup(eff, "LDR_GTE").se), holdout("ewm_minus_all_control"), holdout("direct_minus_all_control")]
    y = first.(pts); e = last.(pts)
    lo = min(0.0, minimum(y .- e)); hi = max(0.0, maximum(y .+ e)); pad = 0.12 * (hi - lo)
    p = scatter(1:3, y; yerror=e, color=palette(:default)[1], xticks=(1:3, ["All-Treated", "Spillover-Aware Targeted", "Direct-Effect Targeted"]),
                xlims=(0.5, 3.5), ylims=(lo < 0 ? lo - pad : 0.0, hi + pad), ylabel="Gain over All-Control", legend=false, margin=5Plots.mm)
    savefig(p, path)
end

function chile_exhibits(eff::DataFrame, stats::DataFrame, rules::DataFrame; dir="exhibits")
    effect_tables(eff; dir=dir)
    summary_table(stats; dir=dir)
    bias_figure(eff; path=joinpath(dir, "bias_breakdown.pdf"))
    targeting_figure(eff, rules; path=joinpath(dir, "targeting_rules_direct.pdf"))
end
