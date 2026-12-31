using NsightSystems
using Documenter

get!(ENV, "GKSwstype", "100")

DocMeta.setdocmeta!(NsightSystems, :DocTestSetup, :(using NsightSystems); recursive=true)

makedocs(;
    modules=[NsightSystems],
    authors="singularitti <singularitti@outlook.com> and contributors",
    sitename="NsightSystems.jl",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://singularitti.github.io/NsightSystems.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "Manual" => [
            "Installation Guide" => "man/installation.md",
            "Definitions and conventions" => "man/definitions.md",
            "Analyzing reports" => "man/reports.md",
            "Examples" => "man/examples.md",
            "Troubleshooting" => "man/troubleshooting.md",
        ],
        "Reference" => [
            "Public API" => "lib/public.md",
            "Additional analyses and diagnostics" => "lib/analysis.md",
            "NVIDIA reports and recipes" => "lib/reports.md",
            "Internals" => ["lib/internals/rows.md"],
        ],
        "Developer Docs" => [
            "Contributing" => "developers/contributing.md",
            "Style Guide" => "developers/style-guide.md",
            "Design Principles" => "developers/design-principles.md",
        ],
    ],
)

deploydocs(; repo="github.com/singularitti/NsightSystems.jl", devbranch="main")
