```@meta
CurrentModule = NsightSystems
```

# NsightSystems

Documentation for [NsightSystems](https://github.com/singularitti/NsightSystems.jl).

See the [Index](@ref main-index) for the complete list of documented functions
and types.

The code, which is [hosted on GitHub](https://github.com/singularitti/NsightSystems.jl), is tested
using various continuous integration services for its validity.

This repository was created and is maintained by
[@singularitti](https://github.com/singularitti). Contributions are welcome.

## Package features

`NsightSystems.jl` reads the tables exported by NVIDIA Nsight Systems.
You can analyze a capture on a machine without a GPU, Python, or the
`nsys` command.

- [Analyzing reports](@ref) shows how to open a SQLite export and read
  the original columns with `report.tables`.
- [Definitions and conventions](@ref) explains why the sum of kernel
  durations can exceed the elapsed time.
- [Examples](@ref) walks through a CUDA launch, overlapping kernels, CPU
  scheduling, and sampled GPU counters. Start with the in-memory examples if you
  do not have a capture file.
- [NVIDIA reports and recipes](@ref) lists the Julia functions corresponding
  to the NVIDIA analysis names.
- To plot GPU timelines or CPU and GPU utilization with Plots.jl, see the
  [NsightSystemsRecipes.jl documentation](https://singularitti.github.io/NsightSystemsRecipes.jl/dev/man/examples/).

!!! tip
    If you have a `.nsys-rep` file, first export it to SQLite in Nsight
    Systems. See [Choosing an input](@ref) for the supported formats.

## Installation

To use the development version, see the [Installation Guide](@ref).
If your registry contains NsightSystems, you can install it by name.
From [the Julia REPL](https://docs.julialang.org/en/v1/stdlib/REPL/), type `]` to enter
the [Pkg mode](https://docs.julialang.org/en/v1/stdlib/REPL/#Pkg-mode) and run:

```julia-repl
pkg> add NsightSystems
```

Or, equivalently, via [`Pkg.jl`](https://pkgdocs.julialang.org/v1/):

```@repl
import Pkg; Pkg.add("NsightSystems")
```

## Documentation

- [**STABLE**](https://singularitti.github.io/NsightSystems.jl/stable) — **documentation of the most recently tagged version.**
- [**DEV**](https://singularitti.github.io/NsightSystems.jl/dev) — _documentation of the in-development version._

## Project status

The package supports Julia 1.6.7 and later. The SQLite and DataFrames
extensions require Julia 1.9 or later.

## Questions and contributions

You can post usage questions on
[our discussion page](https://github.com/singularitti/NsightSystems.jl/discussions).

We welcome contributions, feature requests, and suggestions. If you encounter any problems,
please open an [issue](https://github.com/singularitti/NsightSystems.jl/issues).
The [Contributing](@ref) page has
a few guidelines that should be followed when opening pull requests and contributing code.

## Manual outline

```@contents
Pages = [
    "man/installation.md",
    "man/definitions.md",
    "man/reports.md",
    "man/examples.md",
    "man/troubleshooting.md",
    "developers/contributing.md",
    "developers/style-guide.md",
    "developers/design-principles.md",
]
Depth = 3
```

## Library outline

```@contents
Pages = ["lib/public.md", "lib/analysis.md", "lib/reports.md", "lib/internals/rows.md"]
Depth = 2
```

### [Index](@id main-index)

```@index
Pages = ["lib/public.md", "lib/analysis.md"]
```
