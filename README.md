# NsightSystems

| **Documentation** | [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://singularitti.github.io/NsightSystems.jl/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://singularitti.github.io/NsightSystems.jl/dev/)                                                                                                                                                                                                                                                                                                 |
| :---------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Build Status**  | [![Build Status](https://github.com/singularitti/NsightSystems.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/singularitti/NsightSystems.jl/actions/workflows/CI.yml?query=branch%3Amain) [![Build Status](https://ci.appveyor.com/api/projects/status/github/singularitti/NsightSystems.jl?svg=true)](https://ci.appveyor.com/project/singularitti/NsightSystems-jl)[![Build Status](https://api.cirrus-ci.com/github/singularitti/NsightSystems.jl.svg)](https://cirrus-ci.com/github/singularitti/NsightSystems.jl) |
|   **Coverage**    | [![Coverage](https://github.com/singularitti/NsightSystems.jl/badges/main/coverage.svg)](https://github.com/singularitti/NsightSystems.jl/commits/main) [![Coverage](https://codecov.io/gh/singularitti/NsightSystems.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/singularitti/NsightSystems.jl)                                                                                                                                                                                                                |
|    **Others**     | [![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/invenia/BlueStyle) [![License](https://img.shields.io/github/license/singularitti/NsightSystems.jl)](https://github.com/singularitti/NsightSystems.jl/blob/main/LICENSE)                                                                                                                                                                                                                                                   |

The code, which is [hosted on GitHub](https://github.com/singularitti/NsightSystems.jl), is tested
using various continuous integration services for its validity.

This repository is created and maintained by
[@singularitti](https://github.com/singularitti), and contributions are highly welcome.

## Package features

Analyze existing Nsight Systems exports in Julia without running `nsys`,
loading NVIDIA's report extensions, or starting Python. To analyze a SQLite
export on Julia 1.9 or later, load SQLite.jl. Load Plots.jl for the timeline.

`using NsightSystems` exposes the report reader, analyses and plotting
functions. Use `report.tables` for raw data. Analysis functions return
tables, and the plotting functions end in `plot` or `plot!`.

~~~julia
using NsightSystems
using SQLite
using Plots

report = Report("capture.sqlite")
propertynames(report.tables)
starts = report.tables.CUPTI_ACTIVITY_KIND_KERNEL.start
summary = gpu_summary(report)
busy = gpu_time_utilization(report; bins=100)
timeline = gputimelineplot(report)
~~~

The first access to a table loads and caches all its columns. Keep the file
available and unchanged while using the report. You can also pass a named
tuple of exported tables to `Report` or load a formatted trace directly.

~~~julia
using NsightSystems
using CSV

trace = load_trace(CSV.File("cuda_gpu_trace.csv"))
summary = gpu_summary(trace)
~~~

Choose a utilization plot according to the tables in the capture.

~~~julia
cpuutilplot(report; bins=100)     # SCHED_EVENTS
gpuutilplot(report; bins=100)     # sampled GPU hardware counters
gputimeutilplot(report; bins=100) # CUDA kernels
~~~

See the [report guide](docs/src/man/reports.md) for the required tables
and the [examples](docs/src/man/examples.md) for the different measures
of CPU and GPU activity. The [NVIDIA reference](docs/src/lib/reports.md)
maps report, recipe and diagnostic names to Julia functions.
Native `.nsys-rep` and `.qdrep` captures require a separate export.

## Installation

See the [installation guide](docs/src/man/installation.md) for the
development version and optional dependencies. If your registry contains
NsightSystems, you can install it by name.
From [the Julia REPL](https://docs.julialang.org/en/v1/stdlib/REPL/), type `]` to enter
the [Pkg mode](https://docs.julialang.org/en/v1/stdlib/REPL/#Pkg-mode) and run:

```julia-repl
pkg> add NsightSystems
```

Or, equivalently, via [`Pkg.jl`](https://pkgdocs.julialang.org/v1/):

```julia
julia> import Pkg; Pkg.add("NsightSystems")
```

## Documentation

- [**STABLE**](https://singularitti.github.io/NsightSystems.jl/stable/) — **documentation of the most recently tagged version.**
- [**DEV**](https://singularitti.github.io/NsightSystems.jl/dev/) — _documentation of the in-development version._

## Project status

The package is developed for and tested against Julia `v1.6` and above on Linux, macOS, and
Windows.

## Questions and contributions

You can post usage questions on
[our discussion page](https://github.com/singularitti/NsightSystems.jl/discussions).

We welcome contributions, feature requests, and suggestions. If you encounter any problems,
please open an [issue](https://github.com/singularitti/NsightSystems.jl/issues).
The [Contributing](@ref) page has
a few guidelines that should be followed when opening pull requests and contributing code.
