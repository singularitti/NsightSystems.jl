```@meta
CurrentModule = NsightSystems
```

# Troubleshooting

```@contents
Pages = ["troubleshooting.md"]
Depth = 2:2
```

This page lists possible errors you may encounter and provides tips on how to fix them.
If you have any questions about how to use this code, feel free to
[discuss them with us](https://github.com/singularitti/NsightSystems.jl/discussions).

If you have additional tips, please either
[report an issue](https://github.com/singularitti/NsightSystems.jl/issues/new) or
[submit a pull request](https://github.com/singularitti/NsightSystems.jl/compare) with suggestions.

## Cannot open a report

Check that you have loaded SQLite.jl in the same Julia session and that
the file exists in your working directory.

```julia
using NsightSystems, SQLite

isfile("capture.sqlite")
report = Report("capture.sqlite")
propertynames(report.tables)
```

The SQLite extension requires Julia 1.9 or later. If the file is a
native capture, renaming it does not convert it to SQLite. See
[Choosing an input](@ref) for how to export it.

## A table is missing

The profiler records different tables depending on the collection
options. Check which tables exist before requesting an analysis.

```julia
hasproperty(report.tables, :SCHED_EVENTS)
hasproperty(report.tables, :CUPTI_ACTIVITY_KIND_KERNEL)
hasproperty(report.tables, :GPU_METRICS)
```

For example, a report with kernels but no scheduling events can still
produce a GPU timeline. For a list of the tables needed to measure
utilization, see [Choosing an analysis](@ref).

## The GPU utilization plot is empty

First try `samples = gpu_metrics(report)`. If `samples` is empty, there
are no resolved hardware samples. You can still use [`gputimeutilplot`](@ref)
when the report contains CUDA kernels.

If you have samples, use `unique(r.metric for r in samples)` to inspect
the recorded names. [`gpuutilplot`](@ref) displays a subset of counters.
Check that the selected time window includes samples for those counters.
To obtain statistics for every counter, use [`gpu_metric_summary`](@ref).

## The plot has blank intervals

An empty interval may indicate a gap in the recording. For CPU activity,
compare `observed_time` with `duration`. For hardware counters, choose fewer
bins if the sampling interval is longer than the bin width. See
[Missing observations](@ref).

When you pass computed rows to a plot, choose `bins` and `window` in the
analysis call. For example, the following calls use the same bins.

```julia
using Plots

cpuutilplot(report; bins=50)
cpu = cpu_utilization(report; bins=50)
cpuutilplot(cpu)
```

## No CUDA launches were matched

Check that both traces contain the process and correlation IDs. The same
correlation ID can occur in several processes. A formatted GPU trace from
a single process may need an explicit `pid`. See
[Matching API calls to kernels](@ref).

If the launch is present but its `queue_duration` is `missing`, check
whether the kernel started before the CUDA API call returned.

## Cannot find the Julia executable

Ensure that Julia is installed in your environment. Please download the latest
[stable version](https://julialang.org/downloads/manual-downloads/#current_stable_release) for your platform.
We recommend using [Juliaup](https://github.com/JuliaLang/juliaup).

If you prefer not to install Juliaup, download the corresponding binaries instead.
Add the directory containing the Julia executable to your
[`$PATH` environment variable](https://en.wikipedia.org/wiki/PATH_(variable))
or create a symbolic link to the executable in a directory already on `$PATH`.

On clusters like
[Comet](https://www.sdsc.edu/news/2021/PR20210419_water_cycle.html)
or [Expanse](https://www.sdsc.edu/services/hpc/expanse/index.html),
check whether Julia is installed as a module. If the module is named `julia`,
run `module load julia` to use it. If Julia is unavailable, you should either
install it yourself or contact your system administrator.

See [Installation Guide](@ref) for more information.

## Julia starts slowly

First, we recommend downloading the latest version of Julia using Juliaup. Usually, the
latest version has the best performance.

For simple, one-time tasks in Julia, you can start the Julia REPL with

```bash
julia --compile=min
```

to minimize compilation or

```bash
julia --optimize=0
```

to minimize optimizations. Or you could make a system image and run with

```bash
julia --sysimage custom-image.so
```

See [Fredrik Ekre's talk](https://youtu.be/IuwxE3m0_QQ?t=313) for details.
