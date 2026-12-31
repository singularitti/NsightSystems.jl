```@meta
CurrentModule = NsightSystems
```

# Public API

## Contents

```@contents
Pages = ["public.md"]
Depth = 2:3
```

## Index

```@index
Pages = ["public.md", "analysis.md"]
```

## Public interface

```@repl
using NsightSystems
```

Start with [`Report`](@ref) for an export, or [`load_trace`](@ref) for a
formatted GPU trace. If you know the name of an NVIDIA analysis, see
[NVIDIA reports and recipes](@ref). For NVTX, communication, graphics,
and system events, see [Additional analyses and diagnostics](@ref).

### Types

The members of [`Category`](@ref) are `CUDA_API` for CUDA API calls,
`CUDA_KERNEL` for kernel executions, and `MEMORY_OPER` for copies and
memory sets. Use them to select the operations for [`get_total_time`](@ref).

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:type]
```

### Reading reports and traces

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["report.jl", "tables.jl", "cuda_gpu_trace.jl"]
```

### Timing and memory

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["cuda_gpu_sum.jl", "launches.jl", "intervals.jl"]
```

### CPU scheduling and GPU counters

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["cpu.jl", "gpu_metrics.jl"]
```

### Plots

Load Plots.jl to use these RecipesBase recipes. Each function accepts
a report or the corresponding analysis result. Use the `!` form to add
a series to an existing plot, as in `gputimelineplot!(p, trace)`.

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["timeline.jl", "utilization.jl"]
```
