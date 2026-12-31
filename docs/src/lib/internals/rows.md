```@meta
CurrentModule = NsightSystems
```

# Report rows

```@contents
Pages = ["rows.md"]
Depth = 2:2
```

Many analyses return a vector of immutable records. Each record
represents one row. The vector implements the Tables.jl interface, so
you can inspect its schema even when a query returns no matches.

```@repl rows
using NsightSystems, Tables
trace = load_trace([(Start=0, Duration=8, Name="scale")]);
gaps = gpu_gaps(trace)
Tables.schema(gaps).names
```

Use properties such as `row.duration` or the Tables.jl interface when
working with results. The following types are internal to NsightSystems.
Their constructors are subject to change.

## CUDA launches, GPU counters, and diagnostics

```@autodocs
Modules = [NsightSystems]
Public = false
Order = [:type]
Pages = ["launches.jl", "gpu_metrics.jl", "diagnostics.jl"]
```

## Communication, memory, and I/O

```@autodocs
Modules = [NsightSystems]
Public = false
Order = [:type]
Pages = ["activity.jl", "nccl.jl", "network.jl", "system.jl", "file_access.jl"]
```

## Graphics and frames

```@autodocs
Modules = [NsightSystems]
Public = false
Order = [:type]
Pages = ["graphics.jl", "frames.jl"]
```
