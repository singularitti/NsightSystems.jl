```@meta
CurrentModule = NsightSystems
```

# Additional analyses and diagnostics

```@contents
Pages = ["analysis.md"]
Depth = 2:2
```

These functions work on a single export. Check the table names with
`propertynames(report.tables)` before choosing an analysis. See
[Public API](@ref) for the report reader, traces, timing summaries,
and utilization functions.

## NVTX ranges and CPU performance counters

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["ranges.jl", "projection.jl", "topdown.jl"]
```

## Communication and pacing

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["mpi.jl", "nccl.jl", "activity.jl"]
```

## System, network, and file access

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["system.jl", "network.jl", "file_access.jl"]
```

## Graphics and frames

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["graphics.jl", "frames.jl"]
```

## Performance diagnostics

```@autodocs
Modules = [NsightSystems]
Private = false
Order = [:function]
Pages = ["diagnostics.jl"]
```
