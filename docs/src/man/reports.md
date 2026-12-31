```@meta
CurrentModule = NsightSystems
```

# Analyzing reports

```@contents
Pages = ["reports.md"]
Depth = 2:2
```

## Choosing an input

What information do you need from the capture? If you want to find the
most expensive kernels, a timing summary may suffice. To find out when
two kernels overlapped, you need their start times and durations.

| Input | How to read it |
| :--- | :--- |
| SQLite export | [`Report`](@ref) or [`open_report`](@ref) with SQLite.jl |
| Named tuple of exported tables | `Report(tables)` |
| Formatted CUDA GPU or API trace | [`load_trace`](@ref) or [`load_api_trace`](@ref) |
| Formatted timing summary | [`load_summary`](@ref) |

!!! note
    NsightSystems cannot open native `.nsys-rep` or `.qdrep` captures.
    For a native capture, open it in Nsight Systems, choose **File → Export**,
    and select SQLite. Copy the SQLite file to the machine on which you
    want to run Julia. The analysis requires neither Python nor the `nsys`
    command. SQLite.jl provides the SQLite library.

## Opening an SQLite export

Load SQLite.jl to enable the package extension on Julia 1.9 or later.
Replace `"capture.sqlite"` with the name of your export.

```julia
using NsightSystems, SQLite

report = Report("capture.sqlite")
propertynames(report.tables)
```

The table names depend on what was recorded. For example, when the
export contains CUDA kernel events, you can inspect the column names and
the raw start times as follows.

```julia
kernels = report.tables.CUPTI_ACTIVITY_KIND_KERNEL
propertynames(kernels)
kernels.start
```

Reading the first column of an SQLite table loads and caches all its
columns. Other tables remain on disk until you access them. The report
keeps no database connection open. Keep the file available and unchanged
while you use the report.

Use a function to obtain a trace or a summary. If you need the short
kernel names in several analyses, read the trace once and reuse it.

```julia
trace = gpu_trace(report; name=:base)
summary = kernel_summary(trace)
busy = gpu_time_utilization(trace; bins=100)
```

The default name is `:demangled`. You can also request `:mangled`.
When the preferred name is unavailable, [`gpu_trace`](@ref) tries the
other recorded names.

## Choosing an analysis

| If the export contains | You can examine | Plot |
| :--- | :--- | :--- |
| `SCHED_EVENTS` | [`cpu_utilization`](@ref) | [`cpuutilplot`](@ref) |
| `CUPTI_ACTIVITY_KIND_KERNEL` | [`gpu_time_utilization`](@ref) | [`gputimeutilplot`](@ref) |
| CUDA kernels, memory copies, or memory sets | [`gpu_trace`](@ref) | [`gputimelineplot`](@ref) |
| `GPU_METRICS` and `TARGET_INFO_GPU_METRICS` | [`gpu_utilization`](@ref) | [`gpuutilplot`](@ref) |

Some older exports store GPU metrics in `GENERIC_EVENTS`. You can inspect
all resolved samples with [`gpu_metrics`](@ref). An export can contain
hardware samples without any kernel events, or vice versa.

See [Definitions and conventions](@ref) for the units and time intervals
used by each analysis. If you are familiar with `nsys stats` or
`nsys recipe`, see [NVIDIA reports and recipes](@ref).

## Working with tables in memory

You can also supply a named tuple of tables. Each key is the original
name of an export table. Each value is a Tables.jl source. For example,
the kernel table below refers to two entries in `StringIds`.

```@repl tables
using NsightSystems, DataFrames
strings = [(id=1, value="reduce"), (id=2, value="scale")];
kernels = [
    (; start=1000, :end => 4000, shortName=1, deviceId=0),
    (; start=2000, :end => 3000, shortName=2, deviceId=0),
];
tables = (StringIds=strings, CUPTI_ACTIVITY_KIND_KERNEL=kernels);
report = Report(tables)
propertynames(report.tables)
report.tables.CUPTI_ACTIVITY_KIND_KERNEL === kernels
trace = gpu_trace(report);
DataFrame(trace)[:, [:operation, :start_time, :duration]]
```

We use `:end => 4000` because `end` is a Julia keyword. The report
retains the supplied tables by reference. Reading `report.tables` gives
you the original values. The trace resolves the names and attaches
units to the timestamps.

The same Tables.jl interface works for summaries. For instance, the
following two expressions extract the total times and show a selection of
columns in a DataFrame.

```@repl tables
using Tables
summary = kernel_summary(trace);
Tables.columntable(summary).total_time
DataFrame(summary)[:, [:operation, :instances, :total_time, :time_fraction]]
```

## Reading tables without caching them

[`open_report`](@ref) passes a read-only SQLite connection to a function
and closes the connection when the function returns or throws an error.
For example, you can read the GPU operations and the CUDA runtime calls
from the same export.

```julia
using NsightSystems, SQLite

gpu, api = open_report("capture.sqlite") do db
    gpu_trace(db), api_trace(db)
end
launches = kernel_execution_trace(api, gpu)
```

Materialize any rows you need inside the `do` block. The traces above
own their data and can be used after the connection closes.

!!! details "Trying both readers with the tables above"
    This example writes the two in-memory tables to a temporary SQLite
    file. Both readers give the same trace.

    ```@example tables
    using SQLite
    mktempdir() do dir
        path = joinpath(dir, "capture.sqlite")
        db = SQLite.DB(path)
        try
            for (name, table) in pairs(tables)
                SQLite.load!(table, db, string(name))
            end
        finally
            close(db)
        end
        saved = Report(path)
        @assert saved.tables.CUPTI_ACTIVITY_KIND_KERNEL.start == [1000, 2000]
        cached = gpu_trace(saved)
        streamed = open_report(gpu_trace, path)
        @assert isequal(Tables.rowtable(cached), Tables.rowtable(trace))
        @assert isequal(Tables.rowtable(cached), Tables.rowtable(streamed)) # hide
        [e.operation for e in streamed]
    end
    ```

## Reading a formatted report

For CSV input, use CSV.jl to read a single table with its column headings
in the first row. Choose the loader that corresponds to the exported
report.

```julia
using NsightSystems, CSV

gpu = load_trace(CSV.File("cuda_gpu_trace.csv"))
api = load_api_trace(CSV.File("cuda_api_trace.csv"))
reported = load_summary(CSV.File("cuda_gpu_sum.csv"))
kernels = load_summary(CSV.File("cuda_gpu_kern_sum.csv"); category=CUDA_KERNEL)
```

Supply a `category` when the report has no `Category` column. The loader
converts a `Time (%)` value of 25 into `time_fraction = 0.25`. Formatted
values may already have been rounded.

A formatted GPU trace may omit process IDs. If you know that every row
belongs to one process, supply its ID with `load_trace(table; pid=42)`.
For multiple processes or hosts, use the original SQLite tables. See
[Matching API calls to kernels](@ref).
