# Analyzing reports

To find out where GPU time went, start with a trace. A summary ranks
operations by their total duration. A timeline shows which of them ran
concurrently. An existing summary has already discarded the start times
needed to reconstruct those overlaps.

## Choose an input

| What you have | What to call |
| --- | --- |
| A formatted CUDA GPU trace, API trace, or timing summary | `load_trace(table)`, `load_api_trace(table)`, or `load_summary(table)` |
| Individual exported database tables | Pass a named tuple or dictionary keyed by table name to a report function such as `cuda_gpu_trace(source)` |
| An existing SQLite export | Load SQLite.jl and call `open_report(f, path)` on Julia 1.9 or later |

The analysis runs in Julia using Tables.jl, Unitful.jl and Statistics.
The timeline is a RecipesBase.jl plot recipe. Load Plots.jl to display
it or save it to a file. SQLite.jl is optional and uses its
bundled SQLite library for file access. No code invokes the `nsys` or
`sqlite3` commands, calls Python, or loads NVIDIA's database extensions.
The package does not decode raw `.nsys-rep` or `.qdrep` captures.

## Formatted tables

Supply any Tables.jl source, including a vector of named tuples. For CSV
files, add CSV.jl to the environment and pass a single report with its
column headings as the first row.

```julia
using NsightSystems.Recipes
using CSV

gpu = load_trace(CSV.File("cuda_gpu_trace.csv"))
api = load_api_trace(CSV.File("cuda_api_trace.csv"))
reported = load_summary(CSV.File("cuda_gpu_sum.csv"))
kernels = load_summary(CSV.File("cuda_gpu_kern_sum.csv"); category=CUDA_KERNEL)
```

The loaders accept time units in headings such as `Start (ns)` or in cells
such as `12.5 us`. Bare numeric times are nanoseconds. The trace stores
start times and durations in Unitful nanoseconds. This changes the display
units of older `TraceEvent` values. Unitful can still convert them to any
time unit. A displayed `Time (%)` value of 25 becomes `time_fraction = 0.25`.

If a GPU trace lacks process IDs, the timeline, gap and utilization
functions group its rows by device with a missing process key. For a known
single-process trace, specify the process ID with `load_trace(table; pid=42)`
before matching API calls to kernels. Use the exported tables for captures
with multiple processes or hosts.

## Overlap and GPU activity

In this example the kernels run for a total of 210 μs. They overlap for
75 μs, so at least one kernel runs for 135 μs of the 215 μs window.
The copy operations consume the remaining 80 μs.

```@example timeline
using NsightSystems.Recipes
using Plots

gpu = load_trace([
    (Start="0 us",   Duration="55 us",  Device="GPU (0)", Ctx=1, Strm=1, Name="[CUDA memcpy HtoD]"),
    (Start="55 us",  Duration="120 us", Device="GPU (0)", Ctx=1, Strm=1, Name="stencil<float, 4>"),
    (Start="100 us", Duration="90 us",  Device="GPU (0)", Ctx=1, Strm=2, Name="init"),
    (Start="190 us", Duration="25 us",  Device="GPU (0)", Ctx=1, Strm=1, Name="[CUDA memcpy DtoH]"),
]; pid=22)
gputimeline(gpu)
```

```@example timeline
summary = cuda_gpu_sum(gpu)
busy = only(cuda_gpu_time_util_map(gpu; bins=1))
(get_total_time(summary, CUDA_KERNEL), busy.busy_time, busy.utilization)
```

The default utilization is kernel busy time divided by bin width. It
measures time covered by kernels and says nothing about how many GPU cores
were occupied. Use `cumulative=true` to count every concurrent kernel. That
fraction can exceed 1. Gap detection counts both kernels and memory operations
as activity and makes no adjustment for profiler overhead.

Each stream has a separate row. Concurrent operations in one stream are
stacked, and short bars can show their operation names on backends that
support hover. Use Unitful times for the endpoints of a display window.
The recipe accepts Plots.jl attributes including `title` and `size`.

```julia
using Plots
using Unitful: μs

timeline = gputimeline(gpu; window=(50μs, 200μs), size=(1000, 300))
savefig(timeline, "timeline.pdf")
```

The existing `gpu_timeline(gpu; width=1000)` entry point also uses the
recipe and returns the plotting backend's plot object.

## Exported database tables

Use the original table names and numeric IDs. Times in these tables are
nanoseconds. For example, if the kernel and string tables are already loaded
in Julia, construct the source directly.

```julia
tables = (CUPTI_ACTIVITY_KIND_KERNEL=kernel_table, StringIds=string_table)
gpu = cuda_gpu_trace(tables; name=:base)
```

For a SQLite file, the connection is set to query-only mode and closes as
the callback exits. Return the materialized results you want to keep.

```julia
using NsightSystems.Recipes
using SQLite

gpu, api = open_report("capture.sqlite") do db
    cuda_gpu_trace(db), cuda_api_trace(db)
end
launches = cuda_kern_exec_trace(api, gpu)
timings = cuda_kern_exec_sum(launches)
```

Both launch functions accept native records, named-tuple rows, column
tables and DataFrames with the same columns. For example,
`cuda_kern_exec_trace(Tables.columntable(api), Tables.rowtable(gpu))`
produces the same matches after loading Tables.jl.

The kernel and API traces are joined by correlation ID and packed process
key, which retains host information. Queue time runs from the API return
to the kernel start. If they coincide, the duration is zero. If the kernel
starts earlier, the queue interval is missing and excluded from queue
statistics. Total time ends at the later of the API return and kernel end.

## Available analyses

| Input | Functions |
| --- | --- |
| GPU trace | `cuda_gpu_sum`, `cuda_gpu_kern_sum`, `cuda_gpu_kern_gb_sum`, `cuda_gpu_kern_hist`, `cuda_gpu_mem_time_sum`, `cuda_gpu_mem_size_sum` |
| GPU trace with timestamps | `gputimeline`, `gpu_timeline`, `gpu_gaps`, `cuda_gpu_time_util_map` |
| CUDA API trace | `cuda_api_sum` |
| CUDA API and GPU traces | `cuda_api_gpu_sum`, `cuda_kern_exec_trace` |
| Matched launches | `cuda_kern_exec_sum` |
| Exported tables or database | `cuda_gpu_trace`, `cuda_api_trace`, `nvtx_sum`, `osrt_sum`, `mpi_event_trace`, `mpi_event_sum`, `mpi_msg_size_sum` |

Time summaries divide each group's duration by the sum of the included
durations. They retain overlapping calls, use sample standard deviation
(zero for a single observation), and return zero fractions if the total is
zero. They keep full precision instead of rounding for terminal display.
The CUDA time summaries include zero-duration calls. The histogram data
includes only positive durations. Formatted reports may have already
rounded their times or byte counts.

These functions analyze one export at a time. They implement selected
report and recipe computations independently in Julia. Multi-file alignment,
notebook production, distributed execution and the remaining specialized
NVIDIA recipes are outside this interface.

## Function reference

```@autodocs
Modules = [NsightSystems.Recipes]
```
