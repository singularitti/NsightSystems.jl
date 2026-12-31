# Analyzing reports

To find out where GPU time went, start with a trace. A summary ranks
operations by their total duration. A timeline shows which of them ran
concurrently. An existing summary has already discarded the start times
needed to reconstruct those overlaps.

## Choose an input

| What you have | What to call |
| --- | --- |
| A formatted CUDA GPU trace, API trace, or timing summary | `load_trace(table)`, `load_api_trace(table)`, or `load_summary(table)` |
| Individual exported database tables | Use `Report(tables)` with a named tuple or pass a named tuple or dictionary directly to `gpu_trace` |
| An existing SQLite export | Load SQLite.jl and call `Report("capture.sqlite")` or `open_report(f, path)` on Julia 1.9 or later |

The analysis runs in Julia using Tables.jl, Unitful.jl and Statistics.
The timeline is a RecipesBase.jl plot recipe. Load Plots.jl to display
it or save it to a file. SQLite.jl is optional and uses its
bundled SQLite library for file access. No code invokes the `nsys` or
`sqlite3` commands, calls Python, or loads NVIDIA's database extensions.
The package does not decode raw `.nsys-rep` or `.qdrep` captures.
If you have a native capture, choose **File → Export** in the Nsight Systems
app and select SQLite. The Julia package can then list the exported tables
and analyze the recorded events.

## Formatted tables

Supply any Tables.jl source, including a vector of named tuples. For CSV
files, add CSV.jl to the environment and pass a single report with its
column headings as the first row.

```julia
using NsightSystems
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

## Measuring CPU and GPU utilization

First check `propertynames(report.tables)`. The available measurements
depend on what the profiler recorded. An export may contain scheduling
events and kernels with no hardware counters, or only the counters.

| Question | Required data | Result | Plot |
| --- | --- | --- | --- |
| When was a recorded thread running on each CPU? | `SCHED_EVENTS` | `cpu_utilization(report)` | `cpuutilplot(report)` |
| When did kernels run on a GPU? | `CUPTI_ACTIVITY_KIND_KERNEL` | `gpu_time_utilization(report)` | `gputimeutilplot(report)` |
| How active were GPU execution units and memory? | `GPU_METRICS` and `TARGET_INFO_GPU_METRICS`, or legacy GPU metrics events | `gpu_utilization(report)` | `gpuutilplot(report)` |

CPU results include `busy_time`, `observed_time` and bin `duration`. Divide
confirmed non-idle time by the **whole** bin duration to get `utilization`.
With partial scheduling coverage this fraction is a lower bound. Bins
with no confirmed intervals have `missing` utilization. The idle thread
contributes to observed time only. Inspect `cpu_trace(report)` for switches.

The following example aligns two plots on the same time interval. Use
an interval inside the capture, with Unitful time units.

```julia
using NsightSystems
using SQLite, Plots
using Unitful: ms

report = Report("capture.sqlite")
span = (20ms, 80ms)
cpu = cpu_utilization(report; bins=120, window=span)
kernel_time = gpu_time_utilization(report; bins=120, window=span)
panel = plot(cpuutilplot(cpu), gputimeutilplot(kernel_time);
             layout=(2, 1), link=:x, size=(980, 650))
savefig(panel, "activity.pdf")
```

CPU and kernel time fractions are multiplied by 100 for display.
Sampled GPU counters already use percentages. A high GPU Active value
can coincide with low average streaming multiprocessor (SM) activity.
The hardware map shows the separate GPU Active, SM Active, SM Issue,
Tensor Active, DRAM Read and DRAM Write readings when available.
An absent sample is left blank. To inspect all recorded counter names
and units, including counters outside this set, use the raw samples.

```julia
samples = gpu_metrics(report)
if !isempty(samples)
    counters = gpu_metric_summary(samples)
    usage = gpu_utilization(samples; bins=100)
    if !isempty(usage)
        savefig(gpuutilplot(usage), "counters.pdf")
    end
end
```

For reports with both counters and CUDA events, use
`gpu_metric_summary(report; per_kernel=true)` or
`gpu_metric_summary(report; per_projected_nvtx=true)`. These group samples
by their GPU and the half-open time range of each instance. Overlapping
instances each contribute their samples. Statistics are computed from
the pooled samples. A launch shorter than the sampling interval may have
no measurements.

## Overlap and GPU activity

In this example the kernels run for a total of 210 μs. They overlap for
75 μs, so at least one kernel runs for 135 μs of the 215 μs window.
The copy operations consume the remaining 80 μs.

```@example timeline
using NsightSystems
using Plots

gpu = load_trace([
    (Start="0 us",   Duration="55 us",  Device="GPU (0)", Ctx=1, Strm=1, Name="[CUDA memcpy HtoD]"),
    (Start="55 us",  Duration="120 us", Device="GPU (0)", Ctx=1, Strm=1, Name="stencil<float, 4>"),
    (Start="100 us", Duration="90 us",  Device="GPU (0)", Ctx=1, Strm=2, Name="init"),
    (Start="190 us", Duration="25 us",  Device="GPU (0)", Ctx=1, Strm=1, Name="[CUDA memcpy DtoH]"),
]; pid=22)
gputimelineplot(gpu)
```

```@example timeline
summary = gpu_summary(gpu)
busy = only(gpu_time_utilization(gpu; bins=1))
(get_total_time(summary, CUDA_KERNEL), busy.busy_time, busy.utilization)
```

The default utilization is kernel busy time divided by bin width. It
measures time covered by kernels and says nothing about how many GPU cores
were occupied. Use `cumulative=true` to count every concurrent kernel. That
fraction can exceed 1. `gpu_gaps` counts both kernels and memory operations
as activity and makes no adjustment for profiler overhead.

When comparing `gpu_time_utilization` with NVIDIA's `cuda_gpu_time_util_map`,
check the start time, end time and bin width. Julia divides the window into
equal parts, including fractional nanoseconds. The Nsight Systems 2026.6.1
Python recipe rounds the width up to a whole nanosecond and reports
percentages to one decimal place. A shift in the bin edges can move part of
a kernel into an adjacent bin even when the total busy time agrees.

Each stream has a separate row. Concurrent operations in one stream are
stacked, and short bars can show their operation names on backends that
support hover. Use Unitful times for the endpoints of a display window.
The recipe accepts Plots.jl attributes including `title` and `size`.

```julia
using Plots
using Unitful: μs

timeline = gputimelineplot(gpu; window=(50μs, 200μs), size=(1000, 300))
savefig(timeline, "timeline.pdf")
```

The four RecipesBase functions end in `plot`. Each also has a `!` form.
For example, `gputimelineplot!(plot, gpu)` adds a timeline to an existing plot.
Use `timeline_width` to change the default width in pixels or `size` to
specify both dimensions.

## Exported database tables

For a SQLite export, inspect the table names and access raw columns by
name. The following example uses the kernel table. Matching launches
also requires the CUDA runtime table (`CUPTI_ACTIVITY_KIND_RUNTIME`)
and `StringIds` to resolve numeric API name IDs.

```julia
using NsightSystems
using SQLite
using Plots

report = Report("capture.sqlite")
propertynames(report.tables)
starts = report.tables.CUPTI_ACTIVITY_KIND_KERNEL.start
summary = kernel_summary(report)
gpu = gpu_trace(report; name=:base)
timeline = gputimelineplot(gpu)

api = api_trace(report)
launches = kernel_execution_trace(api, gpu)
timings = kernel_execution_summary(launches)
```

The first read of each table materializes and caches all its columns as a
Tables.jl column table. The report keeps no database connection open.
Keep the file available and unchanged so later reads match the cached data.
The analysis functions compute their results on each call. Pass `report`
directly for the default kernel names, or reuse `gpu` across functions
to keep the `:base` names selected above.

For tables already loaded in Julia, `Report` stores the named tuple's
tables by reference. Use the original table names and numeric IDs.
Times in these tables are nanoseconds.

```julia
tables = (CUPTI_ACTIVITY_KIND_KERNEL=kernel_table, StringIds=string_table)
report = Report(tables)
gpu = gpu_trace(report; name=:base)
```

To stream rows without caching whole tables, use `open_report`. The callback
receives a query-only `SQLite.DB`. Materialize any results you want to keep
before the connection closes when the callback exits.

```julia
gpu, api = open_report("capture.sqlite") do db
    gpu_trace(db), api_trace(db)
end
launches = kernel_execution_trace(api, gpu)
timings = kernel_execution_summary(launches)
```

The table list includes every table in the export, even those without a
dedicated analysis function. The GPU timeline shows CUDA kernels and
memory operations by stream. The utilization plots above show their
time coverage or the separately recorded CPU and GPU counters.

Both launch functions accept native records, named-tuple rows, column
tables and DataFrames with the same columns. For example,
`kernel_execution_trace(Tables.columntable(api), Tables.rowtable(gpu))`
produces the same matches after loading Tables.jl.

The kernel and API traces are joined by correlation ID and packed process
key, which retains host information. Queue time runs from the API return
to the kernel start. If they coincide, the duration is zero. If the kernel
starts earlier, the queue interval is missing and excluded from queue
statistics. Total time ends at the later of the API return and kernel end.

## Available analyses

Each Julia function accepts a `Report` directly. The last column shows
the inputs you can use when you already have the relevant tables or traces.

| NVIDIA report or recipe | Julia function | Other inputs |
| --- | --- | --- |
| `cuda_gpu_trace` | `gpu_trace` | Exported tables or database |
| `cuda_api_trace` | `api_trace` | Exported tables or database |
| `cuda_gpu_sum` | `gpu_summary` | GPU trace |
| `cuda_gpu_kern_sum` | `kernel_summary` | GPU trace |
| `cuda_gpu_kern_gb_sum` | `kernel_grid_block_summary` | GPU trace |
| `cuda_gpu_kern_hist` | `kernel_histogram` | GPU trace |
| `cuda_gpu_mem_size_sum` | `memory_size_summary` | GPU trace |
| `cuda_gpu_mem_time_sum` | `memory_time_summary` | GPU trace |
| `cuda_api_sum` | `api_summary` | CUDA API trace |
| `cuda_api_gpu_sum` | `api_gpu_summary` | CUDA API and GPU traces |
| `cuda_kern_exec_trace` | `kernel_execution_trace` | CUDA API and GPU traces |
| `cuda_kern_exec_sum` | `kernel_execution_summary` | Matched launches |
| `cuda_gpu_time_util_map` | `gpu_time_utilization` | GPU trace |
| `gpu_gaps` | `gpu_gaps` | GPU trace |
| `nvtx_sum` | `nvtx_summary` | Exported tables or database |
| `osrt_sum` | `os_runtime_summary` | Exported tables or database |
| `mpi_event_trace` | `mpi_event_trace` | Exported tables or database |
| `mpi_event_sum` | `mpi_event_summary` | Exported tables or database |
| `mpi_msg_size_sum` | `mpi_message_size_summary` | Exported tables or database |

Time summaries divide each group's duration by the sum of the included
durations. They retain overlapping calls, use sample standard deviation
(zero for a single observation), and return zero fractions if the total is
zero. They keep full precision instead of rounding for terminal display.
The CUDA time summaries include zero-duration calls. `kernel_histogram`
returns one sample per positive kernel duration for binning in Julia.
Formatted reports may have already rounded their times or byte counts.

Use `kernel_histogram(report; include_zero=true)` for the newer distribution
including zero-duration launches. `kernel_duration_summary(report)` computes
the median, 95th percentile, maximum and 95th-percentile-to-median ratio.

### Additional SQLite analyses

The tables below map the installed Nsight Systems 2026.6.1 analysis names to
their Julia counterparts. Each operates on a single export. They describe
analysis coverage, without implying identical CLI options, notebook output,
or numerical equivalence for every version. Pass the report as the first
argument. Pacing functions for kernels and NVTX also take a name.

| NVIDIA analysis | Julia function | Data or scope |
| --- | --- | --- |
| `gpu_metric_util_map` | `gpu_utilization` | Sampled hardware percentages |
| `gpu_metric_util_sum` | `gpu_metric_summary` | GPU counters, optionally grouped by kernel or NVTX label |
| `cuda_gpu_kern_pace` | `kernel_pace` | Successive launches with the same short name |
| `cuda_green_context_sum` | `green_context_summary` | Green context metadata |
| `um_cpu_page_faults_sum` | `unified_memory_cpu_page_fault_summary` | CPU faults by instruction and source |
| `um_sum` | `unified_memory_summary` | Page faults and migrations by address |
| `um_total_sum` | `unified_memory_total_summary` | Fault and byte totals |
| `syscall_sum` | `syscall_summary` | Completed system calls |
| `openmp_sum` | `openmp_summary` | OpenMP event tables |
| `openacc_sum` | `openacc_summary` | OpenACC event tables |
| `nvtx_pushpop_trace` | `nvtx_push_pop_trace` | Nested ranges, children and self time |
| `nvtx_pushpop_sum` | `nvtx_push_pop_summary` | Push/pop ranges |
| `nvtx_startend_sum` | `nvtx_start_end_summary` | Start/end ranges |
| `nvtx_gpu_proj_trace` | `nvtx_gpu_projection_trace` | GPU work launched within NVTX ranges |
| `nvtx_gpu_proj_sum` | `nvtx_gpu_projection_summary` | Projected range statistics |
| `nvtx_kern_sum` | `nvtx_kernel_summary` | Kernel membership in NVTX ranges |
| `nvtx_pace` | `nvtx_pace` | Successive named ranges |
| `nvtx_gpu_proj_pace` | `nvtx_gpu_projection_pace` | Successive projected ranges |
| `nvtx_cpu_topdown` | `nvtx_cpu_topdown` | Arm CPU performance counters inside push/pop ranges |

NVTX projection matches same-thread runtime calls contained in each range
to GPU operations using their process and correlation IDs. It does not
expand CUDA graph metadata. CPU top-down analysis requires scheduling
events, Arm CPU metadata and performance monitoring unit samples from a
supported core model on one machine and VM.

### Communication, network and storage

| NVIDIA analysis | Julia function | Data or scope |
| --- | --- | --- |
| `mpi_sum` | `mpi_summary` | MPI times grouped by resolved operation |
| `mpi_gpu_time_util_map` | `mpi_gpu_time_utilization` | MPI and kernel coverage and overlap |
| `ucx_gpu_time_util_map` | `ucx_gpu_time_utilization` | UCX and kernel coverage and overlap |
| `nccl_sum` | `nccl_summary` | Legacy and payload-based NCCL ranges |
| `nccl_gpu_proj_sum` | `nccl_gpu_projection_summary` | GPU work attributed to NCCL |
| `nccl_gpu_overlap_trace` | `nccl_gpu_overlap_trace` | Communication and compute intervals |
| `nccl_gpu_time_util_map` | `nccl_gpu_time_utilization` | Communication kernel coverage |
| `nccl_pace` | `nccl_pace` | Repeated collectives |
| `nccl_straggler` | `nccl_straggler_trace` | Timing across recorded ranks |
| `network_congestion` | `network_congestion` | NIC and switch congestion |
| `network_sum` | `network_summary` | NIC and switch metrics |
| `network_traffic_map` | `network_traffic_map` | Traffic by device and bin |
| `network_map_aws` | `network_map_aws` | AWS RDMA counters |
| `nvlink_sum` | `nvlink_summary` | Positive NVLink samples |
| `storage_util_map` | `storage_utilization_map` | NVTX storage and S3 counter samples |
| `file_access_sum` | `file_access_summary` | Read/write totals by file descriptor |
| `s3_access_sum` | `s3_access_summary` | Object operations from S3 NVTX payloads |

`nccl_trace(report)` exposes decoded NCCL events. Only ranks recorded
together can be compared here. File and S3 summaries omit the upstream
notebook's per-event NVTX correlations. JSON.jl parses event payloads
in Julia.

### Graphics and video

| NVIDIA analysis | Julia function | Data or scope |
| --- | --- | --- |
| `dx11_pix_sum` | `dx11_pix_summary` | Direct3D 11 PIX CPU ranges |
| `dx12_pix_sum` | `dx12_pix_summary` | Direct3D 12 PIX CPU ranges |
| `dx12_gpu_marker_sum` | `dx12_gpu_marker_summary` | Direct3D 12 GPU markers |
| `opengl_khr_gpu_range_sum` | `opengl_khr_gpu_range_summary` | GPU KHR ranges |
| `opengl_khr_range_sum` | `opengl_khr_range_summary` | CPU KHR ranges |
| `vulkan_api_trace` | `vulkan_api_trace` | Vulkan calls and thread metadata |
| `vulkan_api_sum` | `vulkan_api_summary` | Completed Vulkan calls |
| `vulkan_gpu_marker_sum` | `vulkan_gpu_marker_summary` | GPU markers |
| `vulkan_marker_sum` | `vulkan_marker_summary` | CPU markers |
| `nvvideo_api_sum` | `nvvideo_api_summary` | Video API calls |
| `wddm_queue_sum` | `wddm_queue_summary` | DMA and queue packets |
| `gpu_vram_usage_trace` | `gpu_vram_usage_trace` | VRAM usage, budget and commitment counters |
| `gfx_api_analysis` | `gfx_api_analysis` | API calls and groups of calls |
| `gfx_frame_analysis` | `gfx_frame_analysis` | Frame durations, slow episodes and baseline |
| `gfx_hotspot` | `gfx_hotspot` | Frame selection and CPU activity |

Use `cpu_frames(report)` to inspect presentation intervals. Graphics analyses
cover recorded frame markers, CPU samples and confirmed scheduled time.
They omit the vendor viewer, wake-stack and wait-state attribution, and
per-resource VRAM lifetimes.

### Performance diagnostics

| NVIDIA rule | Julia function | What it checks |
| --- | --- | --- |
| `cuda_api_sync` | `api_synchronizations` | Device and stream waits |
| `cuda_memcpy_async` | `asynchronous_memcpy` | Asynchronous copies involving pageable memory |
| `cuda_memcpy_sync` | `synchronous_memcpy` | Blocking copies |
| `cuda_memset_sync` | `synchronous_memset` | Blocking sets |
| `dx12_mem_ops` | `dx12_memory_operations` | Direct3D 12 memory operations |
| `gpu_gaps` | `gpu_gap_diagnostics` | Gaps after accounting for recorded profiler overhead |
| `gpu_time_util` | `low_gpu_utilization` | Low summed GPU activity in time chunks |

These functions return candidate events for inspection. Use `rows=-1` to
retain every match and the optional `nvtx` argument to select a completed
range. In contrast to kernel busy time, the utilization rule sums
concurrent operations, so its percentage can exceed 100.

The upstream `diff` recipe reads precomputed results from two runs.
It is outside this single-export interface, as are distributed execution,
automatic conversion of native captures and notebook generation.

See [Trace and utilization reference](@ref) for the report reader, CPU
scheduling, GPU activity, hardware counters and plotting. See
[Additional analyses and diagnostics](@ref) for the other event families
and diagnostic rules.
