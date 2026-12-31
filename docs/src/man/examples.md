```@meta
CurrentModule = NsightSystems
```

# Examples

```@contents
Pages = ["examples.md"]
Depth = 2:2
```

You can run each section independently. The first five examples use
illustrative tables. The last example uses your own SQLite export.

## Overlapping CUDA kernels

We first load a formatted GPU trace. The first operation copies data
from the host to the device. Two kernels then run on different streams.
A second copy transfers the result back to the host.

```@example timeline
using NsightSystems, Plots
using Unitful: μs

gpu = load_trace([
    (Start="0 us",   Duration="55 us",  Device="GPU (0)", Ctx=1, Strm=1, Name="[CUDA memcpy HtoD]"),
    (Start="55 us",  Duration="120 us", Device="GPU (0)", Ctx=1, Strm=1, Name="stencil"),
    (Start="100 us", Duration="90 us",  Device="GPU (0)", Ctx=1, Strm=2, Name="init"),
    (Start="190 us", Duration="25 us",  Device="GPU (0)", Ctx=1, Strm=1, Name="[CUDA memcpy DtoH]"),
]; pid=22)
gputimelineplot(gpu)
```

The two kernels overlap from 100 μs to 175 μs. Let us compare the sum of
their durations with the time during which at least one kernel ran.

```@repl timeline
summary = gpu_summary(gpu);
get_total_time(summary, CUDA_KERNEL)
get_total_time(summary, MEMORY_OPER)
busy = only(gpu_time_utilization(gpu; bins=1));
busy.busy_time
busy.utilization
```

The kernels account for 210 μs of work. They cover 135 μs of the 215 μs
trace, or about 62.8% of the elapsed time. To see where they ran, divide
the same interval into 43 bins of 5 μs each.

```@example timeline
@assert busy.busy_time == 135μs && busy.utilization ≈ 135 / 215 # hide
gputimeutilplot(gpu; bins=43)
```

To examine a shorter interval, use a pair of Unitful quantities. The
following commands save a figure with the first 50 μs and the last
15 μs of the trace omitted.

```julia
p = gputimelineplot(gpu; window=(50μs, 200μs), size=(1000, 300))
savefig(p, "timeline.pdf")
```

The timeline gives each stream a separate row. Overlapping operations
on the same stream occupy additional rows. On a backend that supports
hover labels, you can inspect the names of short operations as well.

## Matching API calls to kernels

How long did a kernel wait after the CPU returned from the launch
call? We can match the two traces by process and correlation ID.

```@repl launches
using NsightSystems, Tables, DataFrames
api = load_api_trace([
    (Start=0, Duration=4, Name="cudaLaunchKernel", Pid=4, Tid=7, CorrId=1),
    (Start=10, Duration=5, Name="cudaLaunchKernel", Pid=4, Tid=7, CorrId=2),
]);
gpu = load_trace([
    (Start=6, Duration=2, Name="scale", CorrId=1),
    (Start=11, Duration=4, Name="scale", CorrId=2),
]; pid=4);
launches = kernel_execution_trace(Tables.columntable(api), Tables.rowtable(gpu));
DataFrame(launches)[:, [:correlation_id, :queue_duration, :total_duration]]
```

The first call returns at 4 ns and its kernel starts at 6 ns. The second
kernel starts at 11 ns, while the CPU is still in the API call. There is
no separate queue interval for the second launch. Only the first launch
contributes to the queue statistics.

```@repl launches
stats = only(kernel_execution_summary(launches));
stats.kernel_time.count
stats.queue_time.count
stats.queue_time.average
```

A kernel starting exactly when the call returns has a queue time of zero.
The total duration extends from the beginning of the call to the later of
the API return and kernel completion. When working with a SQLite export,
`kernel_execution_trace(report)` uses the packed process ID, which retains
host information even when two hosts reuse a process ID.

## CPU scheduling

We have four scheduling transitions on CPU 2. The first thread runs
for 4 μs. The idle thread, whose thread ID is zero, then runs for 6 μs.
The recording contains no further scheduling information.

```@repl cpu
using NsightSystems, DataFrames
using Unitful: μs
switches = [
    (start=0,     cpu=2, isSchedIn=1, globalTid=3),
    (start=4000,  cpu=2, isSchedIn=0, globalTid=3),
    (start=4000,  cpu=2, isSchedIn=1, globalTid=0),
    (start=10000, cpu=2, isSchedIn=0, globalTid=0),
];
report = Report((SCHED_EVENTS=switches,));
cpu = cpu_utilization(report; bins=3, window=(0μs, 15μs));
DataFrame(cpu)[:, [:busy_time, :observed_time, :utilization]]
```

In the first 5 μs, the CPU was busy for 4 μs, so its utilization was 80%.
The second bin was entirely idle. The third bin has no observations.
We can plot the computed rows directly.

```@example cpu
using Plots
@assert isequal(getproperty.(cpu, :utilization), [0.8, 0.0, missing]) # hide
cpuutilplot(cpu)
```

With several logical CPUs, [`cpuutilplot`](@ref) produces a heat map with
one row per CPU. To inspect the individual transitions, use
[`cpu_trace`](@ref).

## Sampled GPU counters

A GPU can be active for most of a time interval even if relatively few
streaming multiprocessors (SMs) are active. We can compare the two
hardware counters when both were recorded.

```@repl metrics
using NsightSystems
using Unitful: μs
names = [
    (typeId=0, metricId=2, metricName="GPU Active [Throughput %]"),
    (typeId=0, metricId=10, metricName="SMs Active [Throughput %]"),
];
samples = [
    (timestamp=t, typeId=0, metricId=id, value=value)
    for (t, id, value) in [
        (1000, 2, 90), (1000, 10, 10),
        (2000, 2, 98), (2000, 10, 20),
        (3000, 2, 80), (3000, 10, 60),
        (4000, 2, 88), (4000, 10, 70),
    ]
];
report = Report((GPU_METRICS=samples, TARGET_INFO_GPU_METRICS=names));
metrics = gpu_metrics(report);
usage = gpu_utilization(metrics; bins=2, window=(0μs, 4μs));
[(r.gpu_active, r.sm_active) for r in usage]
```

The first bin includes the samples at 1 μs and 2 μs. Their mean values
are 94% for GPU Active and 15% for SMs Active. The heat map shows one
row for each sampled counter.

```@example metrics
using Plots
@assert first(usage).gpu_active == 94 && first(usage).sm_active == 15 # hide
gpuutilplot(usage)
```

To obtain statistics for all recorded counters, including those outside
the heat map, use [`gpu_metric_summary`](@ref).

```@repl metrics
[(r.metric, r.count, r.mean) for r in gpu_metric_summary(metrics)]
```

For an export containing both counters and kernel events, you can also
call `gpu_metric_summary(report; per_kernel=true)`. Use
`per_projected_nvtx=true` to group samples by projected NVTX range.
Each instance includes samples from its GPU at or after its start and
strictly before its end. A sample in two overlapping instances contributes
to both. An operation shorter than the sampling interval may have no
samples.

## Projecting an NVTX range onto the GPU

An NVIDIA Tools Extension (NVTX) range marks a region of application code.
Suppose the CPU launches a kernel inside the range `"step"` and finishes
the range before the kernel starts. Does the kernel still belong to that
step?

```@repl nvtx
using NsightSystems
process = Int64(7) << 24;
thread = process + 5;
ranges = [(; eventType=59, start=0, :end => 40, globalTid=thread, text="step")];
calls = [(; start=10, :end => 30, globalTid=thread, correlationId=1)];
kernels = [(; start=60, :end => 150, globalPid=process, correlationId=1, deviceId=0)];
report = Report((;
    NVTX_EVENTS=ranges,
    CUPTI_ACTIVITY_KIND_RUNTIME=calls,
    CUPTI_ACTIVITY_KIND_KERNEL=kernels,
));
step = only(nvtx_gpu_projection_trace(report));
(step.label, step.original_duration, step.start_time, step.duration)
```

The runtime call from 10 ns to 30 ns lies entirely inside the range
on the same thread. Its correlation ID identifies the GPU operation.
The CPU range lasts 40 ns and the projected range starts at 60 ns
and lasts 90 ns.

When several kernels belong to a range, the projection extends from the
first GPU start to the last completion, including any gaps. For separate
projections per device or stream, pass `group_by=:device` or
`group_by=:stream` to [`nvtx_gpu_projection_trace`](@ref).

## Comparing CPU and GPU activity in a capture

If your export contains both scheduler and CUDA kernel events, choose
a window inside the capture. The following example uses 120 bins of
0.5 ms each. Passing the same window to both analyses aligns their
time axes.

```julia
using NsightSystems, SQLite, Plots
using Unitful: ms

report = Report("capture.sqlite")
span = (20ms, 80ms)
cpu = cpu_utilization(report; bins=120, window=span)
gpu = gpu_time_utilization(report; bins=120, window=span)
p = plot(cpuutilplot(cpu), gputimeutilplot(gpu);
         layout=(2, 1), link=:x, size=(980, 650))
savefig(p, "activity.pdf")
```
