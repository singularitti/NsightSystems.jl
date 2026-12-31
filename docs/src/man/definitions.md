```@meta
CurrentModule = NsightSystems
```

# Definitions and conventions

```@contents
Pages = ["definitions.md"]
Depth = 2:2
```

Suppose two kernels run for 120 μs and 90 μs. If they overlap for 75 μs,
how much time did the GPU spend running kernels? A timing summary gives
210 μs. The timeline shows that at least one kernel ran for only 135 μs.
Both values are useful. The choice depends on the question you want to
answer.

## Reports, traces, and summaries

A [`Report`](@ref) holds the raw tables of a single export. You can
inspect `report.tables` and read columns by their original names.

A *trace* contains one row per event. For instance, each [`TraceEvent`](@ref)
in a CUDA GPU trace gives the start time, duration, and name of an operation.
A *summary* groups events and gives statistics such as the number of calls
and their total duration. A summary alone cannot tell you which calls
overlapped.

The CUDA summaries use three operation categories.

| Category | Operations |
| :--- | :--- |
| `CUDA_API` | CUDA API calls on the CPU |
| `CUDA_KERNEL` | Kernels executed on the GPU |
| `MEMORY_OPER` | Memory copies and memory sets on the GPU |

For example, [`gpu_summary`](@ref) includes kernels and memory operations.
[`kernel_summary`](@ref) includes kernels only. The same kernel may have
different `time_fraction` values in the two summaries because the totals
differ.

## Time and units

Raw timestamps in an exported SQLite table are in nanoseconds. In a
formatted trace you can specify the unit in the column heading, e.g.,
`Start (ns)`, or in each cell, e.g., `"12.5 us"`. A number without a
unit denotes nanoseconds.

NsightSystems uses Unitful.jl to represent times. For example,

```@repl units
using NsightSystems
using Unitful: ns, μs, uconvert, ustrip
event = only(load_trace([(Start="2 us", Duration="500 ns", Name="scale")]));
event.start_time
end_time(event)
uconvert(μs, end_time(event))
ustrip(μs, event.duration)
```

Use `uconvert` to keep the unit and `ustrip` to get the numerical value
in a specified unit. Supply both endpoints of a time window as quantities,
e.g., `window=(500ns, 3μs)`. The endpoints refer to timestamps in the
trace. A plot may display elapsed time relative to the beginning of that
window.

## Total time and busy time

Let `e` be an event and `d(e)` its duration. The total time of a group of
events is the sum of their durations. [`get_total_time`](@ref) adds the
totals for the categories you select. It counts each concurrent operation
in full.

To measure busy time, choose a time interval `B` and clip each kernel to
that interval. [`gpu_time_utilization`](@ref) measures the length of the
union of the clipped intervals, separately for each process and device.
For the two kernels above, in a 215 μs window, we have

```math
T_{\mathrm{busy}} = (120 + 90 - 75)\,\mu\mathrm{s} = 135\,\mu\mathrm{s},
\qquad
U = \frac{135}{215} \simeq 0.628.
```

Here `U` is the fraction of the window covered by kernels. With
`cumulative=true` the numerator is the sum of the clipped durations.
This fraction can exceed one. Neither calculation includes memory copies.
See [Overlapping CUDA kernels](@ref) for the timeline.

## CPU and GPU utilization

| Quantity | Meaning of one result | Units |
| :--- | :--- | :--- |
| [`cpu_utilization`](@ref) | Confirmed non-idle time divided by bin duration for one logical CPU | Fraction |
| [`gpu_time_utilization`](@ref) | Kernel busy time divided by bin duration for one process and device | Fraction |
| [`gpu_utilization`](@ref) | Mean of the recorded samples for each hardware counter on one GPU | Percent |

The plots show all three quantities as percentages. A value of `0.25` in
`cpu_utilization` therefore appears as 25%. A value of `25` in the
`sm_active` column of `gpu_utilization` already means 25%.

A *bin* is one of the equal time intervals into which we divide a window.
The default window depends on the input. It spans the scheduling events,
the GPU trace including memory operations, or the hardware samples,
respectively. To compare two analyses, pass the same `window` and `bins`
to both.

!!! note
    NsightSystems retains fractional nanoseconds when dividing the window.
    The NVIDIA `cuda_gpu_time_util_map` recipe in Nsight Systems 2026.6.1
    rounds the bin width up to a whole nanosecond and displays percentages
    to one decimal place. With different bin edges, part of a kernel may
    fall in an adjacent bin even when the total busy time agrees.

## Missing observations

A recorded switch to the idle thread contributes to `observed_time` and
contributes zero to `busy_time`. When the scheduler records only part of
a bin, CPU utilization is a lower bound. If no running interval can be
confirmed, the result is `missing`.

For sampled GPU metrics, the first bin includes the beginning of the
window. A sample exactly on an interior edge belongs to the bin ending
there. Each sample has equal weight. A counter with no samples in a bin
has value `missing`. See [Sampled GPU counters](@ref) for an example.
