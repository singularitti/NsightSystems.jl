export cuda_gpu_time_util_map, gpu_gaps

const GPUKey = Tuple{Union{Missing,Int64},String}
const TimeInterval = Tuple{Float64,Float64}

struct GPUGap <: ReportRow
    global_pid::Union{Missing,Int64}
    device::String
    start_time::Nanosecond
    duration::Nanosecond
end

@kwdef struct GPUUtilization <: ReportRow
    global_pid::Union{Missing,Int64}
    device::String
    start_time::Nanosecond
    duration::Nanosecond
    busy_time::Nanosecond
    utilization::Float64
end

function _gpu_intervals(trace; kernels_only=false)
    groups = Dict{GPUKey,Vector{TimeInterval}}()
    first_start, last_stop = Inf, -Inf
    for event in _report_rows(trace)
        start = Float64(ustrip(ns, event.start_time))
        duration = Float64(ustrip(ns, event.duration))
        stop = start + duration
        if !(isfinite(start) && isfinite(stop) && duration >= 0)
            throw(
                ArgumentError("GPU events must have finite times and nonnegative durations")
            )
        end
        first_start = min(first_start, start)
        last_stop = max(last_stop, stop)
        if !kernels_only || _category(event) == CUDA_KERNEL
            key = (event.global_pid, event.device)
            intervals = get!(Vector{TimeInterval}, groups, key)
            stop > start && push!(intervals, (start, stop))
        end
    end
    return groups, first_start, last_stop
end

function _merge_intervals!(intervals)
    isempty(intervals) && return intervals
    sort!(intervals)
    n = 1
    start, stop = first(intervals)
    for i in 2:length(intervals)
        next_start, next_stop = intervals[i]
        if next_start > stop
            intervals[n] = (start, stop)
            n += 1
            start, stop = next_start, next_stop
        else
            stop = max(stop, next_stop)
        end
    end
    intervals[n] = (start, stop)
    return resize!(intervals, n)
end

"""
    cuda_gpu_time_util_map(trace; bins=100, window=nothing, cumulative=false)

Divide the trace extent into equal-width bins and report kernel busy time for
each `(global_pid, device)` pair with recorded kernels. If supplied,
`window=(start, stop)` sets the bounds using Unitful times. Events are clipped
to those bounds.

The `utilization` column is the fraction of each bin occupied by kernels.
Overlapping kernels count once by default. With `cumulative=true`, their
times are added and utilization can exceed 1. Each row reports `start_time`,
`duration`, and `busy_time` in nanoseconds. Missing process IDs are grouped
together per device. A trace with no kernels yields an empty table, as does
a default window with zero duration.
"""
function cuda_gpu_time_util_map(trace; bins=100, window=nothing, cumulative=false)
    bins isa Integer && bins > 0 || throw(ArgumentError("bins must be a positive integer"))
    groups, start, stop = _gpu_intervals(trace; kernels_only=true)
    if window !== nothing
        if !(window isa Tuple && length(window) == 2)
            throw(ArgumentError("window must be a (start, stop) tuple of times"))
        end
        start, stop = map(time -> Float64(ustrip(ns, time)), window)
        if !(start < stop && isfinite(stop - start))
            throw(ArgumentError("window must have a finite, positive duration"))
        end
    end
    result = GPUUtilization[]
    (isempty(groups) || start >= stop) && return result
    span = stop - start
    isfinite(span) || throw(ArgumentError("trace must have a finite duration"))
    edges = range(0.0, span; length=bins + 1)
    busy = zeros(bins)
    for key in sort!(collect(keys(groups)))
        global_pid, device = key
        intervals = groups[key]
        cumulative || _merge_intervals!(intervals)
        fill!(busy, 0.0)
        for (event_start, event_stop) in intervals
            lo = max(0.0, event_start - start)
            hi = min(span, event_stop - start)
            lo < hi || continue
            first_bin = searchsortedlast(edges, lo)
            last_bin = searchsortedfirst(edges, hi) - 1
            for i in first_bin:last_bin
                busy[i] += min(hi, edges[i + 1]) - max(lo, edges[i])
            end
        end
        for i in 1:bins
            width = edges[i + 1] - edges[i]
            width > 0 || throw(ArgumentError("bins are too narrow for the selected window"))
            active = cumulative ? busy[i] : min(busy[i], width)
            push!(
                result,
                GPUUtilization(;
                    global_pid,
                    device,
                    start_time=(start + edges[i]) * ns,
                    duration=width * ns,
                    busy_time=active * ns,
                    utilization=active / width,
                ),
            )
        end
    end
    return result
end

"""
    gpu_gaps(trace; threshold=500ms)

Find gaps at least as long as the given Unitful `threshold` between CUDA GPU
operations on the same `(global_pid, device)` pair. Kernels and memory
operations both count as activity. Gaps before the first or after the last
operation are outside the observed intervals. This calculation uses the
recorded operations available in the trace, without adjusting for profiling
overhead.

Return rows with `global_pid`, `device`, `start_time`, and `duration`, with
times in nanoseconds, ordered by longest gap first. Missing process IDs are
grouped together per device.
"""
function gpu_gaps(trace; threshold=500ms)
    cutoff = Float64(ustrip(ns, threshold))
    if !(isfinite(cutoff) && cutoff >= 0)
        throw(ArgumentError("threshold must be finite and nonnegative"))
    end
    groups, _, _ = _gpu_intervals(trace)
    result = GPUGap[]
    for (key, intervals) in groups
        global_pid, device = key
        _merge_intervals!(intervals)
        for i in 2:length(intervals)
            stop = intervals[i - 1][2]
            gap = intervals[i][1] - stop
            if gap >= cutoff
                push!(result, GPUGap(global_pid, device, stop * ns, gap * ns))
            end
        end
    end
    return sort!(
        result; by=row -> (-row.duration, row.start_time, row.global_pid, row.device)
    )
end
