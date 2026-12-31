export kernel_execution_trace, kernel_execution_summary

"""
A CUDA runtime call matched to a kernel launch. Times are in nanoseconds.
The queue interval is missing when the kernel started before the API returned.
"""
Base.@kwdef struct Launch <: ReportRow
    global_pid::Int64
    pid::Int64
    tid::Union{Missing,Int64}
    device::String
    correlation_id::Int64
    api::String
    kernel::String
    grid::LaunchDims
    block::LaunchDims
    api_start::Nanosecond
    api_duration::Nanosecond
    queue_start::Union{Missing,Nanosecond}
    queue_duration::Union{Missing,Nanosecond}
    kernel_start::Nanosecond
    kernel_duration::Nanosecond
    total_duration::Nanosecond
end

struct LaunchCall
    pid::Union{Missing,Int64}
    tid::Union{Missing,Int64}
    operation::String
    start_time::Nanosecond
    duration::Nanosecond
end

struct LaunchGroup
    global_pid::Int64
    tid::Union{Missing,Int64}
    device::String
    api::String
    kernel::String
end

_launch_group_key(group::LaunchGroup) =
    (group.global_pid, group.tid, group.device, group.api, group.kernel)

Base.isequal(a::LaunchGroup, b::LaunchGroup) =
    isequal(_launch_group_key(a), _launch_group_key(b))

Base.hash(group::LaunchGroup, h::UInt) = hash(_launch_group_key(group), h)

struct LaunchTimes
    pid::Int64
    total_duration::Nanosecond
    api_duration::Nanosecond
    queue_duration::Union{Missing,Nanosecond}
    kernel_duration::Nanosecond
end

Base.@kwdef struct LaunchStats{T}
    count::Int
    average::T
    median::T
    min::T
    max::T
    std_dev::T
end

"""
Timing statistics for one process, thread, device, API function and kernel.
Each interval has its own count and nanosecond statistics. If no launch was
queued, the queue count is zero and its timing statistics are missing.
"""
Base.@kwdef struct LaunchSummary <: ReportRow
    global_pid::Int64
    pid::Int64
    tid::Union{Missing,Int64}
    device::String
    api::String
    kernel::String
    total_time::LaunchStats{Nanosecond}
    api_time::LaunchStats{Nanosecond}
    queue_time::LaunchStats{Union{Missing,Nanosecond}}
    kernel_time::LaunchStats{Nanosecond}
end

"""
    kernel_execution_trace(api, gpu)

Join CUDA runtime calls to kernel launches by packed process and correlation
IDs. Accept Tables.jl sources with the columns of [`api_trace`](@ref) and
[`gpu_trace`](@ref), respectively. Return matches ordered by API start time,
then by kernel start time.

A kernel that starts before the API returns has no separate queue interval, so
both queue fields are `missing`. The total duration runs from the start of the
API call to the later of the API return and kernel completion. Use
`load_trace(table; pid=...)` for a single-process GPU report without IDs.
"""
function kernel_execution_trace(api, gpu)
    calls = Dict{Tuple{Int64,Int64},Vector{LaunchCall}}()
    for call in _report_rows(api)
        ismissing(call.correlation_id) && continue
        ismissing(call.global_pid) && throw(ArgumentError("API trace requires process IDs"))
        key = (call.global_pid, call.correlation_id)
        # Copy the fields needed after iteration. A table may reuse its row buffers.
        launch_call = LaunchCall(
            call.pid, call.tid, call.operation, call.start_time, call.duration
        )
        push!(get!(Vector{LaunchCall}, calls, key), launch_call)
    end

    launches = Launch[]
    for event in _report_rows(gpu)
        _category(event) == CUDA_KERNEL || continue
        ismissing(event.correlation_id) && continue
        ismissing(event.global_pid) &&
            throw(ArgumentError("kernel trace requires process IDs"))
        key = (event.global_pid, event.correlation_id)
        for call in get(calls, key, ())
            api_end = end_time(call)
            queued = event.start_time >= api_end
            push!(
                launches,
                Launch(;
                    global_pid=event.global_pid,
                    pid=call.pid,
                    tid=call.tid,
                    device=event.device,
                    correlation_id=event.correlation_id,
                    api=call.operation,
                    kernel=event.operation,
                    grid=_grid(event),
                    block=_block(event),
                    api_start=call.start_time,
                    api_duration=call.duration,
                    queue_start=queued ? api_end : missing,
                    queue_duration=queued ? event.start_time - api_end : missing,
                    kernel_start=event.start_time,
                    kernel_duration=event.duration,
                    total_duration=max(api_end, end_time(event)) - call.start_time,
                ),
            )
        end
    end
    return sort!(launches; by=row -> (row.api_start, row.kernel_start))
end

function _launch_stats(events, field, ::Type{T}=Nanosecond) where {T}
    times = [
        getproperty(event, field) for
        event in events if !ismissing(getproperty(event, field))
    ]
    if isempty(times)
        return LaunchStats{T}(;
            count=0,
            average=missing,
            median=missing,
            min=missing,
            max=missing,
            std_dev=missing,
        )
    end
    return LaunchStats{T}(;
        count=length(times),
        average=mean(times),
        median=median(times),
        min=minimum(times),
        max=maximum(times),
        std_dev=_stddev(ustrip.(ns, times)) * ns,
    )
end

"""
    kernel_execution_summary(launches)

Summarize a Tables.jl source with the columns of [`kernel_execution_trace`](@ref)
by process, thread, device, API and kernel. Return one row per group, ordered
by descending average total duration. Each of `total_time`, `api_time`,
`queue_time` and `kernel_time` has its own count and timing statistics.
Missing queue intervals are excluded.
"""
function kernel_execution_summary(launches)
    groups = Dict{LaunchGroup,Vector{LaunchTimes}}()
    for launch in _report_rows(launches)
        key = LaunchGroup(
            launch.global_pid, launch.tid, launch.device, launch.api, launch.kernel
        )
        times = LaunchTimes(
            launch.pid,
            launch.total_duration,
            launch.api_duration,
            launch.queue_duration,
            launch.kernel_duration,
        )
        push!(get!(Vector{LaunchTimes}, groups, key), times)
    end
    result = LaunchSummary[
        LaunchSummary(;
            global_pid=key.global_pid,
            pid=first(events).pid,
            tid=key.tid,
            device=key.device,
            api=key.api,
            kernel=key.kernel,
            total_time=_launch_stats(events, :total_duration),
            api_time=_launch_stats(events, :api_duration),
            queue_time=_launch_stats(events, :queue_duration, Union{Missing,Nanosecond}),
            kernel_time=_launch_stats(events, :kernel_duration),
        ) for (key, events) in groups
    ]
    return sort!(
        result;
        by=row -> (
            -row.total_time.average,
            row.global_pid,
            row.tid,
            row.device,
            row.api,
            row.kernel,
        ),
    )
end
