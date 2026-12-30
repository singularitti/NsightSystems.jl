export cuda_kern_exec_trace, cuda_kern_exec_sum

const Launch = @NamedTuple{
    global_pid::Int64,
    pid::Int64,
    tid::Union{Missing,Int64},
    device::String,
    correlation_id::Int64,
    api::String,
    kernel::String,
    grid::LaunchDims,
    block::LaunchDims,
    api_start::Nanosecond,
    api_duration::Nanosecond,
    queue_start::Union{Missing,Nanosecond},
    queue_duration::Union{Missing,Nanosecond},
    kernel_start::Nanosecond,
    kernel_duration::Nanosecond,
    total_duration::Nanosecond,
}

"""
    cuda_kern_exec_trace(api, gpu)

Join kernel launches to CUDA runtime calls by packed process and correlation
IDs. Unmatched operations are excluded. A kernel that starts before the API
returns has no separate queue interval, so both queue fields are `missing`.
Use `load_trace(table; pid=...)` for a single-process GPU report without IDs.
"""
function cuda_kern_exec_trace(api, gpu)
    calls = Dict{Tuple{Int64,Int64},Vector{APIEvent}}()
    for call in _events(api)
        ismissing(call.correlation_id) && continue
        ismissing(call.global_pid) && throw(ArgumentError("API trace requires process IDs"))
        push!(get!(Vector{APIEvent}, calls, (call.global_pid, call.correlation_id)), call)
    end

    launches = Launch[]
    for event in _events(gpu)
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
                Launch((
                    event.global_pid,
                    call.pid,
                    call.tid,
                    event.device,
                    event.correlation_id,
                    call.operation,
                    event.operation,
                    _grid(event),
                    _block(event),
                    call.start_time,
                    call.duration,
                    queued ? api_end : missing,
                    queued ? event.start_time - api_end : missing,
                    event.start_time,
                    event.duration,
                    max(api_end, end_time(event)) - call.start_time,
                )),
            )
        end
    end
    return sort!(launches; by=r -> (r.api_start, r.kernel_start))
end

const LaunchStats{T} = @NamedTuple{
    count::Int, average::T, median::T, min::T, max::T, std_dev::T
}
const LaunchSummary = @NamedTuple{
    global_pid::Int64,
    pid::Int64,
    tid::Union{Missing,Int64},
    device::String,
    api::String,
    kernel::String,
    total_time::LaunchStats{Nanosecond},
    api_time::LaunchStats{Nanosecond},
    queue_time::LaunchStats{Union{Missing,Nanosecond}},
    kernel_time::LaunchStats{Nanosecond},
}

function _launch_stats(events, field)
    times = [getproperty(e, field) for e in events if !ismissing(getproperty(e, field))]
    if isempty(times)
        return (
            count=0,
            average=missing,
            median=missing,
            min=missing,
            max=missing,
            std_dev=missing,
        )
    end
    return (;
        count=length(times),
        average=mean(times),
        median=median(times),
        min=minimum(times),
        max=maximum(times),
        std_dev=_stddev(ustrip.(ns, times)) * ns,
    )
end

"""
    cuda_kern_exec_sum(launches)

Summarize `cuda_kern_exec_trace` by process, thread, device, API and kernel.
Each of `total_time`, `api_time`, `queue_time` and `kernel_time` has its own
count and timing statistics. Missing queue intervals are excluded.
"""
function cuda_kern_exec_sum(launches)
    groups = Dict{Tuple{Int64,Union{Missing,Int64},String,String,String},Vector{Launch}}()
    for row in launches
        key = (row.global_pid, row.tid, row.device, row.api, row.kernel)
        push!(get!(Vector{Launch}, groups, key), row)
    end
    result = LaunchSummary[
        (;
            global_pid,
            pid=first(events).pid,
            tid,
            device,
            api,
            kernel,
            total_time=_launch_stats(events, :total_duration),
            api_time=_launch_stats(events, :api_duration),
            queue_time=_launch_stats(events, :queue_duration),
            kernel_time=_launch_stats(events, :kernel_duration),
        ) for ((global_pid, tid, device, api, kernel), events) in groups
    ]
    return sort!(
        result;
        by=r -> (-r.total_time.average, r.global_pid, r.tid, r.device, r.api, r.kernel),
    )
end
