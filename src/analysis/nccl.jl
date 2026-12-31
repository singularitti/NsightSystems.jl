export nccl_trace,
    nccl_summary, nccl_gpu_projection_summary, nccl_pace, nccl_straggler_trace
export nccl_gpu_overlap_trace, nccl_gpu_time_utilization

"An NCCL range, API call, or GPU operation merged across its channels."
Base.@kwdef struct NcclEvent <: ReportRow
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    operation::String
    global_pid::Int64
    kind::Symbol
    communicator::Union{Missing,UInt64} = missing
    rank::Union{Missing,Int64} = missing
    num_ranks::Union{Missing,Int64} = missing
    api_id::Union{Missing,UInt64} = missing
    match_id::Union{Missing,UInt64} = missing
    sequence::Union{Missing,UInt64} = missing
    datatype::Union{Missing,String} = missing
    count::Union{Missing,UInt64} = missing
    message_bytes::Union{Missing,UInt64} = missing
    channels::Int = 0
end

function _nccl_payload(text)
    isempty(strip(text)) && return nothing
    # JSON 0.21 needs an explicit wide integer type for unsigned NCCL identifiers.
    @static if isdefined(JSON, :Parser)
        return JSON.parse(text; inttype=BigInt)
    else
        return JSON.parse(text)
    end
end

function _nccl_bytes(datatype, count)
    (ismissing(datatype) || ismissing(count)) && return missing
    name = replace(lowercase(strip(datatype)), r"^nccl|[-_]" => "")
    width = if name in ("char", "int8", "uint8", "float8e4m3", "float8e5m2")
        1
    elseif name in ("half", "float16", "bfloat16")
        2
    elseif name in ("int", "int32", "uint32", "float", "float32")
        4
    elseif name in ("int64", "uint64", "double", "float64")
        8
    else
        return missing
    end
    return Base.checked_mul(UInt64(count), UInt64(width))
end

function _nccl_metadata(range, data, comm, strings, kind)
    datatype = _resolve_label(get(data, "Datatype", missing), strings)
    count = get(data, "Count", missing)
    return (;
        operation=range.label,
        global_pid=first(range.domain),
        kind,
        communicator=UInt64(comm["Hash"]),
        rank=Int64(comm["Rank"]),
        num_ranks=get(comm, "NumRanks", missing),
        api_id=get(data, "ApiId", get(data, "ApiLocalId", missing)),
        match_id=get(data, "GlobalMatchId", missing),
        sequence=get(data, "SeqNumber", missing),
        datatype,
        count,
        message_bytes=_nccl_bytes(datatype, count),
    )
end

function _nccl_data(source)
    strings = _strings(source)
    events = NcclEvent[]
    ranks = Dict{UInt64,Set{Int64}}()
    channels = Dict{Tuple{Int64,UInt64,Int64,Symbol,UInt64},Int}()
    advanced = false
    nvtx = _nvtx_ranges(source; strings)
    filter!(range -> _nvtx_domain_name(nvtx, range) == "NCCL", nvtx.ranges)
    for range in nvtx.ranges
        payload = _nccl_payload(coalesce(range.payload, ""))
        has_comm =
            payload isa AbstractVector &&
            length(payload) >= 2 &&
            payload[1] isa AbstractDict &&
            payload[2] isa AbstractDict
        if has_comm && haskey(payload[1], "ApiVersion")
            advanced = true
            comm = payload[2]
            push!(get!(Set{Int64}, ranks, UInt64(comm["Hash"])), comm["Rank"])
            continue
        end
        ismissing(range.end_ns) && continue
        timing = (;
            start_time=range.start_ns * ns, duration=(range.end_ns - range.start_ns) * ns
        )
        if payload isa AbstractDict && haskey(payload, "GpuTimeBegin")
            advanced = true
            kind = haskey(payload, "ApiId") ? :collective : :p2p
            id = get(payload, "ApiId", get(payload, "ApiLocalId", 0))
            iszero(id) && continue
            meta = _nccl_metadata(range, payload, payload["Comm"], strings, kind)
            push!(get!(Set{Int64}, ranks, meta.communicator), meta.rank)
            key = (meta.global_pid, meta.communicator, meta.rank, kind, UInt64(id))
            i = get(channels, key, 0)
            if iszero(i)
                push!(events, NcclEvent(; timing..., meta..., channels=1))
                channels[key] = length(events)
            else
                old = events[i]
                all(k -> isequal(getfield(old, k), meta[k]), keys(meta)) ||
                    throw(ArgumentError("inconsistent NCCL GPU channel metadata"))
                start_time = min(old.start_time, timing.start_time)
                duration = max(end_time(old), range.end_ns * ns) - start_time
                events[i] = NcclEvent(;
                    start_time, duration, meta..., channels=old.channels + 1
                )
            end
        elseif has_comm &&
            haskey(payload[1], "GraphCaptured") &&
            haskey(payload[1], "Stream")
            advanced = true
            meta = _nccl_metadata(range, payload[1], payload[2], strings, :api)
            push!(get!(Set{Int64}, ranks, meta.communicator), meta.rank)
            push!(events, NcclEvent(; timing..., meta...))
        else
            push!(
                events,
                NcclEvent(;
                    timing...,
                    operation=range.label,
                    global_pid=first(range.domain),
                    kind=:range,
                ),
            )
        end
    end
    advanced && filter!(event -> event.kind != :range, events)
    sort!(events; by=e -> (e.start_time, e.global_pid, e.rank, e.api_id))
    return (; events, ranks, advanced, nvtx)
end

"""
    nccl_trace(source)

Read completed ranges in the process-local NCCL domain of `NVTX_EVENTS`.
Legacy ranges have `kind=:range`. With advanced tracing, decode `jsonText` API
calls (`:api`) and GPU operations (`:collective` and `:p2p`). GPU times are
the exported NVTX timestamps, spanning the first through last channel.
Skip uncorrelated partial operations. Point-to-point `api_id` is rank-local,
while `match_id` identifies the matched transfer. Unknown datatype sizes give
`missing` message bytes.
"""
nccl_trace(source) = _nccl_data(source).events

Base.@kwdef struct NcclSummary <: ReportRow
    operation::String
    datatype::Union{Missing,String} = missing
    message_size::Union{Missing,String} = missing
    communicator::Union{Missing,UInt64} = missing
    rank::Union{Missing,Int64} = missing
    time_fraction::Float64
    total_time::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
end

function _nccl_message_size(bytes)
    ismissing(bytes) && return missing
    sizes = (1024, 16 * 1024, 256 * 1024, 4 * 1024^2, 64 * 1024^2)
    labels = ("<1 KiB", "1-16 KiB", "16-256 KiB", "256 KiB-4 MiB", "4-64 MiB", ">=64 MiB")
    return labels[1 + count(limit -> bytes >= limit, sizes)]
end

function _nccl_stats(groups)
    overall = sum(sum, values(groups); init=Int64(0))
    result = NcclSummary[
        NcclSummary(; key..., _time_stats(times, overall)...) for (key, times) in groups
    ]
    return sort!(
        result;
        by=r -> (
            -r.total_time,
            r.operation,
            r.datatype,
            r.message_size,
            r.communicator,
            r.rank,
        ),
    )
end

"""
    nccl_summary(source; by_rank=false)

Summarize positive legacy NCCL range durations by name. For advanced traces,
group GPU operations by name, datatype and message size, counting each
invocation once over its span across ranks. Use `by_rank=true` to separate
communicators and ranks and measure each rank's own duration.
"""
function nccl_summary(source; by_rank=false)
    groups = Dict{NamedTuple,Vector{Int64}}()
    spans = Dict{Tuple{UInt64,Symbol,UInt64,String},Tuple{NcclEvent,Int64,Int64}}()
    for event in nccl_trace(source)
        (event.kind == :api || event.duration <= 0ns) && continue
        id = event.kind == :p2p ? event.match_id : event.api_id
        if by_rank || ismissing(id)
            key = (;
                event.operation,
                event.datatype,
                message_size=_nccl_message_size(event.message_bytes),
                event.communicator,
                event.rank,
            )
            push!(get!(Vector{Int64}, groups, key), ustrip(ns, event.duration))
        else
            key = (event.communicator, event.kind, id, event.operation)
            lo, hi = ustrip(ns, event.start_time), ustrip(ns, end_time(event))
            first_event, start, stop = get(spans, key, (event, lo, hi))
            spans[key] = (first_event, min(start, lo), max(stop, hi))
        end
    end
    for (event, start, stop) in values(spans)
        key = (;
            event.operation,
            event.datatype,
            message_size=_nccl_message_size(event.message_bytes),
        )
        push!(get!(Vector{Int64}, groups, key), stop - start)
    end
    return _nccl_stats(groups)
end

"""
    nccl_gpu_projection_summary(source)

Measure positive GPU durations by NCCL operation. Legacy exports use
[`nvtx_gpu_projection_trace`](@ref) to correlate enclosed CUDA launches.
Advanced exports use the recorded GPU operation span on each rank.
"""
function nccl_gpu_projection_summary(source)
    data = _nccl_data(source)
    groups = Dict{NamedTuple,Vector{Int64}}()
    if data.advanced
        for event in data.events
            (event.kind == :api || event.duration <= 0ns) && continue
            push!(
                get!(Vector{Int64}, groups, (; event.operation)), ustrip(ns, event.duration)
            )
        end
    elseif !isempty(data.events)
        filter!(range -> !ismissing(range.end_ns), data.nvtx.ranges)
        for event in _nvtx_projection(source, data.nvtx, :all)
            event.duration > 0ns || continue
            key = (; operation=event.label)
            push!(get!(Vector{Int64}, groups, key), ustrip(ns, event.duration))
        end
    end
    return _nccl_stats(groups)
end

Base.@kwdef struct NcclPace <: ReportRow
    operation::String
    communicator::UInt64
    datatype::Union{Missing,String}
    count::Union{Missing,UInt64}
    rank::Int64
    api_id::UInt64
    iteration::Int
    start_time::IntegerNanosecond
    end_time::IntegerNanosecond
    duration::IntegerNanosecond
    delta::IntegerNanosecond
    cumulative_duration::IntegerNanosecond
    cumulative_delta::IntegerNanosecond
end

Base.@kwdef struct NcclStraggler <: ReportRow
    operation::String
    communicator::UInt64
    rank::Int64
    num_ranks::Union{Missing,Int64}
    observed_ranks::Int
    api_id::UInt64
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    start_wait::IntegerNanosecond
    exit_delay::IntegerNanosecond
    last_to_exit::Bool
end

function _nccl_collectives(events)
    groups = Dict{Tuple{UInt64,UInt64},Vector{NcclEvent}}()
    for event in events
        event.kind == :collective && event.duration > 0ns || continue
        key = (event.communicator, event.api_id)
        push!(get!(Vector{NcclEvent}, groups, key), event)
    end
    for group in values(groups)
        length(unique(e.rank for e in group)) == length(group) ||
            throw(ArgumentError("duplicate NCCL rank for a collective"))
    end
    return groups
end

"""
    nccl_straggler_trace(source)

Compare the observed ranks for each advanced NCCL collective. `start_wait`
measures time until the last start and `exit_delay` measures time since the
first finish. When several ranks finish last, mark the highest tied rank.
"""
function nccl_straggler_trace(source)
    result = NcclStraggler[]
    for group in values(_nccl_collectives(nccl_trace(source)))
        latest = maximum(e.start_time for e in group)
        earliest_end = minimum(end_time, group)
        last_exit = maximum((end_time(e), e.rank) for e in group)
        for event in group
            push!(
                result,
                NcclStraggler(;
                    event.operation,
                    event.communicator,
                    event.rank,
                    event.num_ranks,
                    observed_ranks=length(group),
                    event.api_id,
                    event.start_time,
                    event.duration,
                    start_wait=latest - event.start_time,
                    exit_delay=end_time(event) - earliest_end,
                    last_to_exit=(end_time(event), event.rank) == last_exit,
                ),
            )
        end
    end
    return sort!(result; by=e -> (e.start_time, e.communicator, e.api_id, e.rank))
end

_nccl_context(e) = (; e.communicator, e.operation, e.datatype, e.count)

"""
    nccl_pace(source)

For each repeated advanced collective with the same communicator, name,
datatype and count, retain invocations covering every communicator rank
observed in this export. Order by earliest start, breaking ties by API ID.
`delta` runs from the previous finish on that rank to the next start, using
zero as the initial reference. Accumulate durations and deltas separately.
"""
function nccl_pace(source)
    data = _nccl_data(source)
    contexts = Dict{NamedTuple,Vector{Vector{NcclEvent}}}()
    for group in values(_nccl_collectives(data.events))
        key = _nccl_context(first(group))
        length(group) == length(data.ranks[key.communicator]) || continue
        all(e -> isequal(_nccl_context(e), key), group) ||
            throw(ArgumentError("inconsistent NCCL collective metadata across ranks"))
        push!(get!(Vector{Vector{NcclEvent}}, contexts, key), group)
    end
    result = NcclPace[]
    for (key, groups) in contexts
        length(groups) >= 2 || continue
        sort!(groups; by=g -> (first(g).start_time, first(g).api_id))
        previous = Dict{Int64,NcclPace}()
        for (i, group) in enumerate(groups)
            for event in group
                last = get(previous, event.rank, nothing)
                delta = event.start_time - (isnothing(last) ? 0ns : last.end_time)
                elapsed = isnothing(last) ? 0ns : last.cumulative_duration
                gaps = isnothing(last) ? 0ns : last.cumulative_delta
                row = NcclPace(;
                    key...,
                    event.rank,
                    event.api_id,
                    iteration=i,
                    event.start_time,
                    end_time=end_time(event),
                    event.duration,
                    delta,
                    cumulative_duration=elapsed + event.duration,
                    cumulative_delta=gaps + delta,
                )
                push!(result, row)
                previous[event.rank] = row
            end
        end
    end
    return sort!(
        result;
        by=e -> (e.communicator, e.operation, e.datatype, e.count, e.iteration, e.rank),
    )
end

struct NcclKernel
    start::Int64
    stop::Int64
    operation::String
    communication::Bool
end

function _nccl_kernels(source)
    strings = _strings(source)
    groups = Dict{Tuple{Int64,Int64},Vector{NcclKernel}}()
    found = false
    for row in _table(source, :CUPTI_ACTIVITY_KIND_KERNEL)
        start, stop = _int_field(row, :start), _int_field(row, :end)
        (ismissing(start) || ismissing(stop)) && continue
        stop >= start || throw(ArgumentError("kernel ends before it starts"))
        pid = _required(_int_field(row, :globalPid), "globalPid")
        device = _required(_int_field(row, :deviceId), "deviceId")
        name = _kernel_name(row, strings, :shortName)
        communication = startswith(name, "nccl")
        found |= communication
        kernel = NcclKernel(start, stop, name, communication)
        push!(get!(Vector{NcclKernel}, groups, (pid, device)), kernel)
    end
    found || empty!(groups)
    return groups
end

struct NcclGpuOverlap <: ReportRow
    global_pid::Int64
    device_id::Int64
    operation::String
    communication::Bool
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    communication_overlap::IntegerNanosecond
    compute_overlap::IntegerNanosecond
end

# At each endpoint store elapsed coverage by one and by two or more kernels.
# The second integral excludes the query kernel itself for same-class overlap.
function _nccl_coverage(kernels, communication)
    changes = Dict{Int64,Int}()
    for kernel in kernels
        for (time, delta) in ((kernel.start, 1), (kernel.stop, -1))
            changes[time] =
                get(changes, time, 0) + (kernel.communication == communication ? delta : 0)
        end
    end
    coverage = Dict{Int64,Tuple{Int64,Int64}}()
    active = previous = one = two = Int64(0)
    for time in sort!(collect(keys(changes)))
        active >= 1 && (one += time - previous)
        active >= 2 && (two += time - previous)
        coverage[time] = (one, two)
        active += changes[time]
        previous = time
    end
    return coverage
end

"""
    nccl_gpu_overlap_trace(source)

For each CUDA kernel, report its overlap with other communication and compute
kernels in the same packed process and device. A short name starting with
`nccl` identifies communication. Count concurrent partners in each class
only once. Return an empty table when no NCCL kernels are present.
"""
function nccl_gpu_overlap_trace(source)
    result = NcclGpuOverlap[]
    for ((pid, device), kernels) in _nccl_kernels(source)
        comm = _nccl_coverage(kernels, true)
        compute = _nccl_coverage(kernels, false)
        for k in kernels
            i, j = k.communication ? (2, 1) : (1, 2)
            push!(
                result,
                NcclGpuOverlap(
                    pid,
                    device,
                    k.operation,
                    k.communication,
                    k.start * ns,
                    (k.stop - k.start) * ns,
                    (comm[k.stop][i] - comm[k.start][i]) * ns,
                    (compute[k.stop][j] - compute[k.start][j]) * ns,
                ),
            )
        end
    end
    return sort!(result; by=e -> (e.start_time, e.global_pid, e.device_id, e.operation))
end

struct NcclGpuUtilization <: ReportRow
    global_pid::Int64
    device_id::Int64
    start_time::Nanosecond
    duration::Nanosecond
    kernel_fraction::Float64
    communication_fraction::Float64
    compute_fraction::Float64
    overlap_fraction::Float64
end

"""
    nccl_gpu_time_utilization(source; bins=100, window=nothing)

Divide the kernel extent or Unitful `window=(start, stop)` into equal bins.
Report fractions occupied by any kernel, NCCL communication, computation
and their intersection per packed process and device. Classify kernels as
in [`nccl_gpu_overlap_trace`](@ref).
"""
function nccl_gpu_time_utilization(source; bins=100, window=nothing)
    bins isa Integer && bins > 0 || throw(ArgumentError("bins must be a positive integer"))
    groups = _nccl_kernels(source)
    result = NcclGpuUtilization[]
    if isnothing(window)
        isempty(groups) && return result
        kernels = Iterators.flatten(values(groups))
        start, stop = minimum(k -> k.start, kernels), maximum(k -> k.stop, kernels)
        start < stop || return result
    else
        window isa Tuple && length(window) == 2 ||
            throw(ArgumentError("window must be a (start, stop) tuple of times"))
        start, stop = map(t -> ustrip(ns, t), window)
        start < stop && isfinite(stop - start) ||
            throw(ArgumentError("window must have a finite, positive duration"))
    end
    edges = range(0.0, Float64(stop - start); length=bins + 1)
    for (pid, device) in sort!(collect(keys(groups)))
        communication = Tuple{Int64,Int64}[]
        compute = Tuple{Int64,Int64}[]
        for k in groups[(pid, device)]
            push!(k.communication ? communication : compute, (k.start, k.stop))
        end
        _merge_intervals!(communication)
        _merge_intervals!(compute)
        both = _intersect_activity(communication, compute)
        a = _activity_fractions(communication, start, edges)
        b = _activity_fractions(compute, start, edges)
        overlap = _activity_fractions(both, start, edges)
        for i in 1:bins
            push!(
                result,
                NcclGpuUtilization(
                    pid,
                    device,
                    (start + edges[i]) * ns,
                    (edges[i + 1] - edges[i]) * ns,
                    clamp(a[i] + b[i] - overlap[i], max(a[i], b[i]), 1.0),
                    a[i],
                    b[i],
                    overlap[i],
                ),
            )
        end
    end
    return result
end
