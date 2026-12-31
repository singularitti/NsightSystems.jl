export dx11_pix_summary, dx12_pix_summary, dx12_gpu_marker_summary
export opengl_khr_range_summary, opengl_khr_gpu_range_summary
export vulkan_marker_summary,
    vulkan_gpu_marker_summary, vulkan_api_summary, vulkan_api_trace
export nvvideo_api_summary, wddm_queue_summary

Base.@kwdef struct GraphicsRangeSummary <: ReportRow
    time_fraction::Float64
    total_time::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
    "Resolved range name, or the numeric OpenGL debug ID for an unnamed KHR range."
    operation::Union{Missing,String,Int64}
    "Original text ID for Direct3D and Vulkan markers. KHR groups by label instead."
    name_id::Union{Missing,Int64}
end

function _graphics_ranges(groups, strings)
    overall = sum(sum, values(groups); init=Int64(0))
    result = GraphicsRangeSummary[]
    for (key, times) in groups
        stats = _time_stats(times, overall)
        stats.total_time > 0ns || continue
        push!(
            result,
            GraphicsRangeSummary(;
                stats...,
                operation=isnothing(strings) ? key : get(strings, key, missing),
                name_id=isnothing(strings) ? missing : key,
            ),
        )
    end
    # KHR tags may mix numeric IDs with text labels in the same result.
    return sort!(
        result; by=r -> (-r.total_time, r.name_id, r.operation isa String, r.operation)
    )
end

# The marker API calls themselves are outside the CPU range. Match on the
# packed thread ID as well as correlation ID, independent of export row order.
function _cpu_markers(source, table)
    starts = Dict{Tuple{Int64,Int64},Vector{Tuple{Int64,Int64}}}()
    stops = Dict{Tuple{Int64,Int64},Vector{Int64}}()
    for row in _table(source, table)
        thread = _int_field(row, :globalTid)
        correlation = _int_field(row, :correlationId)
        (ismissing(thread) || ismissing(correlation)) && continue
        key = (thread, correlation)
        id = _int_field(row, :textId)
        if ismissing(id)
            stop = _int_field(row, :start)
            ismissing(stop) || push!(get!(Vector{Int64}, stops, key), stop)
        else
            start = _int_field(row, :end)
            ismissing(start) ||
                push!(get!(Vector{Tuple{Int64,Int64}}, starts, key), (id, start))
        end
    end
    groups = Dict{Int64,Vector{Int64}}()
    for (key, markers) in starts
        for stop in get(stops, key, ()), (id, start) in markers
            stop >= start || throw(ArgumentError("CPU marker ends before it starts"))
            push!(get!(Vector{Int64}, groups, id), stop - start)
        end
    end
    return _graphics_ranges(groups, _strings(source))
end

"""
    dx11_pix_summary(source)

Summarize PIX CPU ranges in `D3D11_PIX_DEBUG_API` by text ID. Count the time
from the end of each opening call to the start of its closing call, matching
both the packed thread ID and the correlation ID.
"""
dx11_pix_summary(source) = _cpu_markers(source, :D3D11_PIX_DEBUG_API)

"""Summarize `D3D12_PIX_DEBUG_API` ranges using the pairing rules of [`dx11_pix_summary`](@ref)."""
dx12_pix_summary(source) = _cpu_markers(source, :D3D12_PIX_DEBUG_API)

"""Summarize `VULKAN_DEBUG_API` CPU labels using the pairing rules of [`dx11_pix_summary`](@ref)."""
vulkan_marker_summary(source) = _cpu_markers(source, :VULKAN_DEBUG_API)

function _graphics_duration(row)
    start = _int_field(row, :start)
    stop = _int_field(row, :end)
    (ismissing(start) || ismissing(stop)) && return missing
    stop >= start || throw(ArgumentError("graphics event ends before it starts"))
    return stop - start
end

function _gpu_markers(source, table)
    groups = Dict{Int64,Vector{Int64}}()
    for row in _table(source, table)
        id = _int_field(row, :textId)
        ismissing(id) && continue
        duration = _graphics_duration(row)
        ismissing(duration) && continue
        push!(get!(Vector{Int64}, groups, id), duration)
    end
    return _graphics_ranges(groups, _strings(source))
end

"""Summarize labeled GPU workloads in `DX12_WORKLOAD` by text ID."""
dx12_gpu_marker_summary(source) = _gpu_markers(source, :DX12_WORKLOAD)

"""Summarize labeled GPU workloads in `VULKAN_WORKLOAD` by text ID."""
vulkan_gpu_marker_summary(source) = _gpu_markers(source, :VULKAN_WORKLOAD)

const KhrTag = Union{Missing,Int64,String}

function _khr_ranges(source, event_class)
    strings = _strings(source)
    groups = Dict{KhrTag,Vector{Int64}}()
    unfinished = Tuple{KhrTag,Int64}[]
    last_time = typemin(Int64)
    for row in _table(source, :KHR_DEBUG_EVENTS)
        start = _int_field(row, :start)
        stop = _int_field(row, :end)
        ismissing(start) || (last_time = max(last_time, start))
        ismissing(stop) || (last_time = max(last_time, stop))
        _int_field(row, :eventClass, 0) == event_class || continue
        ismissing(start) && continue
        tag = get(strings, _int_field(row, :textId), _int_field(row, :id))
        if ismissing(stop)
            push!(unfinished, (tag, start))
        else
            stop >= start || throw(ArgumentError("KHR range ends before it starts"))
            push!(get!(Vector{Int64}, groups, tag), stop - start)
        end
    end
    for (tag, start) in unfinished
        push!(get!(Vector{Int64}, groups, tag), last_time - start)
    end
    return _graphics_ranges(groups, nothing)
end

"""
    opengl_khr_range_summary(source)

Summarize CPU (class 62) OpenGL push/pop ranges. Group by
resolved text or numeric debug ID. Use the latest timestamp across all
`KHR_DEBUG_EVENTS` classes for an unfinished range.
"""
opengl_khr_range_summary(source) = _khr_ranges(source, 62)

"""Summarize GPU ranges (class 63) with the same grouping as [`opengl_khr_range_summary`](@ref)."""
opengl_khr_gpu_range_summary(source) = _khr_ranges(source, 63)

Base.@kwdef struct VulkanApiEvent <: ReportRow
    start_time::IntegerNanosecond
    duration::Union{Missing,IntegerNanosecond}
    operation::Union{Missing,String}
    name_id::Union{Missing,Int64}
    event_class::Union{Missing,Int64}
    context_id::Union{Missing,Int64}
    correlation_id::Union{Missing,Int64}
    global_tid::Union{Missing,Int64}
    pid::Union{Missing,Int64}
    tid::Union{Missing,Int64}
    priority::Union{Missing,Int64}
    thread_name::Union{Missing,String}
end

"""
    vulkan_api_trace(source)

List `VULKAN_API` calls of every event class in timestamp order. Resolve the
original function names and optional thread metadata via `StringIds` and
`ThreadNames`. An unfinished call has a missing duration.
"""
function vulkan_api_trace(source)
    strings = _strings(source)
    threads = _thread_names(source, strings)
    events = VulkanApiEvent[]
    for row in _table(source, :VULKAN_API)
        thread = _int_field(row, :globalTid)
        priority, thread_name = get(threads, thread, (missing, missing))
        name_id = _int_field(row, :nameId)
        duration = _graphics_duration(row)
        push!(
            events,
            VulkanApiEvent(;
                start_time=_required(_int_field(row, :start), "start") * ns,
                duration=ismissing(duration) ? missing : duration * ns,
                operation=get(strings, name_id, missing),
                name_id,
                event_class=_int_field(row, :eventClass),
                context_id=_int_field(row, :contextId),
                correlation_id=_int_field(row, :correlationId),
                global_tid=thread,
                pid=ismissing(thread) ? missing : (thread >> 24) & ID_MASK,
                tid=ismissing(thread) ? missing : thread & ID_MASK,
                priority,
                thread_name,
            ),
        )
    end
    return sort!(events; by=r -> r.start_time)
end

Base.@kwdef struct GraphicsApiSummary <: ReportRow
    time_fraction::Float64
    total_time::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
    event_type::String
    operation::Union{Missing,String}
    name_id::Union{Missing,Int64}
end

function _graphics_api_summary(source, tables; event_class=nothing)
    strings = _strings(source)
    groups = Dict{Tuple{String,Union{Missing,Int64}},Vector{Int64}}()
    overall = Int64(0)
    for (table, kind) in tables
        for row in _table(source, table; optional=length(tables) > 1)
            isnothing(event_class) ||
                _int_field(row, :eventClass, 0) == event_class ||
                continue
            duration = _graphics_duration(row)
            ismissing(duration) && continue
            key = (kind, _int_field(row, :nameId))
            push!(get!(Vector{Int64}, groups, key), duration)
            overall += duration
        end
    end
    result = GraphicsApiSummary[]
    for ((event_type, name_id), times) in groups
        name = get(strings, name_id, missing)
        operation = ismissing(name) ? missing : replace(name, r"_v\d{4,5}$" => "")
        push!(
            result,
            GraphicsApiSummary(;
                _time_stats(times, overall)..., event_type, operation, name_id
            ),
        )
    end
    return sort!(result; by=r -> (-r.total_time, r.event_type, r.name_id))
end

"""Summarize completed `VULKAN_API` calls of event class 53 by original name ID."""
vulkan_api_summary(source) =
    _graphics_api_summary(source, ((:VULKAN_API, "Vulkan"),); event_class=53)

"""
    nvvideo_api_summary(source)

Group completed calls from the available `NVVIDEO_ENCODER_API`,
`NVVIDEO_DECODER_API` and `NVVIDEO_JPEG_API` tables by event type and name ID.
The time fraction uses the total over all three types.
"""
function nvvideo_api_summary(source)
    tables = (
        (:NVVIDEO_ENCODER_API, "Encoder"),
        (:NVVIDEO_DECODER_API, "Decoder"),
        (:NVVIDEO_JPEG_API, "JPEG"),
    )
    return _graphics_api_summary(source, tables)
end

Base.@kwdef struct WddmQueueSummary <: ReportRow
    "Fraction of the process interval covered by at least one packet in this queue."
    utilization::Float64
    busy_time::IntegerNanosecond
    duration::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
    name::Union{Missing,String}
    queue_type::Int
    queue_name::String
    pid::Int64
    gpu_id::Union{Missing,Int64}
    context::Int64
    engine::Union{Missing,Int64}
    node_ordinal::Int64
end

const WDDM_ENGINES = (
    "Other",
    "3D",
    "Video Decode",
    "Video Encode",
    "Video Processing",
    "Scene Assembly",
    "Copy",
    "Overlay",
    "Crypto",
)

function _wddm_engine(engine, friendly_name, children)
    if ismissing(engine) || iszero(engine)
        return isempty(friendly_name) ? "Other" : friendly_name
    elseif engine == 1 && children > 2
        return "3D/Comp"
    end
    return get(WDDM_ENGINES, engine + 1, missing)
end

function _wddm_packets!(groups, spans, source, queue_type)
    if queue_type == 0
        starts = :WDDM_QUEUE_PACKET_START_EVENTS
        stops = :WDDM_QUEUE_PACKET_STOP_EVENTS
        submission = completion = :submitSequence
    else
        starts = :WDDM_DMA_PACKET_START_EVENTS
        stops = :WDDM_DMA_PACKET_STOP_EVENTS
        submission, completion = :uliSubmissionId, :uliCompletionId
    end
    ends = Dict{Tuple{Int64,Int64},Vector{Int64}}()
    for row in _table(source, stops; optional=true)
        context = _int_field(row, :context)
        id = _int_field(row, completion)
        stop = _int_field(row, :start)
        any(ismissing, (context, id, stop)) && continue
        push!(get!(Vector{Int64}, ends, (context, id)), stop)
    end
    isempty(ends) && return nothing
    for row in _table(source, starts; optional=true)
        context = _int_field(row, :context)
        id = _int_field(row, submission)
        thread = _int_field(row, :globalTid)
        start = _int_field(row, :start)
        any(ismissing, (context, id, thread, start)) && continue
        pid = (thread >> 24) & ID_MASK
        key = (
            pid, queue_type, _int_field(row, :gpu), context, _int_field(row, :engineType)
        )
        for stop in get(ends, (context, id), ())
            stop >= start || continue
            push!(get!(Vector{Tuple{Int64,Int64}}, groups, key), (start, stop))
            lo, hi = get(spans, pid, (start, stop))
            spans[pid] = (min(lo, start), max(hi, stop))
        end
    end
end

"""
    wddm_queue_summary(source)

Match WDDM queue and DMA packet starts and stops by context and sequence or
submission ID. Group by PID, queue type, GPU, context and engine. Utilization
counts overlapping packets once and divides by the process span from its
first matched start to its last matched stop, across all queues. Duration
statistics count packets individually. Paging queues are excluded.

Resolve names and node ordinals from `TARGET_INFO_WDDM_CONTEXTS` when present.
A 3D engine with more than two distinct child contexts in `WDDM_HW_QUEUE_EVENTS`
is labeled `3D/Comp`.
"""
function wddm_queue_summary(source)
    groups = Dict{
        Tuple{Int64,Int,Union{Missing,Int64},Int64,Union{Missing,Int64}},
        Vector{Tuple{Int64,Int64}},
    }()
    spans = Dict{Int64,Tuple{Int64,Int64}}()
    _wddm_packets!(groups, spans, source, 0)
    _wddm_packets!(groups, spans, source, 1)

    contexts = Dict{Int64,Tuple{String,Int64}}()
    for row in _table(source, :TARGET_INFO_WDDM_CONTEXTS; optional=true)
        context = _int_field(row, :context)
        ismissing(context) && continue
        contexts[context] = (
            _field(row, :friendlyName, ""), _int_field(row, :nodeOrdinal, 0)
        )
    end
    children = Dict{Int64,Set{Int64}}()
    for row in _table(source, :WDDM_HW_QUEUE_EVENTS; optional=true)
        parent = _int_field(row, :parentDxgHwQueue)
        child = _int_field(row, :context)
        (ismissing(parent) || ismissing(child) || child == parent) && continue
        push!(get!(Set{Int64}, children, parent), child)
    end

    result = WddmQueueSummary[]
    for ((pid, queue_type, gpu_id, context, engine), intervals) in groups
        lo, hi = spans[pid]
        span = hi - lo
        times = [stop - start for (start, stop) in intervals]
        busy = sum(stop - start for (start, stop) in _merge_intervals!(intervals))
        friendly_name, node_ordinal = get(contexts, context, ("", 0))
        name = _wddm_engine(engine, friendly_name, length(get(children, context, ())))
        push!(
            result,
            WddmQueueSummary(;
                utilization=iszero(span) ? 0.0 : busy / span,
                busy_time=busy * ns,
                duration=span * ns,
                instances=length(times),
                average_time=mean(times) * ns,
                median_time=median(times) * ns,
                min_time=minimum(times) * ns,
                max_time=maximum(times) * ns,
                std_dev=_stddev(times) * ns,
                name,
                queue_type,
                queue_name=queue_type == 0 ? "queue" : "dma",
                pid,
                gpu_id,
                context,
                engine,
                node_ordinal,
            ),
        )
    end
    return sort!(
        result; by=r -> (-r.utilization, r.pid, r.queue_type, r.gpu_id, r.context, r.engine)
    )
end
