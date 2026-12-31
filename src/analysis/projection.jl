export nvtx_push_pop_trace, nvtx_gpu_projection_trace, nvtx_gpu_projection_summary
export nvtx_kernel_summary, nvtx_pace, nvtx_gpu_projection_pace

Base.@kwdef struct NvtxPushPop <: ReportRow
    start_time::IntegerNanosecond
    end_time::IntegerNanosecond
    duration::IntegerNanosecond
    child_duration::IntegerNanosecond
    self_duration::IntegerNanosecond
    operation::String
    global_pid::Int64
    pid::Int64
    tid::Int64
    level::Int
    children::Int
    range_id::Int
    parent_id::Union{Missing,Int}
    range_stack::Vector{Int}
    name_tree::String
end

Base.@kwdef struct NvtxProjection <: ReportRow
    operation::String
    label::String
    domain::String
    style::String
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    original_start::IntegerNanosecond
    original_duration::IntegerNanosecond
    global_pid::Int64
    pid::Int64
    tid::Int64
    device_id::Union{Missing,Int64}
    stream_id::Union{Missing,Int64}
    gpu_operations::Int
    level::Int
    children::Int
    range_id::Int
    parent_id::Union{Missing,Int}
    range_stack::Vector{Int}
end

Base.@kwdef struct NvtxProjectionSummary <: ReportRow
    operation::String
    style::String
    device_id::Union{Missing,Int64}
    stream_id::Union{Missing,Int64}
    total_time::IntegerNanosecond
    total_range_time::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
    total_gpu_operations::Int
    average_gpu_operations::Float64
    average_level::Float64
    average_children::Float64
end

Base.@kwdef struct NvtxKernelSummary <: ReportRow
    operation::String
    style::String
    global_pid::Int64
    pid::Int64
    tid::Int64
    kernel::String
    range_instances::Int
    kernel_instances::Int
    total_time::IntegerNanosecond
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
end

function _nvtx_thread(thread)
    return (;
        global_pid=thread & ~ID_MASK, pid=(thread >> 24) & ID_MASK, tid=thread & ID_MASK
    )
end

# Start/end ranges can cross. Search active candidates in the same domain for
# the shortest enclosing range. Input order breaks ties for identical intervals.
function _nvtx_hierarchy(data, indices)
    sort!(indices; by=i -> begin
        range = data.ranges[i]
        (range.start_ns, -_nvtx_stop(data, range), range.id)
    end)
    active = Dict{Tuple{Int64,Union{Nothing,Tuple{Int64,Int64}}},Vector{Int}}()
    stacks = Dict{Int,Vector{Int}}()
    children = Dict{Int,Int}()
    covered = Dict{Int,Int64}()
    last_end = Dict{Int,Int64}()
    for i in indices
        range = data.ranges[i]
        thread = _required(range.thread, "NVTX globalTid")
        stop = _nvtx_stop(data, range)
        candidates = get!(Vector{Int}, active, (thread, range.domain))
        filter!(j -> _nvtx_stop(data, data.ranges[j]) >= range.start_ns, candidates)
        parent = nothing
        shortest = typemax(Int64)
        for j in candidates
            candidate = data.ranges[j]
            finish = _nvtx_stop(data, candidate)
            duration = finish - candidate.start_ns
            if finish >= stop && duration <= shortest
                parent = j
                shortest = duration
            end
        end
        if isnothing(parent)
            stacks[i] = [range.id]
        else
            stacks[i] = [stacks[parent]; range.id]
            children[parent] = get(children, parent, 0) + 1
            # Overlapping siblings occupy each nanosecond only once.
            start = max(range.start_ns, get(last_end, parent, range.start_ns))
            covered[parent] = get(covered, parent, 0) + max(0, stop - start)
            last_end[parent] = max(start, stop)
        end
        push!(candidates, i)
    end
    return (; stacks, children, covered)
end

function _nvtx_stack(hierarchy, i)
    stack = hierarchy.stacks[i]
    return (;
        level=length(stack) - 1,
        children=get(hierarchy.children, i, 0),
        range_id=last(stack),
        parent_id=length(stack) == 1 ? missing : stack[end - 1],
        range_stack=stack,
    )
end

"""
    nvtx_push_pop_trace(source)

Trace push/pop ranges by packed thread and domain in `NVTX_EVENTS`. Range IDs
are one-based positions in the input table. Each stack runs from the root to
the current range. Self time excludes the union of direct child intervals.
Open ranges extend to the last NVTX timestamp as in [`nvtx_summary`](@ref).
"""
function nvtx_push_pop_trace(source)
    data = _nvtx_ranges(source; style="PushPop")
    indices = collect(eachindex(data.ranges))
    hierarchy = _nvtx_hierarchy(data, indices)
    result = NvtxPushPop[]
    for i in indices
        range = data.ranges[i]
        stop = _nvtx_stop(data, range)
        duration = (stop - range.start_ns) * ns
        child_duration = get(hierarchy.covered, i, 0) * ns
        operation = string(_nvtx_domain_name(data, range), ':', range.label)
        stack = _nvtx_stack(hierarchy, i)
        push!(
            result,
            NvtxPushPop(;
                start_time=range.start_ns * ns,
                end_time=stop * ns,
                duration,
                child_duration,
                self_duration=duration - child_duration,
                operation,
                _nvtx_thread(range.thread)...,
                stack...,
                name_tree=repeat("  ", stack.level) * operation,
            ),
        )
    end
    return result
end

# Index launch calls by their host thread, then search only the calls starting
# within each range. A launch can belong to many overlapping ranges.
function _nvtx_launches(source, data)
    calls = Dict{Int64,Vector{NTuple{3,Int64}}}()
    for row in _table(source, :CUPTI_ACTIVITY_KIND_RUNTIME)
        ismissing(_field(row, :callchainId)) || continue
        correlation = _int_field(row, :correlationId)
        ismissing(correlation) && continue
        thread = _required(_int_field(row, :globalTid), "runtime globalTid")
        start, duration = _export_timing(row)
        call = (ustrip(ns, start), ustrip(ns, start + duration), correlation)
        push!(get!(Vector{NTuple{3,Int64}}, calls, thread), call)
    end
    foreach(sort!, values(calls))
    matches = Dict{Tuple{Int64,Int64},Vector{Int}}()
    for (i, range) in enumerate(data.ranges)
        range.same_thread || continue
        thread = _required(range.thread, "NVTX globalTid")
        haskey(calls, thread) || continue
        events = calls[thread]
        stop = _nvtx_stop(data, range)
        first_call = searchsortedfirst(events, (range.start_ns,); by=first)
        for j in first_call:length(events)
            start, finish, correlation = events[j]
            start > stop && break
            finish <= stop || continue
            indices = get!(Vector{Int}, matches, (thread & ~ID_MASK, correlation))
            if isempty(indices) || last(indices) != i
                push!(indices, i)
            end
        end
    end
    return matches
end

function _nvtx_gpu_key(row)
    correlation = _int_field(row, :correlationId)
    ismissing(correlation) && return nothing
    pid = _required(_int_field(row, :globalPid), "GPU globalPid")
    return (pid, correlation)
end

mutable struct NvtxSpan
    start_ns::Int64
    end_ns::Int64
    correlations::Set{Int64}
end

const NvtxGpuGroup = Tuple{Union{Missing,Int64},Union{Missing,Int64}}

function _nvtx_spans(source, data, group_by)
    group_by in (:all, :device, :stream) ||
        throw(ArgumentError("group_by must be :all, :device or :stream"))
    matches = _nvtx_launches(source, data)
    groups = Dict{NvtxGpuGroup,Dict{Int,NvtxSpan}}()
    found = false
    for key in (GPU_TABLES..., :CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS)
        table = _source_table(source, key)
        isnothing(table) && continue
        found = true
        for row in rows(table)
            launch = _nvtx_gpu_key(row)
            haskey(matches, launch) || continue
            device = group_by == :all ? missing : _int_field(row, :deviceId)
            stream = group_by == :stream ? _int_field(row, :streamId) : missing
            spans = get!(Dict{Int,NvtxSpan}, groups, (device, stream))
            start, duration = _export_timing(row)
            first_ns, last_ns = ustrip(ns, start), ustrip(ns, start + duration)
            for i in matches[launch]
                span = get!(spans, i) do
                    return NvtxSpan(first_ns, last_ns, Set{Int64}())
                end
                span.start_ns = min(first_ns, span.start_ns)
                span.end_ns = max(last_ns, span.end_ns)
                push!(span.correlations, launch[2])
            end
        end
    end
    found || throw(ArgumentError("report has no CUPTI GPU operation tables"))
    return groups
end

"""
    nvtx_gpu_projection_trace(source; group_by=:all)

Project NVTX ranges onto CUPTI kernel, memcpy, memset and memory decompression
events. Each range must fully contain the launching CUDA runtime call on the
same thread. Match by packed process and correlation ID, skipping runtime rows
with a non-null `callchainId`. Open ranges extend to the latest NVTX timestamp.

Each projected interval spans the earliest GPU start through the latest GPU
completion, including gaps. `gpu_operations` counts distinct launch correlation
IDs. Use `:device` or `:stream` for separate projections per device or per
device and stream. The stack describes the original CPU ranges with GPU work
in that group. Graph nodes are not reconstructed from graph metadata.
"""
function nvtx_gpu_projection_trace(source; group_by=:all)
    return _nvtx_projection(source, _nvtx_ranges(source), group_by)
end

function _nvtx_projection(source, data, group_by)
    result = NvtxProjection[]
    for ((device_id, stream_id), spans) in _nvtx_spans(source, data, group_by)
        indices = collect(keys(spans))
        hierarchy = _nvtx_hierarchy(data, indices)
        for i in indices
            range = data.ranges[i]
            domain = _nvtx_domain_name(data, range)
            span = spans[i]
            push!(
                result,
                NvtxProjection(;
                    operation=string(domain, ':', range.label),
                    label=range.label,
                    domain,
                    style=range.style,
                    start_time=span.start_ns * ns,
                    duration=(span.end_ns - span.start_ns) * ns,
                    original_start=range.start_ns * ns,
                    original_duration=(_nvtx_stop(data, range) - range.start_ns) * ns,
                    _nvtx_thread(range.thread)...,
                    device_id,
                    stream_id,
                    gpu_operations=length(span.correlations),
                    _nvtx_stack(hierarchy, i)...,
                ),
            )
        end
    end
    return sort!(
        result; by=r -> (r.start_time, -r.duration, r.range_id, r.device_id, r.stream_id)
    )
end

function _nvtx_time_stats(times)
    stats = _time_stats(times, 0)
    return (;
        stats.total_time,
        stats.average_time,
        stats.median_time,
        stats.min_time,
        stats.max_time,
        stats.std_dev,
    )
end

"""
    nvtx_gpu_projection_summary(source; group_by=:all)

Summarize [`nvtx_gpu_projection_trace`](@ref) by range name and style, with
optional device or stream grouping. `total_time` sums inclusive projected
durations. `total_range_time` sums the corresponding CPU range durations.
"""
function nvtx_gpu_projection_summary(source; group_by=:all)
    groups = Dict{Tuple{String,String,NvtxGpuGroup},Vector{NvtxProjection}}()
    for row in nvtx_gpu_projection_trace(source; group_by)
        key = (row.operation, row.style, (row.device_id, row.stream_id))
        push!(get!(Vector{NvtxProjection}, groups, key), row)
    end
    result = NvtxProjectionSummary[]
    for ((operation, style, (device_id, stream_id)), events) in groups
        times = [ustrip(ns, e.duration) for e in events]
        total_gpu_operations = sum(e -> e.gpu_operations, events)
        instances = length(events)
        push!(
            result,
            NvtxProjectionSummary(;
                operation,
                style,
                device_id,
                stream_id,
                _nvtx_time_stats(times)...,
                total_range_time=sum(e -> e.original_duration, events),
                instances,
                total_gpu_operations,
                average_gpu_operations=total_gpu_operations / instances,
                average_level=mean(e -> e.level, events),
                average_children=mean(e -> e.children, events),
            ),
        )
    end
    return sort!(
        result; by=r -> (-r.total_time, r.operation, r.style, r.device_id, r.stream_id)
    )
end

"""
    nvtx_kernel_summary(source; name=:demangled)

Group kernels with matching NVTX ranges by packed thread, range name, style
and kernel name. `name` accepts the naming options of [`gpu_trace`](@ref).
Each enclosing range contributes one kernel duration, including nested ranges
of the same name. The two instance counts use distinct range and kernel IDs.
Kernels without an enclosing NVTX range are omitted.
"""
function nvtx_kernel_summary(source; name=:demangled)
    name in keys(KERNEL_NAME_COLUMNS) ||
        throw(ArgumentError("name must be :demangled, :base or :mangled"))
    strings = _strings(source)
    data = _nvtx_ranges(source; strings)
    matches = _nvtx_launches(source, data)
    groups = Dict{Tuple{Int64,String,String,String},Vector{NTuple{3,Int64}}}()
    for (id, row) in enumerate(_table(source, :CUPTI_ACTIVITY_KIND_KERNEL))
        key = _nvtx_gpu_key(row)
        haskey(matches, key) || continue
        kernel = _kernel_name(row, strings, KERNEL_NAME_COLUMNS[name])
        _, duration = _export_timing(row)
        for i in matches[key]
            range = data.ranges[i]
            operation = string(_nvtx_domain_name(data, range), ':', range.label)
            group = (range.thread, operation, range.style, kernel)
            event = (range.id, id, ustrip(ns, duration))
            push!(get!(Vector{NTuple{3,Int64}}, groups, group), event)
        end
    end
    result = NvtxKernelSummary[]
    for ((thread, operation, style, kernel), events) in groups
        push!(
            result,
            NvtxKernelSummary(;
                operation,
                style,
                _nvtx_thread(thread)...,
                kernel,
                range_instances=length(Set(e[1] for e in events)),
                kernel_instances=length(Set(e[2] for e in events)),
                _nvtx_time_stats(last.(events))...,
            ),
        )
    end
    return sort!(
        result; by=r -> (r.operation, r.global_pid, r.tid, -r.total_time, r.style, r.kernel)
    )
end

"""
    nvtx_pace(source, name; session_start=0ns)

Measure successive completed NVTX ranges whose raw label equals `name` across
all domains and threads. Each iteration reports duration, gap from the previous
end (initially `session_start`) and running totals. Overlaps give negative gaps.
"""
function nvtx_pace(source, name::AbstractString; session_start=0ns)
    data = _nvtx_ranges(source)
    intervals = Tuple{Int64,Int64}[
        (range.start_ns, range.end_ns) for
        range in data.ranges if range.label == name && !ismissing(range.end_ns)
    ]
    return _pace(intervals, session_start)
end

"""
    nvtx_gpu_projection_pace(source, name; session_start=0ns)

Measure [`nvtx_pace`](@ref) on projected GPU intervals from completed
same-thread ranges with the raw label `name` across all devices and streams.
"""
function nvtx_gpu_projection_pace(source, name::AbstractString; session_start=0ns)
    data = _nvtx_ranges(source)
    filter!(r -> r.label == name && !ismissing(r.end_ns), data.ranges)
    intervals = Tuple{Int64,Int64}[]
    for spans in values(_nvtx_spans(source, data, :all)), span in values(spans)
        push!(intervals, (span.start_ns, span.end_ns))
    end
    sort!(intervals; by=t -> (t[1], -t[2]))
    return _pace(intervals, session_start)
end
