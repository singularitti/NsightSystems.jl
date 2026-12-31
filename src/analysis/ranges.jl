export nvtx_summary, nvtx_push_pop_summary, nvtx_start_end_summary, os_runtime_summary

Base.@kwdef struct NvtxSummary <: ReportRow
    time_fraction::Float64
    total_time::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
    operation::String
    style::String
end

Base.@kwdef struct OSRuntimeSummary <: ReportRow
    time_fraction::Float64
    total_time::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
    operation::Union{Missing,String}
    name_id::Union{Missing,Int64}
end

# Domain identifiers are process-local, while globalTid includes a 24-bit thread ID.
function _nvtx_domain(row)
    thread = _field(row, :globalTid)
    domain = _field(row, :domainId)
    if ismissing(thread) || ismissing(domain)
        return nothing
    end
    return (_int(thread) & ~ID_MASK, _int(domain))
end

struct NvtxRange
    id::Int
    start_ns::Int64
    end_ns::Union{Missing,Int64}
    thread::Union{Missing,Int64}
    same_thread::Bool
    domain::Union{Nothing,Tuple{Int64,Int64}}
    label::String
    style::String
    payload::Union{Missing,String}
end

function _nvtx_ranges(source; strings=_strings(source), style=nothing)
    domains = Dict{Tuple{Int64,Int64},Tuple{Int64,String}}()
    ranges = NvtxRange[]
    last_time = typemin(Int64)
    for (id, row) in enumerate(_table(source, :NVTX_EVENTS))
        start = _int_field(row, :start)
        stop = _int_field(row, :end)
        ismissing(start) || (last_time = max(last_time, start))
        ismissing(stop) || (last_time = max(last_time, stop))
        ismissing(start) && continue

        event_type = _int_field(row, :eventType, 0)
        if event_type == 75
            domain = _nvtx_domain(row)
            domain === nothing && continue
            label = get(strings, _int_field(row, :textId), _field(row, :text, ""))
            if !haskey(domains, domain) || start < domains[domain][1]
                domains[domain] = (start, label)
            end
        elseif event_type in (59, 60, 70, 71)
            kind = event_type in (59, 70) ? "PushPop" : "StartEnd"
            isnothing(style) || kind == style || continue
            if !ismissing(stop) && stop < start
                throw(ArgumentError("NVTX range ends before it starts"))
            end
            thread = _int_field(row, :globalTid)
            end_thread = _int_field(row, :endGlobalTid)
            same_thread = ismissing(end_thread) || isequal(thread, end_thread)
            label = get(strings, _int_field(row, :textId), _field(row, :text, ""))
            payload = _field(row, :jsonText)
            push!(
                ranges,
                NvtxRange(
                    id,
                    start,
                    stop,
                    thread,
                    same_thread,
                    _nvtx_domain(row),
                    label,
                    kind,
                    payload,
                ),
            )
        end
    end
    return (; ranges, domains, last_time)
end

_nvtx_domain_name(data, range) = get(data.domains, range.domain, (0, ""))[2]

_nvtx_stop(data, range) = coalesce(range.end_ns, data.last_time)

function _nvtx_summary(data)
    groups = Dict{Tuple{String,String},Vector{Int64}}()
    overall = Int64(0)
    for range in data.ranges
        duration = _nvtx_stop(data, range) - range.start_ns
        domain_name = _nvtx_domain_name(data, range)
        operation = string(domain_name, ':', range.label)
        push!(get!(Vector{Int64}, groups, (operation, range.style)), duration)
        overall += duration
    end
    result = NvtxSummary[
        NvtxSummary(; _time_stats(durations, overall)..., operation, style) for
        ((operation, style), durations) in groups
    ]
    return sort!(result; by=row -> (-row.total_time, row.operation, row.style))
end

"""
    nvtx_summary(source)

Summarize NVTX push/pop and start/end ranges from the exported `NVTX_EVENTS`
table. A range without an end is counted through the latest timestamp observed
in that table. Each row groups a `domain:range` name and range style, and
`time_fraction` is its share of the summed range durations, including overlaps.
"""
nvtx_summary(source) = _nvtx_summary(_nvtx_ranges(source))

"""
    nvtx_push_pop_summary(source)

Like [`nvtx_summary`](@ref), with counts and time fractions for push/pop ranges only.
"""
nvtx_push_pop_summary(source) = _nvtx_summary(_nvtx_ranges(source; style="PushPop"))

"""
    nvtx_start_end_summary(source)

Like [`nvtx_summary`](@ref), with counts and time fractions for start/end ranges only.
"""
nvtx_start_end_summary(source) = _nvtx_summary(_nvtx_ranges(source; style="StartEnd"))

"""
    os_runtime_summary(source)

Summarize completed OS runtime API calls (event class 27) from the exported
`OSRT_API` table, grouping by the original `name_id`. Function names are
resolved through `StringIds` when available. The time fraction is relative
to the sum of all included call durations.
"""
function os_runtime_summary(source)
    strings = _strings(source)
    groups = Dict{Union{Missing,Int64},Vector{Int64}}()
    overall = Int64(0)
    for row in _table(source, :OSRT_API)
        _int_field(row, :eventClass, 0) == 27 || continue
        start = _int_field(row, :start)
        stop = _int_field(row, :end)
        (ismissing(start) || ismissing(stop)) && continue
        duration = stop - start
        duration >= 0 || throw(ArgumentError("OS runtime call ends before it starts"))
        name_id = _int_field(row, :nameId)
        push!(get!(Vector{Int64}, groups, name_id), duration)
        overall += duration
    end
    result = OSRuntimeSummary[
        OSRuntimeSummary(;
            _time_stats(durations, overall)...,
            operation=get(strings, name_id, missing),
            name_id,
        ) for (name_id, durations) in groups
    ]
    return sort!(result; by=row -> (-row.total_time, row.name_id))
end
