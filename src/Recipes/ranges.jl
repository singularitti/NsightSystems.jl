export nvtx_sum, osrt_sum

const NvtxRow = _summary_row(ExportTimeStats, @NamedTuple{operation::String, style::String})
const OsrtRow = _summary_row(
    ExportTimeStats,
    @NamedTuple{operation::Union{Missing,String}, name_id::Union{Missing,Int64}},
)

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
    start_ns::Int64
    end_ns::Union{Missing,Int64}
    domain::Union{Nothing,Tuple{Int64,Int64}}
    label::String
    style::String
end

"""
    nvtx_sum(source)

Summarize NVTX push/pop and start/end ranges from the exported `NVTX_EVENTS`
table. A range without an end is counted through the latest timestamp observed
in that table. Each row groups a `domain:range` name and range style, and
`time_fraction` is its share of the summed range durations, including overlaps.
"""
function nvtx_sum(source)
    strings = _strings(source)
    domains = Dict{Tuple{Int64,Int64},Tuple{Int64,String}}()
    ranges = NvtxRange[]
    last_time = typemin(Int64)
    for row in _table(source, :NVTX_EVENTS)
        first = _int(_field(row, :start))
        last = _int(_field(row, :end))
        ismissing(first) || (last_time = max(last_time, first))
        ismissing(last) || (last_time = max(last_time, last))
        ismissing(first) && continue

        event_type = _int(_field(row, :eventType, 0))
        if event_type == 75
            domain = _nvtx_domain(row)
            domain === nothing && continue
            label = get(strings, _int(_field(row, :textId)), _field(row, :text, ""))
            if !haskey(domains, domain) || first < domains[domain][1]
                domains[domain] = (first, label)
            end
        elseif event_type in (59, 60, 70, 71)
            style = event_type in (59, 70) ? "PushPop" : "StartEnd"
            label = get(strings, _int(_field(row, :textId)), _field(row, :text, ""))
            push!(ranges, NvtxRange(first, last, _nvtx_domain(row), label, style))
        end
    end

    groups = Dict{Tuple{String,String},Vector{Int64}}()
    overall = Int64(0)
    for range in ranges
        last = coalesce(range.end_ns, last_time)
        duration = last - range.start_ns
        duration >= 0 || throw(ArgumentError("NVTX range ends before it starts"))
        domain_name = get(domains, range.domain, (0, ""))[2]
        operation = string(domain_name, ':', range.label)
        push!(get!(Vector{Int64}, groups, (operation, range.style)), duration)
        overall += duration
    end
    result = NvtxRow[
        (; _time_stats(durations, overall)..., operation, style) for
        ((operation, style), durations) in groups
    ]
    return sort!(result; by=row -> (-row.total_time, row.operation, row.style))
end

"""
    osrt_sum(source)

Summarize completed OS runtime API calls (event class 27) from the exported
`OSRT_API` table, grouping by the original `name_id`. Function names are
resolved through `StringIds` when available. The time fraction is relative
to the sum of all included call durations.
"""
function osrt_sum(source)
    strings = _strings(source)
    groups = Dict{Union{Missing,Int64},Vector{Int64}}()
    overall = Int64(0)
    for row in _table(source, :OSRT_API)
        _int(_field(row, :eventClass, 0)) == 27 || continue
        first = _int(_field(row, :start))
        last = _int(_field(row, :end))
        (ismissing(first) || ismissing(last)) && continue
        duration = last - first
        duration >= 0 || throw(ArgumentError("OS runtime call ends before it starts"))
        name_id = _int(_field(row, :nameId))
        push!(get!(Vector{Int64}, groups, name_id), duration)
        overall += duration
    end
    result = OsrtRow[
        (;
            _time_stats(durations, overall)...,
            operation=get(strings, name_id, missing),
            name_id,
        ) for (name_id, durations) in groups
    ]
    return sort!(result; by=row -> (-row.total_time, row.name_id))
end
