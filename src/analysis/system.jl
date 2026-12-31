export unified_memory_cpu_page_fault_summary, unified_memory_summary
export unified_memory_total_summary, syscall_summary, openmp_summary, openacc_summary
export green_context_summary

"CPU faults grouped by the faulting instruction and its optional source location."
Base.@kwdef struct UnifiedMemoryCpuPageFaultSummary <: ReportRow
    "Number of CPU page fault records at this location"
    cpu_page_faults::Int64
    "Instruction address or function name from StringIds"
    cpu_instruction::Union{Missing,String}
    "Source file from StringIds, if recorded"
    source_file::Union{Missing,String}
    "Line number within the source file"
    source_line::Union{Missing,Int64}
end

"Unified memory activity for one virtual address, in bytes, faults and bytes per second."
Base.@kwdef struct UnifiedMemorySummary <: ReportRow
    "Base address shared by these fault or migration records"
    virtual_address::Union{Missing,Int64}
    "Bytes migrated to the device"
    host_to_device_bytes::Union{Missing,Int64}
    "Bytes migrated to the host"
    device_to_host_bytes::Union{Missing,Int64}
    "Number of CPU fault records"
    cpu_page_faults::Union{Missing,Int64}
    "Sum of GPU numberOfPageFaults values"
    gpu_page_faults::Union{Missing,Int64}
    "Bytes migrated in either direction per second of transfer time"
    migration_bytes_per_second::Union{Missing,Float64}
end

"Unified memory migration bytes, fault counts and observed address bounds."
Base.@kwdef struct UnifiedMemoryTotalSummary <: ReportRow
    "Bytes migrated to the device across all addresses"
    host_to_device_bytes::Union{Missing,Int64}
    "Bytes migrated to the host across all addresses"
    device_to_host_bytes::Union{Missing,Int64}
    "Number of CPU fault records across all addresses"
    cpu_page_faults::Int64
    "Total GPU faults across all addresses"
    gpu_page_faults::Union{Missing,Int64}
    "Lowest recorded fault or migration base address"
    minimum_virtual_address::Union{Missing,Int64}
    "Highest recorded fault or migration base address"
    maximum_virtual_address::Union{Missing,Int64}
end

"""
    unified_memory_cpu_page_fault_summary(source)

Count faults in `CUDA_UM_CPU_PAGE_FAULT_EVENTS` by instruction, source file and
line number. Resolve instruction addresses or function names and file names
through `StringIds`. Unrecorded source locations are `missing`.
"""
function unified_memory_cpu_page_fault_summary(source)
    strings = _strings(source)
    counts = Dict{NTuple{3,Union{Missing,Int64}},Int64}()
    for row in _table(source, :CUDA_UM_CPU_PAGE_FAULT_EVENTS)
        location = (
            _int_field(row, :CpuInstruction, _field(row, :cpuInstruction)),
            _int_field(row, :SourceFile, _field(row, :sourceFile)),
            _int_field(row, :SourceLine, _field(row, :sourceLine)),
        )
        counts[location] = get(counts, location, 0) + 1
    end
    result = UnifiedMemoryCpuPageFaultSummary[
        UnifiedMemoryCpuPageFaultSummary(;
            cpu_page_faults=count,
            cpu_instruction=get(strings, instruction, missing),
            source_file=get(strings, file, missing),
            source_line=line,
        ) for ((instruction, file, line), count) in counts
    ]
    return sort!(
        result;
        by=r -> (-r.cpu_page_faults, r.cpu_instruction, r.source_file, r.source_line),
    )
end

Base.@kwdef mutable struct UnifiedMemoryActivity
    host_to_device_bytes::Union{Missing,Int64} = missing
    device_to_host_bytes::Union{Missing,Int64} = missing
    cpu_page_faults::Union{Missing,Int64} = missing
    gpu_page_faults::Union{Missing,Int64} = missing
    migration_ns::Int64 = 0
end

# A lookup returns either a per-address accumulator or a single shared total.
function _collect_unified_memory!(lookup, source)
    for row in _table(source, :CUDA_UM_CPU_PAGE_FAULT_EVENTS; optional=true)
        activity = lookup(_int_field(row, :address))
        activity.cpu_page_faults = coalesce(activity.cpu_page_faults, 0) + 1
    end
    for row in _table(source, :CUDA_UM_GPU_PAGE_FAULT_EVENTS; optional=true)
        activity = lookup(_int_field(row, :address))
        faults = _required(_int_field(row, :numberOfPageFaults), "numberOfPageFaults")
        activity.gpu_page_faults = coalesce(activity.gpu_page_faults, 0) + faults
    end
    for row in _table(source, :CUPTI_ACTIVITY_KIND_MEMCPY; optional=true)
        kind = _int_field(row, :copyKind, 0)
        kind in (11, 12) || continue
        activity = lookup(_int_field(row, :virtualAddress))
        bytes = _required(_int_field(row, :bytes), "bytes")
        bytes >= 0 || throw(ArgumentError("negative unified memory migration size"))
        if kind == 11
            activity.host_to_device_bytes =
                coalesce(activity.host_to_device_bytes, 0) + bytes
        else
            activity.device_to_host_bytes =
                coalesce(activity.device_to_host_bytes, 0) + bytes
        end
        _, duration = _export_timing(row)
        activity.migration_ns += ustrip(ns, duration)
    end
    return nothing
end

"""
    unified_memory_summary(source; rows=10)

Summarize CPU and GPU page faults from the `CUDA_UM_*_PAGE_FAULT_EVENTS` tables
and migrations from `CUPTI_ACTIVITY_KIND_MEMCPY` (copy kinds 11 and 12).
Order addresses by bytes per second, dividing the combined byte count by the
sum of transfer durations. Unobserved counts and throughput for zero elapsed
time are `missing`. Use a negative `rows` to return all addresses.
"""
function unified_memory_summary(source; rows::Integer=10)
    groups = Dict{Union{Missing,Int64},UnifiedMemoryActivity}()
    _collect_unified_memory!(source) do address
        return get!(UnifiedMemoryActivity, groups, address)
    end
    result = UnifiedMemorySummary[]
    for (address, activity) in groups
        sent = activity.host_to_device_bytes
        received = activity.device_to_host_bytes
        bytes = coalesce(sent, 0) + coalesce(received, 0)
        duration = activity.migration_ns
        push!(
            result,
            UnifiedMemorySummary(;
                virtual_address=address,
                host_to_device_bytes=sent,
                device_to_host_bytes=received,
                cpu_page_faults=activity.cpu_page_faults,
                gpu_page_faults=activity.gpu_page_faults,
                migration_bytes_per_second=if iszero(duration)
                    missing
                else
                    bytes * 1e9 / duration
                end,
            ),
        )
    end
    sort!(result; by=r -> (-r.migration_bytes_per_second, r.virtual_address))
    0 <= rows < length(result) && resize!(result, rows)
    return result
end

"""
    unified_memory_total_summary(source)

Return one row with byte counts and fault totals across all addresses from
the same export tables as [`unified_memory_summary`](@ref). Address bounds
include every recorded fault and migration base address. Missing byte counts
or GPU fault totals indicate that no corresponding events were recorded.
"""
function unified_memory_total_summary(source)
    total = UnifiedMemoryActivity(; cpu_page_faults=0)
    low = high = missing
    _collect_unified_memory!(source) do address
        if !ismissing(address)
            low = min(coalesce(low, address), address)
            high = max(coalesce(high, address), address)
        end
        return total
    end
    return [
        UnifiedMemoryTotalSummary(;
            host_to_device_bytes=total.host_to_device_bytes,
            device_to_host_bytes=total.device_to_host_bytes,
            cpu_page_faults=total.cpu_page_faults,
            gpu_page_faults=total.gpu_page_faults,
            minimum_virtual_address=low,
            maximum_virtual_address=high,
        ),
    ]
end

"Timing statistics in nanoseconds for one syscall, OpenMP or OpenACC event group."
Base.@kwdef struct SystemEventSummary <: ReportRow
    "Fraction of the summed durations in this report"
    time_fraction::Float64
    "Sum of event durations in nanoseconds, including overlaps"
    total_time::IntegerNanosecond
    "Number of completed events"
    instances::Int
    "Arithmetic mean duration in nanoseconds"
    average_time::Nanosecond
    "Median duration in nanoseconds"
    median_time::Nanosecond
    "Shortest duration in nanoseconds"
    min_time::IntegerNanosecond
    "Longest duration in nanoseconds"
    max_time::IntegerNanosecond
    "Sample standard deviation in nanoseconds, zero for a single observation"
    std_dev::Nanosecond
    "Original export table, missing when grouping across OpenACC tables"
    source::Union{Missing,String}
    "Resolved event name, including source location for OpenACC when available"
    operation::Union{Missing,String}
    "Original name identifier when grouping by nameId"
    name_id::Union{Missing,Int64}
end

function _openacc_operation(row, strings, name)
    file_id = _int_field(row, :srcFile)
    ismissing(file_id) && return name
    file = get(strings, file_id, missing)
    line = _int_field(row, :lineNo)
    any(ismissing, (name, file, line)) && return missing
    return string(name, '@', file, ':', line)
end

function _system_event_summary(source, tables; openacc=false)
    strings = _strings(source)
    groups = Dict{
        Tuple{Union{Missing,String},Union{Missing,String},Union{Missing,Int64}},
        Vector{Int64},
    }()
    overall = Int64(0)
    for table in tables
        table_name = string(table)
        for row in _table(source, table)
            table == :SYSCALL && _int_field(row, :eventClass, 0) != 107 && continue
            start = _int_field(row, :start)
            stop = _int_field(row, :end)
            (ismissing(start) || ismissing(stop)) && continue
            duration = stop - start
            duration >= 0 || throw(ArgumentError("$table event ends before it starts"))
            name_id = _int_field(row, :nameId)
            name = get(strings, name_id, missing)
            key = if openacc
                (missing, _openacc_operation(row, strings, name), missing)
            else
                (table_name, name, name_id)
            end
            push!(get!(Vector{Int64}, groups, key), duration)
            overall += duration
        end
    end
    result = SystemEventSummary[
        SystemEventSummary(;
            _time_stats(times, overall)..., source=table, operation, name_id
        ) for ((table, operation, name_id), times) in groups
    ]
    return sort!(result; by=r -> (-r.total_time, r.source, r.operation, r.name_id))
end

"""
    syscall_summary(source)

Summarize completed calls in `SYSCALL` with event class 107 by original
`nameId`, resolving names through `StringIds`. Times are in nanoseconds and
fractions use the summed duration of included calls.
"""
syscall_summary(source) = _system_event_summary(source, (:SYSCALL,))

"""
    openmp_summary(source)

Summarize completed `OPENMP_EVENT_KIND_*` events in nanoseconds, grouping by
export table and original `nameId`. Time fractions use the summed duration
across all included OpenMP tables.
"""
function openmp_summary(source)
    tables = filter(t -> startswith(string(t), "OPENMP_EVENT_KIND_"), _table_names(source))
    return _system_event_summary(source, tables)
end

"""
    openacc_summary(source)

Summarize completed `CUPTI_ACTIVITY_KIND_OPENACC_*` events in nanoseconds.
Group across tables by resolved name, appending `@file:line` for events with
source locations. The group can span several name IDs and tables, so
`name_id` and `source` are `missing`. Time fractions use all included events.
"""
function openacc_summary(source)
    tables = filter(
        t -> startswith(string(t), "CUPTI_ACTIVITY_KIND_OPENACC_"), _table_names(source)
    )
    return _system_event_summary(source, tables; openacc=true)
end

"CUDA green context identifiers, processor counts and workqueue resources at creation."
Base.@kwdef struct GreenContextSummary <: ReportRow
    "CUDA device identifier"
    device_id::Int64
    "Green context identifier"
    context_id::Int64
    "Parent context identifier"
    parent_context_id::Union{Missing,Int64}
    "Number of allocated streaming multiprocessors"
    multiprocessors::Union{Missing,Int64}
    "Number of allocated texture processing clusters"
    tpc_count::Union{Missing,Int64}
    "Zero-based cluster index ranges, or the original mask if parsing fails"
    tpcs::Union{Missing,String}
    "Workqueue resource identifier"
    workqueue_resource_id::Union{Missing,Int64}
    "Requested workqueue concurrency limit"
    workqueue_concurrency_limit::Union{Missing,Int64}
    "CUDA workqueue sharing scope code and label"
    workqueue_sharing_scope::Union{Missing,String}
    "Number of workqueue channels assigned at creation"
    workqueue_channel_count::Union{Missing,Int64}
    "Channel identifiers recorded at creation"
    workqueue_channel_ids::Union{Missing,String}
end

# A run of set bits can extend across the boundary between two 32-bit words.
function _tpc_ranges(mask)
    (ismissing(mask) || isempty(mask)) && return missing
    ranges = String[]
    first_bit = nothing
    offset = 0
    for word in split(mask, ',')
        bits = tryparse(Int64, word)
        isnothing(bits) && return mask
        for bit in 0:31
            if isodd(bits >> bit)
                isnothing(first_bit) && (first_bit = offset)
            elseif !isnothing(first_bit)
                push!(ranges, _tpc_range(first_bit, offset - 1))
                first_bit = nothing
            end
            offset += 1
        end
    end
    isnothing(first_bit) || push!(ranges, _tpc_range(first_bit, offset - 1))
    return isempty(ranges) ? "none" : join(ranges, ',')
end

_tpc_range(a, b) = a == b ? string(a) : string(a, '-', b)

function _workqueue_scope(scope)
    ismissing(scope) && return missing
    label = if scope == 0
        "DEVICE_CTX"
    elseif scope == 1
        "GREEN_CTX_BALANCED"
    else
        "UNKNOWN"
    end
    return "$scope ($label)"
end

"""
    green_context_summary(source)

Read green contexts (`isGreenContext == 1`) from `TARGET_INFO_CUDA_CONTEXT_INFO`,
ordered by device and context ID. Show allocated texture processing clusters
(TPCs) as zero-based index ranges. Workqueue channel counts and IDs describe
the assignment at context creation and are `missing` when unavailable.
"""
function green_context_summary(source)
    result = GreenContextSummary[]
    for row in _table(source, :TARGET_INFO_CUDA_CONTEXT_INFO)
        _int_field(row, :isGreenContext, 0) == 1 || continue
        push!(
            result,
            GreenContextSummary(;
                device_id=_required(_int_field(row, :deviceId), "deviceId"),
                context_id=_required(_int_field(row, :contextId), "contextId"),
                parent_context_id=_int_field(row, :parentContextId),
                multiprocessors=_int_field(row, :numMultiprocessors),
                tpc_count=_int_field(row, :numTpcs),
                tpcs=_tpc_ranges(_text(_field(row, :tpcMask))),
                workqueue_resource_id=_int_field(row, :workqueueResourceId),
                workqueue_concurrency_limit=_int_field(row, :workqueueConcurrencyLimit),
                workqueue_sharing_scope=_workqueue_scope(
                    _int_field(row, :workqueueSharingScope)
                ),
                workqueue_channel_count=_int_field(row, :workqueueChannelCount),
                workqueue_channel_ids=_text(_field(row, :workqueueChannelIds)),
            ),
        )
    end
    return sort!(result; by=r -> (r.device_id, r.context_id))
end
