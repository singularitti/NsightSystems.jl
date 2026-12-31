export api_synchronizations, asynchronous_memcpy, synchronous_memcpy, synchronous_memset
export dx12_memory_operations, gpu_gap_diagnostics, low_gpu_utilization

# Rule filters retain the original event times, including events straddling a bound.
# Correlated runtime calls may lie entirely outside the GPU selection.
function _diagnostic_nvtx(source, strings, nvtx)
    selector = match(r"^(.*)/(\d+)$", nvtx)
    name, index = if isnothing(selector)
        nvtx, 0
    else
        selector[1], parse(Int, selector[2])
    end
    data = _nvtx_ranges(source; strings)
    sort!(data.ranges; by=r -> (r.start_ns, r.id))
    for range in data.ranges
        (ismissing(range.end_ns) || ismissing(range.thread)) && continue
        domain = _nvtx_domain_name(data, range)
        label = isempty(domain) ? range.label : string(range.label, '@', domain)
        label == name || continue
        index == 0 && return range.start_ns, range.end_ns, range.thread
        index -= 1
    end
    return throw(ArgumentError("no matching completed NVTX range for '$nvtx'"))
end

_diagnostic_ns(t::Quantity) = ustrip(ns, t)
_diagnostic_ns(t::Real) = t

function _diagnostic_filter(source, strings; start=nothing, stop=nothing, nvtx=nothing)
    lo, hi, thread = if isnothing(nvtx)
        isnothing(start) && isnothing(stop) ? typemin(Int64) : 0, typemax(Int64), nothing
    else
        _diagnostic_nvtx(source, strings, nvtx)
    end
    isnothing(start) || (lo = _diagnostic_ns(start))
    isnothing(stop) || (hi = _diagnostic_ns(stop))
    isfinite(lo) && isfinite(hi) && lo <= hi ||
        throw(ArgumentError("expected finite times with start <= stop"))
    return (; lo, hi, thread)
end

_diagnostic_pid(id) = (id >> 24) & ID_MASK

function _diagnostic_name(row, strings)
    name = get(strings, _int_field(row, :nameId), _field(row, :name))
    return _required(name, "event name from StringIds")
end

function _diagnostic_interval(row, bounds, id; threaded=true)
    if !isnothing(bounds.thread)
        tid = bounds.thread
        (id & ~ID_MASK) == (tid & ~ID_MASK) || return nothing
        if threaded && (tid & ID_MASK) != _diagnostic_pid(tid) && id != tid
            return nothing
        end
    end
    start = _int_field(row, :start)
    stop = _int_field(row, :end)
    (ismissing(start) || ismissing(stop)) && return nothing
    stop >= start || throw(ArgumentError("event ends before it starts"))
    return start < bounds.hi && stop >= bounds.lo ? (start, stop) : nothing
end

function _diagnostic_results!(result, limit; by=r -> (-r.duration, r.start_time))
    limit isa Integer && limit >= -1 || throw(ArgumentError("invalid row limit"))
    sort!(result; by)
    return 0 <= limit < length(result) ? resize!(result, limit) : result
end

"CUDA synchronization call with its original runtime name and calling thread."
struct ApiSynchronization <: ReportRow
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    global_pid::Int64
    pid::Int64
    tid::Int64
    operation::String
end

"""
    api_synchronizations(source; process=-1, thread=-1, rows=50, start=nothing,
                         stop=nothing, nvtx=nothing)

List runtime calls to `cudaDeviceSynchronize` and `cudaStreamSynchronize`, longest
first. Durations include all time inside the call. A match alone does not establish
how much time the host spent waiting. Negative process and thread IDs select all.

All diagnostics accept an exported table source such as a [`Report`](@ref).
Set `rows=-1` to return every match. Times are in nanoseconds or Unitful times.
Keep whole events starting before `stop` and ending at or after `start`. Use
`nvtx="range@domain/1"` to select the second completed range of that name.
The domain and zero-based occurrence are optional. Explicit bounds override
the corresponding NVTX times. Do not combine NVTX with process or thread IDs.
"""
function api_synchronizations(
    source; process=-1, thread=-1, rows=50, nvtx=nothing, kwargs...
)
    if !isnothing(nvtx) && (process >= 0 || thread >= 0)
        throw(ArgumentError("cannot combine NVTX with process or thread filters"))
    end
    strings = _strings(source)
    bounds = _diagnostic_filter(source, strings; nvtx, kwargs...)
    result = ApiSynchronization[]
    for row in _table(source, :CUPTI_ACTIVITY_KIND_RUNTIME)
        name = _diagnostic_name(row, strings)
        occursin(r"^cuda(Device|Stream)Synchronize"i, name) || continue
        id = _required(_int_field(row, :globalTid), "globalTid")
        pid, tid = _diagnostic_pid(id), id & ID_MASK
        process >= 0 && process != pid && continue
        thread >= 0 && thread != tid && continue
        timing = _diagnostic_interval(row, bounds, id)
        isnothing(timing) && continue
        start, stop = timing
        push!(
            result,
            ApiSynchronization(
                start * ns, (stop - start) * ns, id & ~ID_MASK, pid, tid, name
            ),
        )
    end
    return _diagnostic_results!(result, rows)
end

"GPU memory operation matched to a runtime call by packed process and correlation ID."
Base.@kwdef struct CudaMemoryDiagnostic <: ReportRow
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    global_pid::Int64
    pid::Int64
    correlation_id::Int64
    operation::String
    bytes::Int64
    device_id::Union{Missing,Int64}
    context_id::Union{Missing,Int64}
    green_context_id::Union{Missing,Int64}
    stream_id::Union{Missing,Int64}
    "Memory type for memset, or the source type for memcpy"
    source_memory_kind::Union{Missing,String}
    "Destination type for memcpy, missing for memset"
    destination_memory_kind::Union{Missing,String}
    copy_kind::Union{Missing,Int64}
end

"""
    asynchronous_memcpy(source; rows=50, start=nothing, stop=nothing, nvtx=nothing)

Find asynchronous CUDA copies involving pageable memory. Such copies can block
the caller. Times describe GPU activity, not host waits. See [`api_synchronizations`](@ref)
for filter options.
"""
asynchronous_memcpy(source; kwargs...) = _memory_diagnostics(source, :async; kwargs...)

"""
    synchronous_memcpy(source; rows=50, start=nothing, stop=nothing, nvtx=nothing)

Flag synchronous CUDA copies except transfers within one device and host-to-device
copies of at most 64,000 bytes. Filter on GPU times as in [`api_synchronizations`](@ref).
"""
synchronous_memcpy(source; kwargs...) = _memory_diagnostics(source, :sync; kwargs...)

"""
    synchronous_memset(source; rows=50, start=nothing, stop=nothing, nvtx=nothing)

Find synchronous CUDA fills of pinned or managed memory. The `source_memory_kind`
column describes the allocation being filled. Filter on GPU times as in
[`api_synchronizations`](@ref).
"""
synchronous_memset(source; kwargs...) = _memory_diagnostics(source, :set; kwargs...)

function _memory_diagnostics(source, mode; rows=50, kwargs...)
    strings = _strings(source)
    bounds = _diagnostic_filter(source, strings; kwargs...)
    kinds = _export_labels(source, :ENUM_CUDA_MEM_KIND, :label)
    calls = Dict{Tuple{Int64,Int64},Vector{String}}()
    prefix = mode == :set ? r"^cudaMemset"i : r"^cudaMemcpy"i
    for row in _table(source, :CUPTI_ACTIVITY_KIND_RUNTIME)
        name = _diagnostic_name(row, strings)
        occursin(prefix, name) && occursin(r"async"i, name) == (mode == :async) || continue
        corr = _int_field(row, :correlationId)
        ismissing(corr) && continue
        id = _required(_int_field(row, :globalTid), "globalTid")
        push!(get!(Vector{String}, calls, (id & ~ID_MASK, corr)), name)
    end

    result = CudaMemoryDiagnostic[]
    table = mode == :set ? :CUPTI_ACTIVITY_KIND_MEMSET : :CUPTI_ACTIVITY_KIND_MEMCPY
    for row in _table(source, table)
        corr = _int_field(row, :correlationId)
        ismissing(corr) && continue
        global_pid = _required(_int_field(row, :globalPid), "globalPid")
        names = get(calls, (global_pid, corr), nothing)
        isnothing(names) && continue
        timing = _diagnostic_interval(row, bounds, global_pid; threaded=false)
        isnothing(timing) && continue
        start, stop = timing
        src = _int_field(row, mode == :set ? :memKind : :srcKind)
        dst = _int_field(row, :dstKind)
        bytes = _required(_int_field(row, :bytes), "bytes")
        copy_kind = _int_field(row, :copyKind)
        if mode == :set
            coalesce(src, -1) in (1, 4) || continue
        elseif mode == :async
            (src === 0 || dst === 0) || continue
        else
            copy_kind === 1 && bytes <= 64000 && continue
            device = _int_field(row, :srcDeviceId)
            !ismissing(device) && device === _int_field(row, :dstDeviceId) && continue
        end
        green = _int_field(row, :greenContextId, 0)
        for operation in names
            push!(
                result,
                CudaMemoryDiagnostic(;
                    start_time=start * ns,
                    duration=(stop - start) * ns,
                    global_pid,
                    pid=_diagnostic_pid(global_pid),
                    correlation_id=corr,
                    operation,
                    bytes,
                    device_id=_int_field(row, :deviceId),
                    context_id=_int_field(row, :contextId),
                    green_context_id=iszero(green) ? missing : green,
                    stream_id=_int_field(row, :streamId),
                    source_memory_kind=get(kinds, src, missing),
                    destination_memory_kind=get(kinds, dst, missing),
                    copy_kind,
                ),
            )
        end
    end
    return _diagnostic_results!(result, rows)
end

"A DX12 allocation or resource transfer flagged by the memory operation rule."
struct Dx12MemoryOperation <: ReportRow
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    global_pid::Int64
    pid::Int64
    tid::Int64
    device_id::Union{Missing,Int64}
    operation::String
    warning_type::String
    heap_type::Union{Missing,Int64}
end

function _dx12_warning(name, row, heap)
    page = _int_field(row, :cpuPageProperty)
    if name == "ID3D12Resource::ReadFromSubresource"
        heap === 1 && return "D3D12_READ_FROM_UPLOAD_HEAP_SUBRESOURCE"
        page === 2 && return "D3D12_READ_FROM_SUBRESOURCE_TO_WRITE_COMBINE_PAGE"
    elseif name == "ID3D12Resource::WriteToSubresource"
        heap === 2 && return "D3D12_WRITE_TO_READBACK_HEAP_SUBRESOURCE"
        page === 3 && return "D3D12_WRITE_TO_SUBRESOURCE_FROM_WRITE_BACK_PAGE"
    elseif iszero(_int_field(row, :heapFlags, -1) & 0x1000)
        occursin(r"^ID3D12Device::CreateHeap"i, name) &&
            return "D3D12_HEAP_CREATED_WITH_ZEROING"
        occursin(r"^ID3D12Device::CreateCommittedResource"i, name) &&
            return "D3D12_COMMITTED_RESOURCE_CREATED_WITH_ZEROING"
    end
    return nothing
end

"""
    dx12_memory_operations(source; rows=50, start=nothing, stop=nothing, nvtx=nothing)

Flag DX12 heap or committed resource creation with zeroing, reads from upload
heaps or write-combined pages, and writes to readback heaps or write-back pages.
A heap warning takes precedence over a page warning. See [`api_synchronizations`](@ref)
for filter options.
"""
function dx12_memory_operations(source; rows=50, kwargs...)
    strings = _strings(source)
    bounds = _diagnostic_filter(source, strings; kwargs...)
    calls = Dict{Int64,Tuple{Int64,Int64,Int64,String}}()
    for row in _table(source, :DX12_API)
        name = _diagnostic_name(row, strings)
        occursin(r"^ID3D12(Device::Create|Resource::(ReadFrom|WriteTo))"i, name) || continue
        id = _required(_int_field(row, :globalTid), "globalTid")
        timing = _diagnostic_interval(row, bounds, id)
        isnothing(timing) && continue
        calls[_int_field(row, :id)] = (timing..., id, name)
    end
    result = Dx12MemoryOperation[]
    for row in _table(source, :DX12_MEMORY_OPERATION)
        call = get(calls, _int_field(row, :traceEventId), nothing)
        isnothing(call) && continue
        start, stop, id, name = call
        heap = _int_field(row, :heapType)
        warning = _dx12_warning(name, row, heap)
        isnothing(warning) && continue
        push!(
            result,
            Dx12MemoryOperation(
                start * ns,
                (stop - start) * ns,
                id & ~ID_MASK,
                _diagnostic_pid(id),
                id & ID_MASK,
                _int_field(row, :gpu),
                name,
                warning,
                heap,
            ),
        )
    end
    return _diagnostic_results!(result, rows)
end

struct DiagnosticActivity
    start::Int64
    stop::Int64
    context::Union{Missing,Int64}
end

_last_activity(events) = reduce((a, b) -> a.stop >= b.stop ? a : b, events)

const PROFILING_OVERHEAD = (
    cuda=(
        "CUDA profiling overhead",
        "CUDA profiling data flush overhead",
        "CUDA profiling stop overhead",
    ),
    vulkan=("Vulkan profiling overhead",),
    opengl=("OpenGL profiling overhead",),
    dx12=("DX12 profiling overhead",),
)

function _diagnostic_activity(source; kwargs...)
    strings = _strings(source)
    bounds = _diagnostic_filter(source, strings; kwargs...)
    groups = Dict{Tuple{Symbol,Int64,Int64},Vector{DiagnosticActivity}}()
    found = false
    for (api, tables) in (
        (:cuda, GPU_TABLES),
        (:vulkan, (:VULKAN_WORKLOAD,)),
        (:opengl, (:OPENGL_WORKLOAD,)),
        (:dx12, (:DX12_WORKLOAD,)),
    )
        threaded = api != :cuda
        for table in tables
            data = _source_table(source, table)
            isnothing(data) && continue
            found = true
            for row in rows(data)
                _int_field(row, :start, 0) > 0 || continue
                id = _required(
                    _int_field(row, threaded ? :globalTid : :globalPid), "process"
                )
                timing = _diagnostic_interval(row, bounds, id; threaded)
                isnothing(timing) && continue
                device = _required(_int_field(row, threaded ? :gpu : :deviceId), "device")
                context = _int_field(row, api == :dx12 ? :shortContextId : :contextId)
                key = (api, threaded ? id & ~ID_MASK : id, device)
                push!(
                    get!(Vector{DiagnosticActivity}, groups, key),
                    DiagnosticActivity(timing..., context),
                )
            end
        end
    end
    found || throw(ArgumentError("report has no GPU activity tables"))

    # A profiler pause on one thread affects every device in that process.
    pauses = Dict{Tuple{Symbol,Int64},Vector{Tuple{Int64,Int64}}}()
    for row in _table(source, :PROFILER_OVERHEAD; optional=true)
        name = _diagnostic_name(row, strings)
        for (api, names) in pairs(PROFILING_OVERHEAD)
            name in names || continue
            id = _required(_int_field(row, :globalTid), "globalTid")
            timing = _diagnostic_interval(row, bounds, id)
            isnothing(timing) && continue
            push!(get!(Vector{Tuple{Int64,Int64}}, pauses, (api, id & ~ID_MASK)), timing)
        end
    end
    for ((api, id, _), events) in groups
        haskey(pauses, (api, id)) || continue
        lo = minimum(e -> e.start, events)
        last_event = _last_activity(events)
        for (start, stop) in pauses[(api, id)]
            if lo < start && stop < last_event.stop
                push!(events, DiagnosticActivity(start, stop, last_event.context))
            end
        end
    end
    return groups
end

"Idle time between two operations after accounting for profiler overhead."
struct GpuGapDiagnostic <: ReportRow
    api::Symbol
    global_pid::Int64
    pid::Int64
    device_id::Int64
    context_id::Union{Missing,Int64}
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
end

"""
    gpu_gap_diagnostics(source; threshold=500ms, rows=50, start=nothing, stop=nothing, nvtx=nothing)

Find idle intervals strictly longer than the Unitful `threshold`, grouped by API
(CUDA, Vulkan, OpenGL, DX12), packed process ID and device. Count API-specific
profiler overhead strictly inside each device's activity span as occupied time.
Only operations with positive start timestamps enter the analysis. The context
identifies the activity immediately preceding the gap. See [`api_synchronizations`](@ref)
for filter options and [`gpu_gaps`](@ref) for gaps in a CUDA trace.
"""
function gpu_gap_diagnostics(source; threshold=500ms, rows=50, kwargs...)
    cutoff = ustrip(ns, threshold)
    isfinite(cutoff) && cutoff >= 0 || throw(ArgumentError("invalid gap threshold"))
    result = GpuGapDiagnostic[]
    for ((api, id, device), events) in _diagnostic_activity(source; kwargs...)
        sort!(events; by=e -> e.start)
        previous = first(events)
        for event in events
            gap = event.start - previous.stop
            if gap > cutoff
                push!(
                    result,
                    GpuGapDiagnostic(
                        api,
                        id,
                        _diagnostic_pid(id),
                        device,
                        previous.context,
                        previous.stop * ns,
                        gap * ns,
                    ),
                )
            end
            event.stop > previous.stop && (previous = event)
        end
    end
    return _diagnostic_results!(
        result, rows; by=r -> (-r.duration, r.start_time, r.api, r.global_pid, r.device_id)
    )
end

"Consecutive chunks whose cumulative GPU activity falls below a percentage threshold."
struct LowGpuUtilization <: ReportRow
    api::Symbol
    global_pid::Int64
    pid::Int64
    device_id::Int64
    context_id::Union{Missing,Int64}
    start_time::IntegerNanosecond
    duration::IntegerNanosecond
    in_use_percent::Float64
end

"""
    low_gpu_utilization(source; threshold=50, chunks=30, rows=50, start=nothing, stop=nothing, nvtx=nothing)

Divide each device span from [`gpu_gap_diagnostics`](@ref) into `chunks` equal
intervals (1 to 1000), rounding the width up to whole nanoseconds and shortening
the last interval as needed. Sum overlapping operations and overhead separately,
so cumulative time can exceed 100%. This measures activity time, not hardware
occupancy. Join consecutive intervals strictly below the percentage `threshold`
and report their duration-weighted `in_use_percent` to one decimal place.
The context identifies the last operation to finish on that device. Results
are sorted by percentage then duration. See [`api_synchronizations`](@ref)
for filter options.
"""
function low_gpu_utilization(source; threshold=50, chunks=30, rows=50, kwargs...)
    chunks isa Integer && 1 <= chunks <= 1000 ||
        throw(ArgumentError("chunks must be an integer from 1 to 1000"))
    isfinite(threshold) && threshold >= 0 || throw(ArgumentError("invalid percentage"))
    result = LowGpuUtilization[]
    for ((api, id, device), events) in _diagnostic_activity(source; kwargs...)
        lo = minimum(e -> e.start, events)
        last_event = _last_activity(events)
        span = last_event.stop - lo
        iszero(span) && continue
        width = cld(span, chunks)
        busy = zeros(Int64, cld(span, width))
        for event in events
            left, right = event.start - lo, event.stop - lo
            for i in (fld(left, width) + 1):cld(right, width)
                busy[i] += min(right, i * width) - max(left, (i - 1) * width)
            end
        end
        run_start = total = 0
        for (i, active) in enumerate(busy)
            stop = min(i * width, span)
            if 100.0 * active / (stop - (i - 1) * width) < threshold
                total += active
                i < length(busy) && continue
                run_stop = stop
            else
                run_stop = (i - 1) * width
            end
            if run_stop > run_start
                duration = run_stop - run_start
                percent = round(1000.0 * total / duration, RoundNearestTiesAway) / 10
                push!(
                    result,
                    LowGpuUtilization(
                        api,
                        id,
                        _diagnostic_pid(id),
                        device,
                        last_event.context,
                        (lo + run_start) * ns,
                        duration * ns,
                        percent,
                    ),
                )
            end
            run_start = stop
            total = 0
        end
    end
    return _diagnostic_results!(
        result,
        rows;
        by=r ->
            (r.in_use_percent, r.duration, r.start_time, r.api, r.global_pid, r.device_id),
    )
end
