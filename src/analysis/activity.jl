export kernel_pace, mpi_summary, mpi_gpu_time_utilization, ucx_gpu_time_utilization
export gpu_vram_usage_trace

struct Pace <: ReportRow
    iteration::Int
    start_time::IntegerNanosecond
    end_time::IntegerNanosecond
    duration::IntegerNanosecond
    "Time since the previous end or, on the first iteration, the session start."
    delta::IntegerNanosecond
    cumulative_duration::IntegerNanosecond
    cumulative_delta::IntegerNanosecond
end

function _pace(intervals::Vector{Tuple{Int64,Int64}}, session_start=0ns)
    previous = Int64(ustrip(ns, session_start))
    cumulative_duration = cumulative_delta = Int64(0)
    result = Pace[]
    for (iteration, (start, stop)) in enumerate(sort!(intervals; by=first))
        stop >= start || throw(ArgumentError("iteration ends before it starts"))
        duration = stop - start
        delta = start - previous
        cumulative_duration += duration
        cumulative_delta += delta
        push!(
            result,
            Pace(
                iteration,
                start * ns,
                stop * ns,
                duration * ns,
                delta * ns,
                cumulative_duration * ns,
                cumulative_delta * ns,
            ),
        )
        previous = stop
    end
    return result
end

"""
    kernel_pace(source, name; session_start=0ns)

Track successive complete CUDA kernels with the exact short name `name` in
one report, ordered by start time across processes and devices. The first
`delta` is measured from `session_start`. Later deltas measure the gap since
the previous kernel ended and can be negative when executions overlap.
"""
function kernel_pace(source, name::AbstractString; session_start=0ns)
    strings = _strings(source)
    intervals = Tuple{Int64,Int64}[]
    for row in _table(source, :CUPTI_ACTIVITY_KIND_KERNEL)
        label = _resolve_label(_field(row, :shortName), strings)
        isequal(label, name) || continue
        start, stop = _int_field(row, :start), _int_field(row, :end)
        (ismissing(start) || ismissing(stop)) && continue
        push!(intervals, (start, stop))
    end
    return _pace(intervals, session_start)
end

Base.@kwdef struct MpiSummary <: ReportRow
    operation::String
    instances::Int
    total_time::IntegerNanosecond
    average_time::Nanosecond
    std_dev::Nanosecond
    min_time::IntegerNanosecond
    q1::Nanosecond
    median_time::Nanosecond
    q3::Nanosecond
    max_time::IntegerNanosecond
end

"""
    mpi_summary(source)

Summarize positive MPI call durations by resolved function name in one export.
Pool all event classes and string IDs for a name. Omit unfinished and unnamed
events. Use [`mpi_event_summary`](@ref) to retain source and name IDs.
"""
function mpi_summary(source)
    strings = _strings(source)
    groups = Dict{String,Vector{Int64}}()
    for (table, _) in MPI_EVENT_TABLES
        for row in _table(source, table; optional=true)
            name = get(strings, _int_field(row, :textId), missing)
            ismissing(name) && continue
            _, _, duration = _mpi_times(row)
            (ismissing(duration) || iszero(duration)) && continue
            push!(get!(Vector{Int64}, groups, name), duration)
        end
    end
    result = MpiSummary[]
    for (operation, times) in groups
        stats = _sample_stats!(times)
        push!(
            result,
            MpiSummary(;
                operation,
                instances=stats.count,
                total_time=stats.sum * ns,
                average_time=stats.mean * ns,
                std_dev=stats.std_dev * ns,
                min_time=stats.minimum * ns,
                q1=stats.q1 * ns,
                median_time=stats.median * ns,
                q3=stats.q3 * ns,
                max_time=stats.maximum * ns,
            ),
        )
    end
    return sort!(result; by=r -> (-r.total_time, r.operation))
end

struct CommunicationUtilization <: ReportRow
    "Packed process identifier, including the host bits."
    global_pid::Int64
    pid::Int64
    start_time::Nanosecond
    duration::Nanosecond
    kernel_fraction::Float64
    communication_fraction::Float64
    "Fraction of the bin occupied by both kernels and communication."
    overlap_fraction::Float64
end

function _process_intervals(source, tables, id_column)
    groups = Dict{Int64,Vector{Tuple{Int64,Int64}}}()
    for table in tables
        for row in _table(source, table; optional=true)
            id = _int_field(row, id_column)
            start, stop = _int_field(row, :start), _int_field(row, :end)
            (ismissing(id) || ismissing(start) || ismissing(stop)) && continue
            stop >= start || throw(ArgumentError("$table event ends before it starts"))
            stop == start && continue
            push!(get!(Vector{Tuple{Int64,Int64}}, groups, id & ~ID_MASK), (start, stop))
        end
    end
    foreach(_merge_intervals!, values(groups))
    return groups
end

# Both lists contain disjoint intervals ordered by start time. The earlier
# ending interval cannot intersect any later interval from the other list.
function _intersect_activity(kernels, communication)
    result = Tuple{Int64,Int64}[]
    i = j = 1
    while i <= length(kernels) && j <= length(communication)
        a, b = kernels[i]
        c, d = communication[j]
        start, stop = max(a, c), min(b, d)
        start < stop && push!(result, (start, stop))
        b <= d && (i += 1)
        b >= d && (j += 1)
    end
    return result
end

function _activity_fractions(intervals, origin, edges)
    fractions = zeros(length(edges) - 1)
    for (start, stop) in intervals
        lo, hi = max(start - origin, 0), min(stop - origin, last(edges))
        lo < hi || continue
        for i in searchsortedlast(edges, lo):(searchsortedfirst(edges, hi) - 1)
            left, right = edges[i], edges[i + 1]
            fractions[i] += (min(hi, right) - max(lo, left)) / (right - left)
        end
    end
    return min.(fractions, 1.0)
end

function _communication_utilization(source, tables, bins, window)
    bins isa Integer && bins > 0 || throw(ArgumentError("bins must be a positive integer"))
    if !isnothing(window)
        window isa Tuple && length(window) == 2 ||
            throw(ArgumentError("window must be a (start, stop) tuple of times"))
        start, stop = map(t -> ustrip(ns, t), window)
        isfinite(stop - start) && start < stop ||
            throw(ArgumentError("window must have a finite, positive duration"))
    end
    result = CommunicationUtilization[]
    kernels = _process_intervals(source, (:CUPTI_ACTIVITY_KIND_KERNEL,), :globalPid)
    communication = _process_intervals(source, tables, :globalTid)
    (isempty(kernels) || isempty(communication)) && return result
    if isnothing(window)
        intervals = Iterators.flatten((values(kernels), values(communication)))
        start = minimum(group -> first(group)[1], intervals)
        stop = maximum(group -> last(group)[2], intervals)
    end
    edges = range(0.0, Float64(stop - start); length=bins + 1)
    for global_pid in sort!(union(collect(keys(kernels)), keys(communication)))
        gpu = get(kernels, global_pid, ())
        comm = get(communication, global_pid, ())
        overlap = _intersect_activity(gpu, comm)
        kernel_bins = _activity_fractions(gpu, start, edges)
        comm_bins = _activity_fractions(comm, start, edges)
        overlap_bins = _activity_fractions(overlap, start, edges)
        for i in 1:bins
            push!(
                result,
                CommunicationUtilization(
                    global_pid,
                    (global_pid >> 24) & ID_MASK,
                    (start + edges[i]) * ns,
                    (edges[i + 1] - edges[i]) * ns,
                    kernel_bins[i],
                    comm_bins[i],
                    overlap_bins[i],
                ),
            )
        end
    end
    return result
end

"""
    mpi_gpu_time_utilization(source; bins=100, window=nothing)

Compute fractions of time occupied by CUDA kernels, MPI events and their
intersection per packed process and equal-width bin. Merge concurrent kernels
across devices and MPI calls across threads before calculating overlap. Use
the combined event extent or set `window=(start, stop)` with Unitful times.
Return an empty table if either activity is absent from the export.
"""
function mpi_gpu_time_utilization(source; bins=100, window=nothing)
    return _communication_utilization(source, first.(MPI_EVENT_TABLES), bins, window)
end

"""
    ucx_gpu_time_utilization(source; bins=100, window=nothing)

Compute kernel, UCX and overlap fractions as in [`mpi_gpu_time_utilization`](@ref).
Combine `UCP_EVENTS`, `UCP_SUBMIT_EVENTS` and `UCP_PROGRESS_EVENTS`.
"""
function ucx_gpu_time_utilization(source; bins=100, window=nothing)
    tables = (:UCP_EVENTS, :UCP_SUBMIT_EVENTS, :UCP_PROGRESS_EVENTS)
    return _communication_utilization(source, tables, bins, window)
end

struct VramUsage <: ReportRow
    pid::Int64
    timestamp::IntegerNanosecond
    "Local or NonLocal memory segment group."
    segment::String
    "One of usage, commitment or budget."
    metric::String
    bytes::Int64
    adapter::Union{Missing,String}
    gpu_id::Union{Missing,Int64}
    frame_id::Union{Missing,Int64}
end

const VRAM_COUNTERS = (;
    VidMmProcessUsageChange=("usage", "NewUsage"),
    VidMmProcessCommitmentChange=("commitment", "Commitment"),
    VidMmProcessBudgetChange=("budget", "NewBudget"),
)

function _vram_tasks(source)
    strings = _strings(source)
    tasks = Dict{Int64,Symbol}()
    for row in _table(source, :GENERIC_EVENT_TYPES)
        provider = get(strings, _int_field(row, :etwProviderNameId), "")
        provider == "Microsoft-Windows-DxgKrnl" || continue
        task = Symbol(get(strings, _int_field(row, :etwTaskNameId), ""))
        id = _int_field(row, :typeId)
        ismissing(id) && continue
        if task == :AdapterAllocation || haskey(VRAM_COUNTERS, task)
            tasks[id] = task
        end
    end
    return tasks
end

# SQLite stores 64-bit handles as signed integers. ETW records the same bits
# as hexadecimal strings. Count each distinct matching allocation only once.
function _adapter_devices(source, allocations)
    matches = Dict{String,Dict{Int64,Set{UInt64}}}()
    for row in _table(source, :MEMORY_TRANSFER_EVENTS; optional=true)
        handle = _int_field(row, :allocationGlobalHandle)
        gpu = _int_field(row, :gpu)
        (ismissing(handle) || ismissing(gpu)) && continue
        key = reinterpret(UInt64, handle)
        for adapter in get(allocations, key, ())
            devices = get!(Dict{Int64,Set{UInt64}}, matches, adapter)
            push!(get!(Set{UInt64}, devices, gpu), key)
        end
    end
    result = Dict{String,Int64}()
    for (adapter, devices) in matches
        ordered = sort!(collect(keys(devices)); by=id -> (-length(devices[id]), id))
        result[adapter] = first(ordered)
    end
    return result
end

function _vram_frame_id(frames, timestamp)
    isempty(frames) && return missing
    index = searchsortedlast(frames, (timestamp, typemax(Int64), typemax(Int64)))
    iszero(index) && return 0
    _, stop, id = frames[index]
    return timestamp <= stop ? id : missing
end

function _vram_frames(source)
    frames = Dict{Int64,Vector{NTuple{3,Int64}}}()
    processes = Dict{Int64,Int64}()
    for frame in cpu_frames(source)
        times = get!(Vector{NTuple{3,Int64}}, frames, frame.pid)
        # The payload gives only a local PID. Avoid guessing among hosts.
        if get!(processes, frame.pid, frame.global_pid) != frame.global_pid
            empty!(times)
            continue
        end
        start, stop = ustrip(ns, frame.start_time), ustrip(ns, frame.end_time)
        push!(times, (start, stop, frame.frame_id))
    end
    foreach(sort!, values(frames))
    return frames
end

"""
    gpu_vram_usage_trace(source)

Read Windows DxgKrnl per-process usage, commitment and budget changes from
`ETW_EVENTS`, `GENERIC_EVENT_TYPES` and `StringIds`. Keep local and nonlocal
segments separate. Infer the adapter's GPU from the most distinct matching
allocation handles in `MEMORY_TRANSFER_EVENTS`, breaking ties by lowest ID.

Use [`cpu_frames`](@ref) to assign frame IDs, with zero before the first
frame. Preserve samples with unavailable GPU or frame assignments as
`missing`. This trace covers memory counters only. It does not reconstruct
resource lifetimes or D3D and Vulkan bindings.
"""
function gpu_vram_usage_trace(source)
    tasks = _vram_tasks(source)
    allocations = Dict{UInt64,Set{String}}()
    result = VramUsage[]
    for row in _table(source, :ETW_EVENTS)
        task = get(tasks, _int_field(row, :typeId), nothing)
        isnothing(task) && continue
        raw = _field(row, :data)
        ismissing(raw) && continue
        data = JSON.parse(raw)
        data isa AbstractDict || continue
        adapter = get(data, "pDxgAdapter", nothing)
        adapter = isnothing(adapter) ? missing : string(adapter)
        if task == :AdapterAllocation
            ismissing(adapter) && continue
            handle = get(data, "hVidMmGlobalAlloc", nothing)
            isnothing(handle) && continue
            key = if handle isa Integer
                handle % UInt64
            else
                tryparse(UInt64, replace(string(handle), r"^0[xX]" => ""); base=16)
            end
            isnothing(key) || push!(get!(Set{String}, allocations, key), adapter)
            continue
        end
        metric, field = VRAM_COUNTERS[task]
        segment = get(data, "MemorySegmentGroup", nothing)
        segment in ("Local", "NonLocal") || continue
        timestamp = _int_field(row, :timestamp)
        pid = get(data, "ProcessId", nothing)
        bytes = get(data, field, nothing)
        (ismissing(timestamp) || isnothing(pid) || isnothing(bytes)) && continue
        push!(
            result,
            VramUsage(
                _int(pid),
                timestamp * ns,
                segment,
                metric,
                _int(bytes),
                adapter,
                missing,
                missing,
            ),
        )
    end
    isempty(result) && return result
    devices = _adapter_devices(source, allocations)
    frames = _vram_frames(source)
    for (i, sample) in enumerate(result)
        times = get(frames, sample.pid, ())
        result[i] = VramUsage(
            sample.pid,
            sample.timestamp,
            sample.segment,
            sample.metric,
            sample.bytes,
            sample.adapter,
            get(devices, sample.adapter, missing),
            _vram_frame_id(times, ustrip(ns, sample.timestamp)),
        )
    end
    return sort!(result; by=r -> (r.pid, r.timestamp))
end
