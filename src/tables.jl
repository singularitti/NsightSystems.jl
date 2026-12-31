export open_report, gpu_trace, api_trace, load_api_trace, ApiEvent

const GPU_TABLES = (
    :CUPTI_ACTIVITY_KIND_KERNEL, :CUPTI_ACTIVITY_KIND_MEMCPY, :CUPTI_ACTIVITY_KIND_MEMSET
)
const KERNEL_NAME_COLUMNS = (
    demangled=:demangledName, base=:shortName, mangled=:mangledName
)
const ID_MASK = Int64(0xffffff)

function _open_sqlite end

"""
    open_report(f, path)

Open an existing Nsight Systems SQLite export for the duration of `f(db)`.
Load SQLite.jl first (Julia 1.9 or newer). Return the result of `f` and
close the connection, even if analysis fails. No export command is run.
"""
function open_report(f, path::AbstractString)
    if endswith(lowercase(path), ".nsys-rep") || endswith(lowercase(path), ".qdrep")
        throw(
            ArgumentError(
                "raw captures are unsupported. Supply an existing SQLite export or formatted report table.",
            ),
        )
    end
    isfile(path) || throw(ArgumentError("report file does not exist"))
    magic = open(io -> read(io, 16), path)
    magic == codeunits("SQLite format 3\0") || throw(
        ArgumentError(
            "expected a SQLite export. Use load_trace or load_summary for formatted tables.",
        ),
    )
    applicable(_open_sqlite, f, path) || throw(
        ArgumentError(
            "load SQLite.jl with 'using SQLite' on Julia 1.9+ to read SQLite files"
        ),
    )
    return _open_sqlite(f, path)
end

_table_names(source::NamedTuple) = keys(source)
_table_names(source::AbstractDict) = Symbol.(collect(keys(source)))

_source_table(source::NamedTuple, key) = get(source, key, nothing)
_source_table(source::AbstractDict, key) =
    get(source, key, get(source, string(key), nothing))

function _table(source, key; optional=false)
    table = _source_table(source, key)
    if isnothing(table)
        optional && return ()
        throw(ArgumentError("report has no $key table"))
    end
    return rows(table)
end

function _export_labels(source, key, column)
    lookup = Dict{Int64,String}()
    for row in _table(source, key; optional=true)
        label = _field(row, column)
        ismissing(label) || (lookup[_int_field(row, :id)] = string(label))
    end
    return lookup
end

_strings(source) = _export_labels(source, :StringIds, :value)

function _resolve_label(value, strings)
    ismissing(value) && return missing
    if value isa AbstractString
        id = tryparse(Int64, strip(value))
        isnothing(id) && return String(value)
        return get(strings, id, missing)
    end
    return get(strings, value, missing)
end

function _kernel_name(row, strings, preferred_column)
    for key in (preferred_column, :demangledName, :shortName, :name, :mangledName)
        label = _resolve_label(_field(row, key), strings)
        ismissing(label) || return label
    end
    return throw(
        ArgumentError("could not resolve kernel name. Include StringIds with the export.")
    )
end

function _export_timing(row)
    start = _int(_required(_field(row, :start), "start"))
    stop = _int(_required(_field(row, :end), "end"))
    stop >= start || throw(ArgumentError("event ends before it starts"))
    return start * ns, (stop - start) * ns
end

"""
    gpu_trace(source; name=:demangled)

Build a chronological GPU trace from the available CUPTI kernel, memcpy and
memset tables. Supply a [`Report`](@ref), a named tuple or dictionary of tables
keyed by export table name, or a SQLite connection inside [`open_report`](@ref).
Kernel names may be `:demangled`, `:base` or `:mangled`, with fallback to
available names.
"""
function gpu_trace(source; name=:demangled)
    name in keys(KERNEL_NAME_COLUMNS) ||
        throw(ArgumentError("name must be :demangled, :base or :mangled"))
    name_column = KERNEL_NAME_COLUMNS[name]
    labels = (;
        strings=_strings(source),
        devices=_export_labels(source, :TARGET_INFO_GPU, :name),
        directions=_export_labels(source, :ENUM_CUDA_MEMCPY_OPER, :label),
        kinds=_export_labels(source, :ENUM_CUDA_MEM_KIND, :label),
    )

    events = TraceEvent[]
    found = false
    for key in GPU_TABLES
        table = _source_table(source, key)
        isnothing(table) && continue
        found = true
        for row in rows(table)
            push!(events, _read_export_gpu_event(row, key, name_column, labels))
        end
    end
    found || throw(ArgumentError("report has no CUPTI kernel, memcpy or memset tables"))
    return sort!(events; by=e -> e.start_time)
end

function _read_export_gpu_event(row, table, name_column, labels)
    is_kernel = table == :CUPTI_ACTIVITY_KIND_KERNEL
    is_copy = table == :CUPTI_ACTIVITY_KIND_MEMCPY
    start_time, duration = _export_timing(row)
    device_id = _int_field(row, :deviceId)
    device =
        ismissing(device_id) ? "" : "$(get(labels.devices, device_id, "GPU")) ($device_id)"
    green_context = _int_field(row, :greenContextId, 0)
    operation = if is_kernel
        _kernel_name(row, labels.strings, name_column)
    elseif is_copy
        kind = _int(_required(_field(row, :copyKind), "copyKind"))
        "[CUDA memcpy $(get(labels.directions, kind, "kind $kind"))]"
    else
        "[CUDA memset]"
    end
    bytes = is_kernel ? missing : _int_field(row, :bytes)
    throughput = if !ismissing(bytes) && duration > 0ns
        string(bytes * 1e9 / ustrip(ns, duration), " B/s")
    else
        missing
    end
    source_kind = _int_field(row, is_copy ? :srcKind : :memKind)
    destination_kind = _int_field(row, :dstKind)
    return TraceEvent(;
        start_time,
        duration,
        correlation_id=_int_field(row, :correlationId),
        grid_x=_int_field(row, :gridX),
        grid_y=_int_field(row, :gridY),
        grid_z=_int_field(row, :gridZ),
        block_x=_int_field(row, :blockX),
        block_y=_int_field(row, :blockY),
        block_z=_int_field(row, :blockZ),
        registers_per_thread=_int_field(row, :registersPerThread),
        static_shared_memory=_text(_field(row, :staticSharedMemory)),
        dynamic_shared_memory=_text(_field(row, :dynamicSharedMemory)),
        bytes=_text(bytes),
        throughput,
        source_memory_kind=get(labels.kinds, source_kind, missing),
        destination_memory_kind=get(labels.kinds, destination_kind, missing),
        device,
        context_id=_int_field(row, :contextId),
        green_context=iszero(green_context) ? missing : string(green_context),
        stream_id=_int_field(row, :streamId),
        operation,
        global_pid=_int_field(row, :globalPid),
    )
end

"""
    ApiEvent

A CUDA runtime call with timing and identifiers for the calling process and thread.
See [`api_trace`](@ref) and [`load_api_trace`](@ref) for supported inputs.
"""
Base.@kwdef struct ApiEvent <: ReportRow
    "Start time in Unitful nanoseconds"
    start_time::Nanosecond
    "Elapsed time in Unitful nanoseconds"
    duration::Nanosecond
    "CUDA API function name with any trailing `_vNNNN` suffix removed"
    operation::String
    "Original name identifier from the export's StringIds table"
    name_id::Union{Missing,Int64} = missing
    "Correlation ID used to identify associated GPU operations within the same process"
    correlation_id::Union{Missing,Int64}
    "Packed process identifier used to match this call to a GPU operation"
    global_pid::Union{Missing,Int64}
    "Process ID of the caller"
    pid::Union{Missing,Int64}
    "Thread ID of the caller"
    tid::Union{Missing,Int64}
    "CUDA API return value"
    result::Union{Missing,Int64}
    "Priority of the calling thread, if recorded"
    priority::Union{Missing,Int64}
    "Name of the calling thread, if recorded"
    thread_name::Union{Missing,String}
end

_strip_api_version(name) = replace(name, r"_v\d{4}$" => "")

function _thread_names(source, strings)
    threads = Dict{Int64,Tuple{Union{Missing,Int64},Union{Missing,String}}}()
    for row in _table(source, :ThreadNames; optional=true)
        threads[_int_field(row, :globalTid)] = (
            _int_field(row, :priority), _resolve_label(_field(row, :nameId), strings)
        )
    end
    return threads
end

"""
    api_trace(source)

Build a chronological CUDA runtime trace from the `CUPTI_ACTIVITY_KIND_RUNTIME`
and `StringIds` export tables, with optional thread metadata from `ThreadNames`.
Accept a [`Report`](@ref), a named tuple or dictionary of tables keyed by
export table name, or a SQLite connection inside [`open_report`](@ref).
"""
function api_trace(source)
    strings = _strings(source)
    threads = _thread_names(source, strings)
    events = ApiEvent[]
    for row in _table(source, :CUPTI_ACTIVITY_KIND_RUNTIME)
        start_time, duration = _export_timing(row)
        thread = _int_field(row, :globalTid)
        priority, thread_name = get(threads, thread, (missing, missing))
        name_id = _int_field(row, :nameId)
        name = get(strings, name_id, _field(row, :name))
        push!(
            events,
            ApiEvent(;
                start_time,
                duration,
                operation=_strip_api_version(_required(name, "API name from StringIds")),
                name_id,
                correlation_id=_int_field(row, :correlationId),
                global_pid=ismissing(thread) ? missing : thread & ~ID_MASK,
                pid=ismissing(thread) ? missing : (thread >> 24) & ID_MASK,
                tid=ismissing(thread) ? missing : thread & ID_MASK,
                result=_int_field(row, :returnValue),
                priority,
                thread_name,
            ),
        )
    end
    return sort!(events; by=e -> e.start_time)
end

"""
    load_api_trace(table)

Read a formatted `cuda_api_trace` report as `ApiEvent` records. The table must
include Start, Duration and Name. Bare numeric times default to nanoseconds.
Read process and thread IDs from Pid and Tid when available.
"""
load_api_trace(table) = _load_rows(_read_api_event, ApiEvent, table)

function _read_api_event(row, columns)
    pid = _int_cell(row, columns, "pid")
    duration = _time(row, columns, "duration")
    duration >= 0ns || throw(ArgumentError("negative API duration"))
    name = _required(_cell(row, columns, "name"), "Name")
    return ApiEvent(;
        start_time=_time(row, columns, "start"),
        duration,
        operation=_strip_api_version(string(name)),
        correlation_id=_int_cell(row, columns, "corrid"),
        global_pid=_packed_pid(pid),
        pid,
        tid=_int_cell(row, columns, "tid"),
        result=_int_cell(row, columns, "result"),
        priority=_int_cell(row, columns, "tpri"),
        thread_name=_text(_cell(row, columns, "threadname")),
    )
end
