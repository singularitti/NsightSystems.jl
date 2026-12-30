export open_report, cuda_gpu_trace, cuda_api_trace, load_api_trace, APIEvent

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

function _lookup(source, key, column)
    lookup = Dict{Int64,String}()
    for row in _table(source, key; optional=true)
        label = _field(row, column)
        ismissing(label) || (lookup[_int(_field(row, :id))] = string(label))
    end
    return lookup
end

_strings(source) = _lookup(source, :StringIds, :value)

function _label(value, strings)
    ismissing(value) && return missing
    if value isa AbstractString
        id = tryparse(Int64, strip(value))
        isnothing(id) && return String(value)
        return get(strings, id, missing)
    end
    return get(strings, value, missing)
end

function _kernel_name(row, strings, name)
    for key in (name, :demangledName, :shortName, :name, :mangledName)
        label = _label(_field(row, key), strings)
        ismissing(label) || return label
    end
    return throw(
        ArgumentError("could not resolve kernel name. Include StringIds with the export.")
    )
end

function _interval(row)
    start = _int(_required(_field(row, :start), "start"))
    stop = _int(_required(_field(row, :end), "end"))
    stop >= start || throw(ArgumentError("event ends before it starts"))
    return start * ns, (stop - start) * ns
end

const GPU_TABLES = (
    :CUPTI_ACTIVITY_KIND_KERNEL, :CUPTI_ACTIVITY_KIND_MEMCPY, :CUPTI_ACTIVITY_KIND_MEMSET
)

"""
    cuda_gpu_trace(source; name=:demangled)

Build a chronological GPU trace from the available CUPTI kernel, memcpy and
memset tables. Supply a named tuple or dictionary of Tables.jl sources keyed by
export table name, or a SQLite connection inside `open_report`. Kernel names may
be `:demangled`, `:base` or `:mangled`, with fallback to available names.
"""
function cuda_gpu_trace(source; name=:demangled)
    names = (demangled=:demangledName, base=:shortName, mangled=:mangledName)
    name in keys(names) ||
        throw(ArgumentError("name must be :demangled, :base or :mangled"))
    strings = _strings(source)
    devices = _lookup(source, :TARGET_INFO_GPU, :name)
    directions = _lookup(source, :ENUM_CUDA_MEMCPY_OPER, :label)
    kinds = _lookup(source, :ENUM_CUDA_MEM_KIND, :label)

    events = TraceEvent[]
    found = false
    for key in GPU_TABLES
        table = _source_table(source, key)
        isnothing(table) && continue
        found = true
        is_kernel = key == :CUPTI_ACTIVITY_KIND_KERNEL
        is_copy = key == :CUPTI_ACTIVITY_KIND_MEMCPY
        for row in rows(table)
            start, duration = _interval(row)
            device = _int(_field(row, :deviceId))
            device_label =
                ismissing(device) ? "" : "$(get(devices, device, "GPU")) ($device)"
            green = _int(_field(row, :greenContextId, 0))
            if is_kernel
                operation = _kernel_name(row, strings, names[name])
            elseif is_copy
                kind = _int(_required(_field(row, :copyKind), "copyKind"))
                operation = "[CUDA memcpy $(get(directions, kind, "kind $kind"))]"
            else
                operation = "[CUDA memset]"
            end
            bytes = is_kernel ? missing : _int(_field(row, :bytes))
            throughput = if !ismissing(bytes) && duration > 0ns
                string(bytes * 1e9 / ustrip(ns, duration), " B/s")
            else
                missing
            end
            push!(
                events,
                TraceEvent(;
                    start_time=start,
                    duration,
                    correlation_id=_int(_field(row, :correlationId)),
                    grid_x=_int(_field(row, :gridX)),
                    grid_y=_int(_field(row, :gridY)),
                    grid_z=_int(_field(row, :gridZ)),
                    block_x=_int(_field(row, :blockX)),
                    block_y=_int(_field(row, :blockY)),
                    block_z=_int(_field(row, :blockZ)),
                    registers_per_thread=_int(_field(row, :registersPerThread)),
                    static_shared_memory=_text(_field(row, :staticSharedMemory)),
                    dynamic_shared_memory=_text(_field(row, :dynamicSharedMemory)),
                    bytes=_text(bytes),
                    throughput,
                    source_memory_kind=get(
                        kinds, _int(_field(row, is_copy ? :srcKind : :memKind)), missing
                    ),
                    destination_memory_kind=get(
                        kinds, _int(_field(row, :dstKind)), missing
                    ),
                    device=device_label,
                    context_id=_int(_field(row, :contextId)),
                    green_context=iszero(green) ? missing : string(green),
                    stream_id=_int(_field(row, :streamId)),
                    operation,
                    global_pid=_int(_field(row, :globalPid)),
                ),
            )
        end
    end
    found || throw(ArgumentError("report has no CUPTI kernel, memcpy or memset tables"))
    return sort!(events; by=e -> e.start_time)
end

"A CUDA runtime call with its process, thread, and correlation identifiers."
Base.@kwdef struct APIEvent <: ReportRow
    start_time::Nanosecond
    duration::Nanosecond
    operation::String
    name_id::Union{Missing,Int64} = missing
    correlation_id::Union{Missing,Int64}
    global_pid::Union{Missing,Int64}
    pid::Union{Missing,Int64}
    tid::Union{Missing,Int64}
    result::Union{Missing,Int64}
    priority::Union{Missing,Int64}
    thread_name::Union{Missing,String}
end

const ID_MASK = Int64(0xffffff)
_api_name(name) = replace(name, r"_v\d{4}$" => "")

"Build a CUDA runtime trace from CUPTI_ACTIVITY_KIND_RUNTIME and StringIds."
function cuda_api_trace(source)
    strings = _strings(source)
    threads = Dict{Int64,Tuple{Union{Missing,Int64},Union{Missing,String}}}()
    for row in _table(source, :ThreadNames; optional=true)
        threads[_int(_field(row, :globalTid))] = (
            _int(_field(row, :priority)), _label(_field(row, :nameId), strings)
        )
    end
    events = APIEvent[]
    for row in _table(source, :CUPTI_ACTIVITY_KIND_RUNTIME)
        start, duration = _interval(row)
        thread = _int(_field(row, :globalTid))
        priority, thread_name = get(threads, thread, (missing, missing))
        name_id = _int(_field(row, :nameId))
        name = get(strings, name_id, _field(row, :name))
        push!(
            events,
            APIEvent(;
                start_time=start,
                duration,
                operation=_api_name(_required(name, "API name from StringIds")),
                name_id,
                correlation_id=_int(_field(row, :correlationId)),
                global_pid=ismissing(thread) ? missing : thread & ~ID_MASK,
                pid=ismissing(thread) ? missing : (thread >> 24) & ID_MASK,
                tid=ismissing(thread) ? missing : thread & ID_MASK,
                result=_int(_field(row, :returnValue)),
                priority,
                thread_name,
            ),
        )
    end
    return sort!(events; by=e -> e.start_time)
end

"Read a formatted cuda_api_trace table, using Pid and Tid when available."
function load_api_trace(table)
    return _load_rows(APIEvent, table) do row, columns
        cell(name) = _cell(row, columns, name)
        pid = _int(cell("pid"))
        duration = _time(row, columns, "duration")
        duration >= 0ns || throw(ArgumentError("negative API duration"))
        return APIEvent(;
            start_time=_time(row, columns, "start"),
            duration,
            operation=_api_name(string(_required(cell("name"), "Name"))),
            correlation_id=_int(cell("corrid")),
            global_pid=ismissing(pid) ? missing : pid << 24,
            pid,
            tid=_int(cell("tid")),
            result=_int(cell("result")),
            priority=_int(cell("tpri")),
            thread_name=_text(cell("threadname")),
        )
    end
end
