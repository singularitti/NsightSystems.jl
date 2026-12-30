export TraceEvent, end_time, load_trace

"""
    TraceEvent

A CUDA GPU operation with timing, launch dimensions, and memory information.
See [`cuda_gpu_trace`](@ref) and [`load_trace`](@ref) for supported inputs.
"""
@kwdef struct TraceEvent <: ReportRow
    "Start time in Unitful nanoseconds"
    start_time::Nanosecond
    "Elapsed time in Unitful nanoseconds"
    duration::Nanosecond
    "Correlation ID used to match the operation to a CUDA API call within the same process"
    correlation_id::Union{Int64,Missing} = missing
    "Number of blocks in the grid along X"
    grid_x::Union{Int64,Missing} = missing
    "Number of blocks in the grid along Y"
    grid_y::Union{Int64,Missing} = missing
    "Number of blocks in the grid along Z"
    grid_z::Union{Int64,Missing} = missing
    "Number of threads in a block along X"
    block_x::Union{Int64,Missing} = missing
    "Number of threads in a block along Y"
    block_y::Union{Int64,Missing} = missing
    "Number of threads in a block along Z"
    block_z::Union{Int64,Missing} = missing
    "Number of registers allocated per thread"
    registers_per_thread::Union{Int64,Missing} = missing
    "Static shared memory size as text, in bytes for raw export tables"
    static_shared_memory::Union{String,Missing} = missing
    "Dynamic shared memory size as text, in bytes for raw export tables"
    dynamic_shared_memory::Union{String,Missing} = missing
    "Memory operation size as text, with bytes as the default unit"
    bytes::Union{String,Missing} = missing
    "Memory throughput as text, in B/s for raw export tables or the formatted report's unit"
    throughput::Union{String,Missing} = missing
    "Source memory kind for a copy or the memory kind for a memset operation"
    source_memory_kind::Union{String,Missing} = missing
    "Destination memory kind for a copy"
    destination_memory_kind::Union{String,Missing} = missing
    "GPU device label, empty when unavailable"
    device::String = ""
    "CUDA context ID"
    context_id::Union{Int64,Missing} = missing
    "CUDA green context ID as text"
    green_context::Union{String,Missing} = missing
    "CUDA stream ID"
    stream_id::Union{Int64,Missing} = missing
    "CUDA kernel name or memory operation label"
    operation::String
    "Packed process identifier, missing in most formatted GPU trace reports"
    global_pid::Union{Int64,Missing} = missing
end

# Preserve the original positional constructor for GPU traces without a PID.
TraceEvent(fields::Vararg{Any,21}) = TraceEvent(fields..., missing)

"""
    end_time(event)

Return the start time plus the duration of a trace event.
"""
end_time(event) = event.start_time + event.duration

function _category(event)
    memory =
        !ismissing(event.bytes) ||
        startswith(event.operation, "[CUDA memcpy") ||
        event.operation == "[CUDA memset]"
    return memory ? MEMORY_OPER : CUDA_KERNEL
end

"""
    load_trace(table; pid=missing)

Read a formatted `cuda_gpu_trace` report from a Tables.jl source. Start,
Duration and Name are required. Bare numeric times default to nanoseconds.
Optional fields may be absent, empty, `missing` or a dash. For a single-process
report without a process identifier, supply the process ID as `pid`.
"""
function load_trace(table; pid=missing)
    return _load_rows(TraceEvent, table) do row, columns
        return _read_trace_event(row, columns, pid)
    end
end

function _read_trace_event(row, columns, pid)
    duration = _time(row, columns, "duration")
    duration >= 0ns || throw(ArgumentError("negative GPU duration"))
    global_pid = _int_cell(row, columns, "globalpid")
    if ismissing(global_pid)
        global_pid = _packed_pid(_cell(row, columns, "pid", pid))
    end
    return TraceEvent(;
        start_time=_time(row, columns, "start"),
        duration,
        correlation_id=_int_cell(row, columns, "corrid"),
        grid_x=_int_cell(row, columns, "grdx"),
        grid_y=_int_cell(row, columns, "grdy"),
        grid_z=_int_cell(row, columns, "grdz"),
        block_x=_int_cell(row, columns, "blkx"),
        block_y=_int_cell(row, columns, "blky"),
        block_z=_int_cell(row, columns, "blkz"),
        registers_per_thread=_int_cell(row, columns, "regtrd"),
        static_shared_memory=_with_unit(row, columns, "stcsmem"),
        dynamic_shared_memory=_with_unit(row, columns, "dymsmem"),
        bytes=_with_unit(row, columns, "bytes"),
        throughput=_with_unit(row, columns, "throughput"),
        source_memory_kind=_text(_cell(row, columns, "srcmemkd")),
        destination_memory_kind=_text(_cell(row, columns, "dstmemkd")),
        device=string(_cell(row, columns, "device", "")),
        context_id=_int_cell(row, columns, "ctx"),
        green_context=_text(_cell(row, columns, "greenctx")),
        stream_id=_int_cell(row, columns, "strm"),
        operation=string(_required(_cell(row, columns, "name"), "Name")),
        global_pid,
    )
end

_packed_pid(pid) = ismissing(pid) ? missing : _int(pid) << 24
