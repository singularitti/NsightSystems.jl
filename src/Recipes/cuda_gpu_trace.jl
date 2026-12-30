export TraceEvent, end_time, load_trace

"""A CUDA GPU operation. Time fields are Unitful nanoseconds. The packed
process identifier is missing in most formatted GPU trace reports."""
Base.@kwdef struct TraceEvent <: ReportRow
    start_time::Nanosecond
    duration::Nanosecond
    correlation_id::Union{Int64,Missing} = missing
    grid_x::Union{Int64,Missing} = missing
    grid_y::Union{Int64,Missing} = missing
    grid_z::Union{Int64,Missing} = missing
    block_x::Union{Int64,Missing} = missing
    block_y::Union{Int64,Missing} = missing
    block_z::Union{Int64,Missing} = missing
    registers_per_thread::Union{Int64,Missing} = missing
    static_shared_memory::Union{String,Missing} = missing
    dynamic_shared_memory::Union{String,Missing} = missing
    bytes::Union{String,Missing} = missing
    throughput::Union{String,Missing} = missing
    source_memory_kind::Union{String,Missing} = missing
    destination_memory_kind::Union{String,Missing} = missing
    device::String = ""
    context_id::Union{Int64,Missing} = missing
    green_context::Union{String,Missing} = missing
    stream_id::Union{Int64,Missing} = missing
    operation::String
    global_pid::Union{Int64,Missing} = missing
end

# Preserve the original positional constructor for GPU traces without a PID.
TraceEvent(fields::Vararg{Any,21}) = TraceEvent(fields..., missing)

"Return the start time plus the duration of a trace event."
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
        cell(name) = _cell(row, columns, name)
        duration = _time(row, columns, "duration")
        duration >= 0ns || throw(ArgumentError("negative GPU duration"))
        return TraceEvent(;
            start_time=_time(row, columns, "start"),
            duration,
            correlation_id=_int(cell("corrid")),
            grid_x=_int(cell("grdx")),
            grid_y=_int(cell("grdy")),
            grid_z=_int(cell("grdz")),
            block_x=_int(cell("blkx")),
            block_y=_int(cell("blky")),
            block_z=_int(cell("blkz")),
            registers_per_thread=_int(cell("regtrd")),
            static_shared_memory=_with_unit(row, columns, "stcsmem"),
            dynamic_shared_memory=_with_unit(row, columns, "dymsmem"),
            bytes=_with_unit(row, columns, "bytes"),
            throughput=_with_unit(row, columns, "throughput"),
            source_memory_kind=_text(cell("srcmemkd")),
            destination_memory_kind=_text(cell("dstmemkd")),
            device=string(coalesce(cell("device"), "")),
            context_id=_int(cell("ctx")),
            green_context=_text(cell("greenctx")),
            stream_id=_int(cell("strm")),
            operation=string(_required(cell("name"), "Name")),
            global_pid=coalesce(
                _int(cell("globalpid")), _packed_pid(coalesce(cell("pid"), pid))
            ),
        )
    end
end

_packed_pid(pid) = ismissing(pid) ? missing : _int(pid) << 24
