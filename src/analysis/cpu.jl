export cpu_trace, cpu_utilization, CpuEvent, CpuUtilization

"One scheduling transition from the `SCHED_EVENTS` export table."
Base.@kwdef struct CpuEvent <: ReportRow
    "Timestamp of the transition in nanoseconds"
    start_time::IntegerNanosecond
    "Hardware and VM identifiers packed into the top 16 bits of globalTid"
    machine_id::Union{Missing,Int64}
    "Logical CPU number on this machine"
    cpu::Int64
    "True for a switch in and false for a switch out"
    is_sched_in::Bool
    "Packed thread identifier, or missing when the thread was not recorded"
    global_tid::Union{Missing,Int64}
    "Process identifier decoded from globalTid"
    pid::Union{Missing,Int64}
    "Thread identifier decoded from globalTid"
    tid::Union{Missing,Int64}
    "True for the idle thread (TID zero), missing for an unknown thread"
    idle::Union{Missing,Bool}
    "Raw ENUM_SAMPLING_THREAD_STATE identifier, if present"
    thread_state::Union{Missing,Int64}
    "Raw ENUM_SCHEDULING_THREAD_BLOCK identifier, if present"
    thread_block::Union{Missing,Int64}
end

const PreciseNanosecond = typeof(big(0.0) * ns)

"Scheduling activity of one logical CPU in one time bin."
Base.@kwdef struct CpuUtilization <: ReportRow
    "Packed hardware and VM identifiers"
    machine_id::Int64
    "Logical CPU number on this machine"
    cpu::Int64
    "Beginning of the bin in nanoseconds"
    start_time::Union{Nanosecond,PreciseNanosecond}
    "Width of the bin in nanoseconds"
    duration::Nanosecond
    "Confirmed time running a non-idle thread"
    busy_time::Nanosecond
    "Confirmed running time, including the idle thread"
    observed_time::Nanosecond
    "Busy fraction of the entire bin, missing if no running time was confirmed"
    utilization::Union{Missing,Float64}
end

_switch_order(event) = (event.start_time, event.is_sched_in)

"""
    cpu_trace(source)

Read scheduling transitions from the `SCHED_EVENTS` table in a [`Report`](@ref),
named tuple, dictionary or open SQLite export. Each [`CpuEvent`](@ref) represents
one switch in or out. At equal timestamps, outgoing events come first.
Rows with a NULL `globalTid` retain their timestamp and CPU, with `missing`
for the machine and thread information. See [`cpu_utilization`](@ref) for
the time covered by matching pairs of transitions.
"""
function cpu_trace(source)
    events = CpuEvent[]
    for row in _table(source, :SCHED_EVENTS)
        :globalTid in Tables.columnnames(row) ||
            throw(ArgumentError("SCHED_EVENTS has no globalTid column"))
        thread = _int_field(row, :globalTid)
        tid = ismissing(thread) ? missing : thread & ID_MASK
        push!(
            events,
            CpuEvent(;
                start_time=_required(_int_field(row, :start), "start") * ns,
                machine_id=ismissing(thread) ? missing : thread >>> 48,
                cpu=_required(_int_field(row, :cpu), "cpu"),
                is_sched_in=!iszero(_required(_int_field(row, :isSchedIn), "isSchedIn")),
                global_tid=thread,
                pid=ismissing(thread) ? missing : (thread >> 24) & ID_MASK,
                tid,
                idle=tid == 0,
                thread_state=_int_field(row, :threadState),
                thread_block=_int_field(row, :threadBlock),
            ),
        )
    end
    return sort!(events; by=_switch_order)
end

function _cpu_window(events, window)
    if isnothing(window)
        isempty(events) && return 0, 0
        return ustrip(ns, first(events).start_time), ustrip(ns, last(events).start_time)
    end
    window isa Tuple{Quantity,Quantity} ||
        throw(ArgumentError("window must be a pair of Unitful times"))
    start, stop = ustrip.(ns, window)
    start < stop && isfinite(stop - start) ||
        throw(ArgumentError("window must have a finite, positive duration"))
    return start, stop
end

function _count_cpu_time!(busy, observed, edges, start, stop, idle)
    lo = max(0.0, start)
    hi = min(last(edges), stop)
    lo < hi || return nothing
    for i in searchsortedlast(edges, lo):(searchsortedfirst(edges, hi) - 1)
        elapsed = min(hi, edges[i + 1]) - max(lo, edges[i])
        observed[i] += elapsed
        idle || (busy[i] += elapsed)
    end
    return nothing
end

# Call f for each confirmed run in a chronologically sorted scheduling trace.
function _foreach_cpu_run(f, events)
    last_switch = Dict{Tuple{Int64,Int64},Int}()
    last_thread = Dict{Int64,Int}()
    for (i, event) in pairs(events)
        if ismissing(event.global_tid)
            # Without a machine ID, this switch could interrupt any matching CPU.
            for key in keys(last_switch)
                key[2] == event.cpu && (last_switch[key] = 0)
            end
            continue
        end
        key = (event.machine_id, event.cpu)
        previous = get(last_switch, key, 0)
        last_switch[key] = i
        # A non-idle thread switching on another CPU also breaks a pair.
        # Idle threads can run simultaneously on several CPUs.
        if !event.idle
            get(last_thread, event.global_tid, 0) == previous || (previous = 0)
            last_thread[event.global_tid] = i
        end
        (event.is_sched_in || iszero(previous)) && continue
        entry = events[previous]
        entry.is_sched_in && entry.global_tid == event.global_tid || continue
        f(entry, event)
    end
    return nothing
end

function _cpu_bins(events, edges, origin)
    bins = length(edges) - 1
    counts = Dict{Tuple{Int64,Int64},Tuple{Vector{Float64},Vector{Float64}}}()
    # Retain CPUs whose switches have no matching pairs.
    for event in events
        ismissing(event.machine_id) && continue
        get!(counts, (event.machine_id, event.cpu)) do
            return zeros(bins), zeros(bins)
        end
    end
    _foreach_cpu_run(events) do entry, event
        busy, observed = counts[(event.machine_id, event.cpu)]
        start = ustrip(ns, entry.start_time) - origin
        stop = ustrip(ns, event.start_time) - origin
        return _count_cpu_time!(busy, observed, edges, start, stop, event.idle)
    end
    return counts
end

"""
    cpu_utilization(source; bins=100, window=nothing)
    cpu_utilization(events::AbstractVector{CpuEvent}; bins=100, window=nothing)

Divide the time from the first to the last `SCHED_EVENTS` transition into
`bins` equal parts, or specify `window=(start, stop)` with Unitful times.
Return [`CpuUtilization`](@ref) rows ordered by machine, logical CPU and bin.
Pass a report directly or reuse the result of [`cpu_trace`](@ref).

Only adjacent switches in and out for the same packed thread on the same
CPU confirm a run. Match these before clipping to the window. An unknown
thread interrupts matching on that CPU number across machines. Unmatched
switches contribute no time. A CPU with no identifiable events is omitted.

`observed_time` counts confirmed runs including the idle thread (TID zero).
`busy_time` excludes idle runs. The fraction `busy_time / duration` is a
lower bound when coverage is incomplete, including process-only captures.
With no observed time, `utilization` is `missing`. A zero-length default
window returns an empty table.
"""
cpu_utilization(source; kwargs...) = cpu_utilization(cpu_trace(source); kwargs...)
function cpu_utilization(events::AbstractVector{CpuEvent}; bins=100, window=nothing)
    bins isa Integer && bins > 0 || throw(ArgumentError("bins must be a positive integer"))
    issorted(events; by=_switch_order) || (events = sort(events; by=_switch_order))
    start, stop = _cpu_window(events, window)
    result = CpuUtilization[]
    (isempty(events) || start == stop) && return result
    edges = range(0.0, Float64(stop - start); length=bins + 1)
    counts = _cpu_bins(events, edges, start)
    # Offsets stay small, but adding them to a large absolute timestamp can
    # collapse adjacent bins. Retain enough precision for the returned times.
    origin = eps(Float64(max(abs(start), abs(stop)))) >= step(edges) ? big(start) : start
    for key in sort!(collect(keys(counts)))
        busy, observed = counts[key]
        machine_id, cpu = key
        for i in 1:bins
            width = edges[i + 1] - edges[i]
            width > 0 || throw(ArgumentError("bins are too narrow for the selected window"))
            active = min(busy[i], width)
            push!(
                result,
                CpuUtilization(;
                    machine_id,
                    cpu,
                    start_time=(origin + edges[i]) * ns,
                    duration=width * ns,
                    busy_time=active * ns,
                    observed_time=min(observed[i], width) * ns,
                    utilization=iszero(observed[i]) ? missing : active / width,
                ),
            )
        end
    end
    return result
end
