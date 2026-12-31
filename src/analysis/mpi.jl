export mpi_event_trace, mpi_event_summary, mpi_message_size_summary

const MPI_EVENT_TABLES = (
    (:MPI_P2P_EVENTS, "p2p"),
    (:MPI_START_WAIT_EVENTS, "start-wait"),
    (:MPI_OTHER_EVENTS, "other"),
    (:MPI_COLLECTIVES_EVENTS, "collectives"),
)

const MpiGroup = Tuple{String,Union{Missing,Int64}}

Base.@kwdef struct MpiEvent <: ReportRow
    source::String
    operation::Union{Missing,String}
    name_id::Union{Missing,Int64}
    start_time::Union{Missing,Nanosecond}
    end_time::Union{Missing,Nanosecond}
    duration::Union{Missing,Nanosecond}
    global_tid::Union{Missing,Int64}
    pid::Union{Missing,Int64}
    tid::Union{Missing,Int64}
    rank::Union{Missing,Int64}
    tag::Union{Missing,Int64} = missing
    peer_rank::Union{Missing,Int64} = missing
    root_rank::Union{Missing,Int64} = missing
    size_bytes::Union{Missing,Int64} = missing
    collective_send_bytes::Union{Missing,Int64} = missing
    collective_recv_bytes::Union{Missing,Int64} = missing
end

Base.@kwdef struct MpiEventSummary <: ReportRow
    time_fraction::Float64
    total_time::IntegerNanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::IntegerNanosecond
    max_time::IntegerNanosecond
    std_dev::Nanosecond
    source::String
    operation::Union{Missing,String}
    name_id::Union{Missing,Int64}
end

Base.@kwdef struct MpiMessageSummary <: ReportRow
    total_bytes::Int64
    instances::Int
    average_bytes::Float64
    median_bytes::Float64
    min_bytes::Int64
    max_bytes::Int64
    std_dev_bytes::Float64
    source::String
    operation::Union{Missing,String}
    name_id::Union{Missing,Int64}
end

function _mpi_times(row)
    start = _int_field(row, :start)
    stop = _int_field(row, :end)
    duration = stop - start
    if !ismissing(duration) && duration < 0
        throw(ArgumentError("MPI event ends before it starts"))
    end
    return start, stop, duration
end

"""
    mpi_event_trace(source)

Read the available Nsight Systems MPI event tables in timestamp order. Resolve
event names through `StringIds` and ranks through `MPI_RANKS` when available.
Timestamps and durations carry nanosecond units. The point-to-point and
collective fields carry byte counts. Unavailable values are `missing`.
"""
function mpi_event_trace(source)
    strings = _strings(source)
    ranks = Dict{Int64,Int64}()
    for row in _table(source, :MPI_RANKS; optional=true)
        thread = _int_field(row, :globalTid)
        rank = _int_field(row, :rank)
        (ismissing(thread) || ismissing(rank)) && continue
        ranks[thread] = rank
    end
    events = MpiEvent[]
    for (table, kind) in MPI_EVENT_TABLES
        p2p = kind == "p2p"
        collective = kind == "collectives"
        for row in _table(source, table; optional=true)
            start, stop, duration = _mpi_times(row)
            name_id = _int_field(row, :textId)
            thread = _int_field(row, :globalTid)
            push!(
                events,
                MpiEvent(;
                    source=kind,
                    operation=get(strings, name_id, missing),
                    name_id,
                    start_time=ismissing(start) ? missing : start * ns,
                    end_time=ismissing(stop) ? missing : stop * ns,
                    duration=ismissing(duration) ? missing : duration * ns,
                    global_tid=thread,
                    pid=ismissing(thread) ? missing : (thread >> 24) & ID_MASK,
                    tid=ismissing(thread) ? missing : thread & ID_MASK,
                    rank=get(ranks, thread, missing),
                    tag=p2p ? _int_field(row, :tag) : missing,
                    peer_rank=p2p ? _int_field(row, :remoteRank) : missing,
                    root_rank=collective ? _int_field(row, :rootRank) : missing,
                    size_bytes=p2p ? _int_field(row, :size) : missing,
                    collective_send_bytes=collective ? _int_field(row, :size) : missing,
                    collective_recv_bytes=if collective
                        _int_field(row, :recvSize)
                    else
                        missing
                    end,
                ),
            )
        end
    end
    return sort!(events; by=e -> e.start_time)
end

"""
    mpi_event_summary(source)

Summarize completed MPI events by source and original name ID. Each time
fraction is relative to the sum of all included event durations.
"""
function mpi_event_summary(source)
    strings = _strings(source)
    groups = Dict{MpiGroup,Vector{Int64}}()
    overall = 0
    for (table, kind) in MPI_EVENT_TABLES
        for row in _table(source, table; optional=true)
            _, _, duration = _mpi_times(row)
            ismissing(duration) && continue
            name_id = _int_field(row, :textId)
            push!(get!(Vector{Int64}, groups, (kind, name_id)), duration)
            overall += duration
        end
    end
    result = MpiEventSummary[
        MpiEventSummary(;
            _time_stats(times, overall)...,
            source=kind,
            operation=get(strings, name_id, missing),
            name_id,
        ) for ((kind, name_id), times) in groups
    ]
    return sort!(result; by=r -> (-r.total_time, r.source, r.name_id))
end

"""
    mpi_message_size_summary(source)

Summarize MPI message sizes in bytes. Point-to-point sizes use source `p2p`.
The send and receive sizes for collective calls use sources `coll_send` and
`coll_recv`. Omit missing sizes and retain zero-byte messages.
"""
function mpi_message_size_summary(source)
    strings = _strings(source)
    groups = Dict{MpiGroup,Vector{Int64}}()
    for (table, columns) in (
        (:MPI_P2P_EVENTS, ((:size, "p2p"),)),
        (:MPI_COLLECTIVES_EVENTS, ((:size, "coll_send"), (:recvSize, "coll_recv"))),
    )
        for row in _table(source, table; optional=true)
            name_id = _int_field(row, :textId)
            for (column, kind) in columns
                bytes = _int_field(row, column)
                ismissing(bytes) && continue
                bytes >= 0 || throw(ArgumentError("negative MPI message size"))
                push!(get!(Vector{Int64}, groups, (kind, name_id)), bytes)
            end
        end
    end
    result = MpiMessageSummary[
        MpiMessageSummary(;
            _size_stats(sizes)...,
            source=kind,
            operation=get(strings, name_id, missing),
            name_id,
        ) for ((kind, name_id), sizes) in groups
    ]
    return sort!(result; by=r -> (-r.total_bytes, r.source, r.name_id))
end
