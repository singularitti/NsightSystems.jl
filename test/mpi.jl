@testset "MPI event and message summaries" begin
    thread = (Int64(1) << 48) | (Int64(42) << 24) | 19
    source = (;
        StringIds=[
            (id=1, value="MPI_Send"),
            (id=2, value="MPI_Bcast"),
            (id=3, value="MPI_Wait"),
            (id=4, value="MPI_Send"),
        ],
        MPI_RANKS=[(globalTid=thread, rank=2), (globalTid=thread + 1, rank=3)],
        MPI_P2P_EVENTS=(;
            start=[50, 10, 15],
            :end => [60, 30, 20],
            globalTid=[thread, thread, thread + 1],
            textId=[1, 1, 4],
            size=[0, 128, 16],
            tag=[7, 1, 1],
            remoteRank=[5, 4, 2],
        ),
        MPI_START_WAIT_EVENTS=[(; start=5, :end => 9, textId=3, globalTid=thread)],
        MPI_COLLECTIVES_EVENTS=(;
            start=[30, 40],
            :end => [40, 45],
            globalTid=[thread, thread + 1],
            textId=[2, 2],
            size=[64, missing],
            recvSize=[missing, 32],
            rootRank=[2, 2],
        ),
        MPI_OTHER_EVENTS=[(;
            start=100, :end => missing, textId=missing, globalTid=missing
        )],
    )
    trace = mpi_event_trace(source)
    @test length(trace) == 7
    @test getproperty.(trace, :start_time) ≈ [5ns, 10ns, 15ns, 30ns, 40ns, 50ns, 100ns]
    @test trace[2].duration ≈ 20ns
    @test trace[2].end_time ≈ 30ns
    @test trace[2].global_tid == thread
    @test (trace[2].pid, trace[2].tid, trace[2].rank, trace[2].tag, trace[2].peer_rank) ==
        (42, 19, 2, 1, 4)
    @test trace[3].rank == 3
    @test ismissing(trace[2].root_rank)
    @test ismissing(trace[1].size_bytes)
    @test ismissing(trace[1].tag)
    @test trace[4].root_rank == 2
    @test trace[4].collective_send_bytes == 64
    @test trace[5].collective_recv_bytes == 32
    @test ismissing(trace[4].size_bytes)
    @test ismissing(trace[end].duration)
    @test ismissing(trace[end].operation)
    @test ismissing(trace[end].rank)

    timings = mpi_event_summary(source)
    @test [(r.source, r.operation, r.name_id, r.instances) for r in timings] == [
        ("p2p", "MPI_Send", 1, 2),
        ("collectives", "MPI_Bcast", 2, 2),
        ("p2p", "MPI_Send", 4, 1),
        ("start-wait", "MPI_Wait", 3, 1),
    ]
    @test [r.total_time for r in timings] ≈ [30ns, 15ns, 5ns, 4ns]
    @test timings[1].time_fraction ≈ 30 / 54

    sizes = mpi_message_size_summary(source)
    report = Report(source)
    @test report.tables.MPI_P2P_EVENTS.size === source.MPI_P2P_EVENTS.size
    @test isequal(mpi_event_trace(report), trace)
    @test isequal(mpi_event_summary(report), timings)
    @test isequal(mpi_message_size_summary(report), sizes)
    @test [(r.source, r.name_id, r.total_bytes, r.instances) for r in sizes] == [
        ("p2p", 1, 128, 2),
        ("coll_send", 2, 64, 1),
        ("coll_recv", 2, 32, 1),
        ("p2p", 4, 16, 1),
    ]
    @test sizes[1].min_bytes == 0
    @test sizes[1].median_bytes == 64

    # Partial exports can lack the optional lookup tables and entire event classes.
    partial = Dict(
        "MPI_COLLECTIVES_EVENTS" => [(; textId=12, start=0, :end => 4, recvSize=8)]
    )
    @test ismissing(only(mpi_event_trace(partial)).operation)
    @test ismissing(only(mpi_event_trace(partial)).rank)
    @test only(mpi_event_summary(partial)).time_fraction == 1.0
    @test only(mpi_message_size_summary(partial)).source == "coll_recv"
    @test isempty(mpi_event_trace((;)))
    @test isempty(mpi_event_summary((;)))
    @test isempty(mpi_message_size_summary((;)))
end
