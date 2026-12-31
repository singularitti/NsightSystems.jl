@testset "NCCL ranges and legacy projection" begin
    pid = 9 << 24
    other = pid | (1 << 48)
    events = [
        (; start=10, var"end"=30, eventType=59, globalTid=pid + 4, domainId=3, textId=1),
        (; start=0, eventType=75, globalTid=pid + 1, domainId=3, text="NCCL"),
        (; start=1, eventType=75, globalTid=other + 1, domainId=3, text="Other"),
        (; start=2, var"end"=5, eventType=60, globalTid=other + 4, domainId=3, textId=1),
    ]
    report = Report((;
        NVTX_EVENTS=events,
        StringIds=[(; id=1, value="AllReduce")],
        CUPTI_ACTIVITY_KIND_RUNTIME=[(;
            globalTid=pid + 4, correlationId=2, start=14, var"end"=22
        )],
        CUPTI_ACTIVITY_KIND_KERNEL=[
            (; globalPid=pid, correlationId=2, start=20, var"end"=50),
            (; globalPid=other, correlationId=2, start=2, var"end"=100),
        ],
    ))
    event = only(nccl_trace(report))
    @test event.kind == :range
    @test event.operation == "AllReduce"
    @test only(nccl_summary(report)).total_time == 20ns
    @test only(nccl_gpu_projection_summary(report)).total_time == 30ns
    @test isempty(nccl_pace(report))
    @test isempty(nccl_straggler_trace(report))
    empty_report = (; NVTX_EVENTS=events[3:4])
    @test isempty(nccl_summary(empty_report))
    @test :operation in Tables.schema(nccl_trace(empty_report)).names
end

@testset "NCCL advanced operations" begin
    comm(rank) = """{"Hash":18446744073709551615,"Rank":$rank,"NumRanks":4}"""

    function event(start, stop, payload; name="AllReduce")
        return (;
            start,
            var"end"=stop,
            jsonText=payload,
            eventType=60,
            globalTid=1,
            domainId=9,
            text=name,
        )
    end

    function channel(start, stop, rank, id; count=256)
        payload = """{"GpuTimeBegin":10000,"ApiId":$id,"Count":$count,
            "Datatype":4,"Comm":$(comm(rank))}"""
        return event(start, stop, payload)
    end
    id = typemax(UInt64) - 1
    events = [
        (; start=0, eventType=75, globalTid=1, domainId=9, text="NCCL"),
        event(1, 1, """[{"ApiVersion":7},$(comm(0))]"""),
        event(2, 4, """[{"GraphCaptured":0,"Stream":"s","ApiId":$id},$(comm(0))]"""),
        channel(11, 22, 0, id),
        channel(10, 20, 0, id),
        channel(14, 24, 1, id),
        channel(25, 27, 0, 3),
        channel(30, 36, 0, 4),
        channel(31, 39, 1, 4),
        channel(32, 33, 0, 0),
        event(
            40,
            43,
            """{"GpuTimeBegin":8,"ApiLocalId":99,"GlobalMatchId":$id,
  "Comm":$(comm(1)),"Count":8,"Datatype":5}""";
            name="Send",
        ),
    ]
    strings = [(; id=4, value="ncclFloat32"), (; id=5, value="unknown")]
    source = (; NVTX_EVENTS=events, StringIds=strings)
    trace = nccl_trace(source)
    @test length(trace) == 7
    @test trace[1].kind == :api
    @test trace[2].communicator == typemax(UInt64)
    @test trace[2].api_id == id
    @test trace[2].channels == 2
    @test trace[2].duration == 12ns
    @test trace[2].message_bytes == 1024
    @test last(trace).kind == :p2p
    @test last(trace).match_id == id
    @test ismissing(last(trace).message_bytes)
    stats = first(nccl_summary(source))
    @test stats.instances == 3
    @test stats.total_time == 25ns
    @test stats.message_size == "1-16 KiB"
    @test length(nccl_summary(source; by_rank=true)) == 3
    @test first(nccl_gpu_projection_summary(source)).instances == 5
    pace = nccl_pace(source)
    @test [row.api_id for row in pace] == [id, id, 4, 4]
    @test pace[3].delta == 8ns
    @test pace[3].cumulative_duration == 18ns
    @test pace[3].cumulative_delta == 18ns
    waits = nccl_straggler_trace(source)
    @test waits[1].start_wait == 4ns
    @test waits[2].exit_delay == 2ns
    @test waits[2].last_to_exit
    @test waits[3].observed_ranks == 1
    push!(events, channel(33, 34, 0, 4; count=12))
    @test_throws ArgumentError nccl_trace(source)
end

@testset "NCCL kernel overlap and utilization" begin
    function kernel(start, stop, name; pid=0, device=0)
        return (; start, var"end"=stop, shortName=name, globalPid=pid, deviceId=device)
    end
    kernels = [
        kernel(0, 12, 1),
        kernel(1, 7, "ncclA"),
        kernel(2, 5, "ncclB"),
        kernel(4, 8, "compute"),
        kernel(6, 14, "compute"),
        kernel(7, 9, "compute"; pid=1 << 48),
        kernel(8, 9, "ncclA"; device=1),
    ]
    source = (;
        CUPTI_ACTIVITY_KIND_KERNEL=kernels, StringIds=[(; id=1, value="ncclKernel")]
    )
    trace = nccl_gpu_overlap_trace(source)
    @test length(trace) == 7
    @test trace[1].communication_overlap == 6ns
    @test trace[1].compute_overlap == 8ns
    @test trace[4].communication_overlap == 4ns
    @test trace[4].compute_overlap == 2ns
    @test trace[6].communication_overlap == 0ns
    @test trace[7].compute_overlap == 0ns
    bins = nccl_gpu_time_utilization(source; bins=2, window=(2ns, 14ns))
    @test length(bins) == 6
    @test bins[1].communication_fraction == 1
    @test bins[1].compute_fraction ≈ 4 / 6
    @test bins[1].overlap_fraction ≈ 4 / 6
    @test bins[2].kernel_fraction == 1
    @test bins[2].overlap_fraction ≈ 4 / 6
    @test bins[3].communication_fraction == 0
    @test isempty(nccl_gpu_overlap_trace((; CUPTI_ACTIVITY_KIND_KERNEL=kernels[4:5])))
    @test_throws ArgumentError nccl_gpu_time_utilization(source; bins=0)
    @test_throws ArgumentError nccl_gpu_time_utilization(source; window=(5ns, 4ns))
end

if isdefined(Base, :get_extension)
    using SQLite: SQLite, DBInterface

    @testset "NCCL SQLite payload" begin
        db = SQLite.DB()
        try
            DBInterface.execute(
                db,
                """CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER,
                   eventType INTEGER, domainId INTEGER, text TEXT, jsonText TEXT)""",
            )
            DBInterface.execute(
                db,
                """INSERT INTO NVTX_EVENTS VALUES
                   (0, NULL, 7, 75, 2, 'NCCL', NULL),
                   (5, 10, 7, 60, 2, 'Broadcast',
                   '{"GpuTimeBegin":102,"ApiId":18446744073709551615,
                     "Comm":{"Hash":11,"Rank":0}}')""",
            )
            @test only(nccl_trace(db)).api_id == typemax(UInt64)
            @test only(nccl_summary(db)).total_time == 5ns
        finally
            DBInterface.close!(db)
        end
    end
end
