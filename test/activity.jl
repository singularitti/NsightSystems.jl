if isdefined(Base, :get_extension)
    using SQLite: SQLite
end

@testset "CUDA kernel pacing" begin
    report = Report((;
        StringIds=[(id=1, value="step"), (id=2, value="step_long")],
        CUPTI_ACTIVITY_KIND_KERNEL=(;
            shortName=[1, 1, 2, 1, 1],
            start=[25, 15, 19, 10, 30],
            :end => [30, 21, 20, 18, missing],
        ),
    ))
    pace = kernel_pace(report, "step"; session_start=2ns)
    @test [p.iteration for p in pace] == [1, 2, 3]
    @test [p.start_time for p in pace] == [10ns, 15ns, 25ns]
    @test [p.delta for p in pace] == [8ns, -3ns, 4ns]
    @test [p.cumulative_delta for p in pace] == [8ns, 5ns, 9ns]
    @test [p.cumulative_duration for p in pace] == [8ns, 14ns, 19ns]
    @test isempty(kernel_pace(report, "ste"))
    @test :end_time in Tables.schema(kernel_pace(report, "none")).names
end

@testset "MPI function durations" begin
    source = (;
        StringIds=[(id=1, value="MPI_Test"), (id=2, value="MPI_Test")],
        MPI_START_WAIT_EVENTS=(; textId=[1, 1], start=[0, 8], :end => [4, 8]),
        MPI_OTHER_EVENTS=(; textId=[2, 2, 3], start=[5, 16, 20], :end => [13, missing, 35]),
    )
    summary = only(mpi_summary(source))
    @test summary.operation == "MPI_Test"
    @test summary.instances == 2
    @test summary.total_time == 12ns
    @test (summary.q1, summary.median_time, summary.q3) == (5ns, 6ns, 7ns)
    @test isempty(mpi_summary((;)))
end

@testset "MPI and UCX kernel overlap" begin
    process = Int64(42) << 24
    remote = (Int64(1) << 48) | process
    kernels = (;
        start=[5, 0, 17, 0],
        :end => [12, 6, 20, 20],
        globalPid=[process, process, process, remote],
        deviceId=[1, 0, 0, 0],
    )
    calls = (;
        start=[7, 3, 15, 0],
        :end => [14, 9, 19, 10],
        globalTid=[process + 1, process + 2, process + 2, 1],
    )
    report = Report((;
        CUPTI_ACTIVITY_KIND_KERNEL=kernels,
        MPI_P2P_EVENTS=calls,
        UCP_SUBMIT_EVENTS=calls,
        UCP_PROGRESS_EVENTS=[(; start=3, :end => 5, globalTid=process + 1)],
        UCP_EVENTS=[(; start=5, :end => missing, globalTid=process + 3)],
    ))
    result = mpi_gpu_time_utilization(report; bins=2)
    @test result == ucx_gpu_time_utilization(report; bins=2)
    @test length(result) == 6
    @test result[1].communication_fraction == 1.0
    @test result[1].kernel_fraction == result[1].overlap_fraction == 0
    @test (result[3].pid, result[3].global_pid) == (42, process)
    @test result[3].kernel_fraction == 1
    @test result[3].communication_fraction ≈ result[3].overlap_fraction ≈ 0.7
    @test result[4].start_time == result[4].duration == 10ns
    @test result[4].kernel_fraction ≈ 0.5
    @test result[4].communication_fraction ≈ 0.8
    @test result[4].overlap_fraction ≈ 0.4
    @test (result[5].pid, result[5].global_pid) == (42, remote)
    @test result[5].communication_fraction == result[5].overlap_fraction == 0
    clipped = mpi_gpu_time_utilization(report; bins=1, window=(9ns, 13ns))
    @test clipped[2].overlap_fraction ≈ 0.75
    @test_throws ArgumentError mpi_gpu_time_utilization(report; bins=0)
    @test_throws ArgumentError ucx_gpu_time_utilization(report; window=(10ns, 5ns))
    @test isempty(mpi_gpu_time_utilization((; CUPTI_ACTIVITY_KIND_KERNEL=kernels)))
end

@testset "DxgKrnl video memory changes" begin
    labels = [
        "Microsoft-Windows-DxgKrnl",
        "VidMmProcessUsageChange",
        "VidMmProcessCommitmentChange",
        "VidMmProcessBudgetChange",
        "AdapterAllocation",
        "Present",
        "Other",
    ]
    source = (;
        StringIds=[(id=i, value=value) for (i, value) in enumerate(labels)],
        GENERIC_EVENT_TYPES=[
            (typeId=i, etwProviderNameId=i == 7 ? 7 : 1, etwTaskNameId=i == 7 ? 2 : i) for
            i in 2:7
        ],
        ETW_EVENTS=(;
            typeId=[2, 3, 4, 5, 6, 6, 7, 2],
            timestamp=[15, 20, 1, 2, 10, 20, 11, 22],
            globalTid=fill((Int64(2) << 24) + 1, 8),
            data=[
                """{"ProcessId":2,"MemorySegmentGroup":"Local",
                    "NewUsage":0,"pDxgAdapter":"A"}""",
                """{"ProcessId":2,"MemorySegmentGroup":"NonLocal","Commitment":80}""",
                """{"ProcessId":"2","MemorySegmentGroup":"Local","NewBudget":200}""",
                """{"hVidMmGlobalAlloc":"0xffffffffffffffff","pDxgAdapter":"A"}""",
                missing,
                missing,
                """{"ProcessId":2,"MemorySegmentGroup":"Local","NewUsage":50}""",
                """{"ProcessId":2,"MemorySegmentGroup":"Local","NewUsage":16}""",
            ],
        ),
        MEMORY_TRANSFER_EVENTS=[
            (allocationGlobalHandle=-1, gpu=3),
            (allocationGlobalHandle=-1, gpu=4),
            (allocationGlobalHandle=-1, gpu=4),
        ],
    )
    samples = gpu_vram_usage_trace(Report(source))
    @test [r.metric for r in samples] == ["budget", "usage", "commitment", "usage"]
    @test [r.bytes for r in samples] == [200, 0, 80, 16]
    @test isequal([r.frame_id for r in samples], [0, 1, 1, missing])
    @test samples[2].gpu_id == 3
    @test samples[3].segment == "NonLocal"
    @test ismissing(samples[3].gpu_id)
    if isdefined(Base, :get_extension)
        db = SQLite.DB()
        try
            for (name, table) in pairs(source)
                SQLite.load!(table, db, string(name))
            end
            @test isequal(gpu_vram_usage_trace(db), samples)
        finally
            SQLite.DBInterface.close!(db)
        end
    end
end
