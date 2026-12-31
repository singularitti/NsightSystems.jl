@testset "CUDA synchronization and memory diagnostics" begin
    pid = (1 << 48) | (7 << 24)
    other = (2 << 48) | (7 << 24)
    call(id, corr, start, stop; tid=pid + 8) =
        (; nameId=id, correlationId=corr, start, var"end"=stop, globalTid=tid)

    copy_event(id; size=64001, kind=1, src=0, dst=2, from=missing, to=0) = (;
        start=100,
        var"end"=100 + id,
        globalPid=pid,
        correlationId=id,
        srcKind=src,
        dstKind=dst,
        copyKind=kind,
        srcDeviceId=from,
        dstDeviceId=to,
        bytes=size,
        greenContextId=0,
    )

    fill_event(id, kind) = (;
        start=100,
        var"end"=100 + id,
        globalPid=pid,
        correlationId=id,
        memKind=kind,
        bytes=8,
        greenContextId=3,
    )

    nvtx(kind, start, stop, text) =
        (; eventType=kind, start, var"end"=stop, text, domainId=1, globalTid=pid + 8)
    report = Report((;
        StringIds=[
            (id=1, value="cudaDeviceSynchronize_v3020"),
            (id=2, value="cudaStreamSynchronize"),
            (id=3, value="cudaEventSynchronize"),
            (id=4, value="cudaMemcpy2DAsync_v3020"),
            (id=5, value="cudaMemcpy"),
            (id=6, value="cudaMemset"),
            (id=7, value="cudaMemsetAsync"),
        ],
        ENUM_CUDA_MEM_KIND=[
            (id=0, label="Pageable"),
            (id=1, label="Pinned"),
            (id=2, label="Device"),
            (id=4, label="Managed"),
        ],
        CUPTI_ACTIVITY_KIND_RUNTIME=[
            call(1, 11, 8, 11),
            call(2, 12, 20, 30),
            call(3, 13, 1, 90),
            call(2, 14, 23, 24; tid=pid + 9),
            call(1, 15, 21, 23; tid=other + 8),
            call(4, 1, 10, 11),
            call(4, 2, 10, 11),
            call(4, 3, 10, 11),
            call(4, 5, 10, 11; tid=other + 8),
            call(5, 4, 10, 11),
            call(5, 5, 10, 11),
            call(5, 6, 10, 11),
            call(5, 7, 10, 11),
            call(6, 16, 10, 11),
            call(6, 17, 10, 11),
            call(6, 18, 10, 11),
            call(7, 19, 10, 11),
        ],
        CUPTI_ACTIVITY_KIND_MEMCPY=[
            copy_event(1),
            copy_event(2; src=1),
            copy_event(3; src=2, dst=0, kind=2),
            copy_event(4; size=64000),
            copy_event(5),
            copy_event(6; from=0, kind=8),
            copy_event(7; kind=2, size=100, src=2, dst=1),
        ],
        CUPTI_ACTIVITY_KIND_MEMSET=[
            fill_event(16, 1), fill_event(17, 2), fill_event(18, 4), fill_event(19, 1)
        ],
        NVTX_EVENTS=[
            nvtx(59, 20, 30, "step"), nvtx(75, 1, missing, "app"), nvtx(59, 5, 10, "step")
        ],
    ))
    calls = api_synchronizations(report; process=7, thread=8)
    @test getproperty.(calls, :duration) == [10ns, 3ns, 2ns]
    @test only(api_synchronizations(report; nvtx="step@app")).operation ==
        "cudaDeviceSynchronize_v3020"
    @test only(api_synchronizations(report; nvtx="step@app/1")).duration == 10ns
    @test length(api_synchronizations(report; start=11ns, stop=20)) == 1
    @test only(api_synchronizations(report; rows=1)).start_time == 20ns
    @test isempty(api_synchronizations(report; rows=0))
    @test_throws ArgumentError api_synchronizations(report; nvtx="step@app", thread=8)
    @test_throws ArgumentError api_synchronizations(report; nvtx="step")
    @test_throws ArgumentError api_synchronizations(report; start=3, stop=2)
    @test_throws ArgumentError api_synchronizations(report; rows=-2)
    @test_throws ArgumentError api_synchronizations((
        CUPTI_ACTIVITY_KIND_RUNTIME=[call(1, 1, 2, 3)],
    ))
    async = asynchronous_memcpy(report; start=100ns, rows=-1)
    @test getproperty.(async, :correlation_id) == [3, 1]
    @test async[1].destination_memory_kind == async[2].source_memory_kind == "Pageable"
    @test ismissing(async[1].green_context_id)
    sync = synchronous_memcpy(report)
    @test getproperty.(sync, :correlation_id) == [7, 5]
    @test sync[2].bytes == 64001
    @test sync[2].global_pid == pid
    fills = synchronous_memset(report)
    @test getproperty.(fills, :source_memory_kind) == ["Managed", "Pinned"]
    @test fills[1].green_context_id == 3
    @test Tables.schema(synchronous_memset(report; stop=100ns)) == Tables.schema(fills)
end

@testset "DX12 memory diagnostics" begin
    operation(i, heap, page, flags=0) =
        (; traceEventId=i, heapType=heap, cpuPageProperty=page, heapFlags=flags, gpu=3)
    report = Report((;
        StringIds=[
            (id=1, value="ID3D12Device::CreateHeap1"),
            (id=2, value="ID3D12Device::CreateCommittedResource"),
            (id=3, value="ID3D12Resource::ReadFromSubresource"),
            (id=4, value="ID3D12Resource::WriteToSubresource"),
        ],
        DX12_API=[
            (; id=i, nameId=name, start=i, var"end"=10, globalTid=(5 << 24) + 42) for
            (i, name) in enumerate((1, 2, 3, 3, 4, 4, 1, 4))
        ],
        DX12_MEMORY_OPERATION=[
            operation(1, 0, 0),
            operation(2, 0, 0),
            operation(3, 1, 2),
            operation(4, 0, 2),
            operation(5, 2, 3),
            operation(6, 0, 3),
            operation(7, 0, 0, 4096),
            operation(8, 1, 2),
        ],
    ))
    warnings = dx12_memory_operations(report)
    @test getproperty.(warnings, :warning_type) == [
        "D3D12_HEAP_CREATED_WITH_ZEROING",
        "D3D12_COMMITTED_RESOURCE_CREATED_WITH_ZEROING",
        "D3D12_READ_FROM_UPLOAD_HEAP_SUBRESOURCE",
        "D3D12_READ_FROM_SUBRESOURCE_TO_WRITE_COMBINE_PAGE",
        "D3D12_WRITE_TO_READBACK_HEAP_SUBRESOURCE",
        "D3D12_WRITE_TO_SUBRESOURCE_FROM_WRITE_BACK_PAGE",
    ]
    @test warnings[1].tid == 42
    @test only(dx12_memory_operations(report; stop=2ns)).duration == 9ns
end

@testset "GPU activity diagnostics" begin
    pid = 7 << 24
    cuda(start, stop; device=0, context=1) =
        (; start, var"end"=stop, deviceId=device, globalPid=pid, contextId=context)

    gfx(start, stop) =
        (; start, var"end"=stop, gpu=0, globalTid=pid + 9, shortContextId=3, contextId=2)

    pause(start, stop; name=1, tid=pid + 20) =
        (; start, var"end"=stop, globalTid=tid, nameId=name)
    report = Report((;
        StringIds=[
            (id=1, value="CUDA profiling data flush overhead"),
            (id=2, value="Vulkan profiling overhead"),
        ],
        CUPTI_ACTIVITY_KIND_KERNEL=[
            cuda(0, 40), cuda(10, 20), cuda(11, 19; context=2), cuda(10, 20; device=1)
        ],
        CUPTI_ACTIVITY_KIND_MEMCPY=[cuda(44, 50; context=5)],
        CUPTI_ACTIVITY_KIND_MEMSET=[cuda(44, 50; device=1)],
        PROFILER_OVERHEAD=[
            pause(10, 49),
            pause(25, 30),
            pause(31, 40; tid=(1 << 48) + pid + 20),
            pause(20, 44; name=2),
        ],
        VULKAN_WORKLOAD=[gfx(10, 20), gfx(44, 50)],
        OPENGL_WORKLOAD=[gfx(10, 20), gfx(44, 50)],
        DX12_WORKLOAD=[gfx(10, 20), gfx(44, 50)],
    ))
    gaps = gpu_gap_diagnostics(report; threshold=5ns)
    @test getproperty.(gaps, :duration) == [24ns, 24ns, 14ns, 14ns]
    @test getproperty.(gaps, :api) == [:dx12, :opengl, :cuda, :cuda]
    @test getproperty.(gaps, :context_id) == [3, 2, 5, 1]
    @test gaps[3].start_time == 30ns
    @test isempty(gpu_gap_diagnostics(report; threshold=24ns))
    @test isempty(gpu_gap_diagnostics(report))
    @test_throws ArgumentError gpu_gap_diagnostics(report; threshold=-1ns)
    low = low_gpu_utilization(report; chunks=4)
    @test getproperty.(low, :api) == [:cuda, :cuda, :dx12, :opengl]
    @test getproperty.(low, :duration) == [10ns, 10ns, 20ns, 20ns]
    @test low[1].start_time == 30ns
    @test low[1].in_use_percent == 0
    @test low[1].context_id == 5
    @test_throws ArgumentError low_gpu_utilization(report; chunks=0)
    @test_throws ArgumentError low_gpu_utilization(report; chunks=1001)
    @test_throws ArgumentError low_gpu_utilization((;))
    # Width 4 ns, shortened last chunk 3 ns. The first chunk has 150% usage.
    partial = (; CUPTI_ACTIVITY_KIND_KERNEL=[cuda(1, 5), cuda(2, 4), cuda(11, 12)])
    run = only(low_gpu_utilization(partial; chunks=3))
    @test (run.start_time, run.duration, run.in_use_percent) == (5ns, 7ns, 14.3)
    @test only(low_gpu_utilization(partial; chunks=3, threshold=160)).in_use_percent == 63.6
    @test only(low_gpu_utilization(partial; chunks=30)).duration == 6ns
    # Subtract the origin before computing chunk boundaries to retain single ns gaps.
    origin = 1 << 54
    precise = (;
        CUPTI_ACTIVITY_KIND_KERNEL=[cuda(origin, origin + 1), cuda(origin + 2, origin + 3)]
    )
    @test only(gpu_gap_diagnostics(precise; threshold=0ns)).start_time == (origin + 1) * ns
    @test only(low_gpu_utilization(precise; chunks=3)).duration == 1ns
end

if isdefined(Base, :get_extension)
    using SQLite: SQLite, DBInterface

    @testset "Diagnostics from a SQLite connection" begin
        db = SQLite.DB()
        try
            for sql in (
                "CREATE TABLE StringIds(id INTEGER, value TEXT)",
                "INSERT INTO StringIds VALUES (1, 'cudaMemcpy'), (2, 'CUDA profiling overhead')",
                "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid INTEGER, nameId INTEGER, correlationId INTEGER)",
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (16777217, 1, 1)",
                "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER, end INTEGER, globalPid INTEGER, deviceId INTEGER, correlationId INTEGER, bytes INTEGER, copyKind INTEGER, srcDeviceId INTEGER, dstDeviceId INTEGER)",
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1, 3, 16777216, 0, 1, 65536, 1, NULL, 0), (9, 11, 16777216, 0, 1, 4096, 1, NULL, 0)",
                "CREATE TABLE PROFILER_OVERHEAD(start INTEGER, end INTEGER, globalTid INTEGER, nameId INTEGER)",
                "INSERT INTO PROFILER_OVERHEAD VALUES (5, 7, 16777217, 2)",
                "PRAGMA query_only = ON",
            )
                DBInterface.execute(db, sql)
            end
            @test only(synchronous_memcpy(db)).operation == "cudaMemcpy"
            gaps = gpu_gap_diagnostics(db; threshold=1ns)
            @test getproperty.(gaps, :start_time) == [3ns, 7ns]
            @test only(low_gpu_utilization(db; chunks=1, threshold=70)).in_use_percent == 60
        finally
            DBInterface.close!(db)
        end
    end
end
