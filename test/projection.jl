@testset "NVTX ranges, launch attribution and pacing" begin
    process = Int64(7) << 24
    other_host = process | (Int64(1) << 48)
    thread = process + 5
    event(kind, start, stop, label; tid=thread, domain=1, last_tid=missing, id=missing) = (;
        eventType=kind,
        start,
        :end => stop,
        globalTid=tid,
        endGlobalTid=last_tid,
        domainId=domain,
        text=label,
        textId=id,
    )

    call(start, stop, correlation; tid=thread, chain=missing) =
        (; start, :end => stop, globalTid=tid, correlationId=correlation, callchainId=chain)

    gpu(start, stop, correlation; pid=process, device=0, stream=1) = (;
        start,
        :end => stop,
        globalPid=pid,
        correlationId=correlation,
        deviceId=device,
        streamId=stream,
        demangledName=4,
        shortName=5,
    )

    source = (;
        StringIds=[
            (id=1, value="training"),
            (id=2, value="step"),
            (id=4, value="reduce<T>"),
            (id=5, value="reduce"),
        ],
        NVTX_EVENTS=[
            event(59, 10, 30, missing; id=2),
            event(59, 0, 100, "outer"),
            event(70, 50, 80, "step"),
            event(60, 20, 60, "crossing"),
            event(71, 0, 100, "cross-thread"; last_tid=thread + 1),
            event(75, 0, missing, missing; id=1, tid=thread + 2),
            event(75, 0, missing, "remote"; tid=other_host + 5),
            event(59, 105, missing, "step"),
            event(34, 110, missing, "marker"),
        ],
        CUPTI_ACTIVITY_KIND_RUNTIME=[
            call(50, 60, 3),
            call(10, 30, 1),
            call(29, 31, 2),
            call(9, 11, 4; tid=thread + 1),
            call(15, 16, 5; chain=42),
            call(10, 30, 1),
            call(20, 25, 6; tid=other_host + 5),
            call(90, 101, 7),
        ],
        CUPTI_ACTIVITY_KIND_KERNEL=[
            gpu(200, 240, 1),
            gpu(210, 230, 1; stream=2),
            gpu(245, 265, 3; device=1),
            gpu(0, 999, 1; pid=other_host),
            gpu(0, 999, 4),
            gpu(0, 999, 5),
            gpu(0, 999, 6),
            gpu(0, 999, 7),
        ],
        CUPTI_ACTIVITY_KIND_MEMCPY=[gpu(235, 250, 2)],
        CUPTI_ACTIVITY_KIND_MEMSET=[gpu(220, 227, 3; device=1)],
        CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS=[gpu(190, 193, 1)],
    )

    @testset "Style totals and CPU hierarchy" begin
        by_style = nvtx_push_pop_summary(source)
        @test [r.total_time for r in by_style] == [100ns, 55ns]
        @test last(by_style).time_fraction ≈ 55 / 155
        @test last(by_style).instances == 3
        @test first(nvtx_start_end_summary(source)).time_fraction ≈ 100 / 140
        @test all(r -> r.style == "StartEnd", nvtx_start_end_summary(source))
        tree = nvtx_push_pop_trace(Report(source))
        @test getproperty.(tree, :range_id) == [2, 1, 3, 8]
        @test tree[1].children == 2
        @test tree[1].child_duration == tree[1].self_duration == 50ns
        @test tree[2].range_stack == [2, 1]
        @test tree[2].parent_id == 2
        @test tree[2].level == 1
        @test tree[2].operation == "training:step"
        @test ismissing(tree[4].parent_id)
        @test tree[4].end_time == 110ns

        overlapping = (;
            NVTX_EVENTS=[
                event(59, 0, 30, "root"),
                event(59, 5, 17, "a"),
                event(59, 10, 20, "b"),
                event(59, 11, 12, "c"),
                event(59, 11, 12, "d"),
                event(59, 11, 12, "e"; domain=2),
                event(59, 11, 12, "f"; tid=thread + 1),
            ]
        )
        tree = nvtx_push_pop_trace(overlapping)
        @test tree[1].children == 2
        @test tree[1].child_duration == 15ns
        @test tree[5].range_stack == [1, 3, 4, 5]
        @test tree[6].level == tree[7].level == 0
    end

    @testset "GPU projection and kernel attribution" begin
        trace = nvtx_gpu_projection_trace(source)
        @test length(trace) == 4
        @test [r.label for r in trace] == ["outer", "step", "step", "crossing"]
        @test [r.duration for r in trace] == [75ns, 50ns, 45ns, 45ns]
        @test [r.start_time for r in trace] == [190ns, 190ns, 220ns, 220ns]
        @test [r.gpu_operations for r in trace] == [3, 1, 1, 2]
        @test trace[1].children == 3
        @test trace[2].range_stack == [2, 1]
        @test trace[4].style == "StartEnd"
        @test trace[4].original_start == 20ns
        @test trace[4].original_duration == 40ns
        @test trace[4].global_pid == process
        @test (trace[4].pid, trace[4].tid) == (7, 5)
        summary = nvtx_gpu_projection_summary(Report(source))
        step = only(filter(r -> r.operation == "training:step", summary))
        @test step.total_time == 95ns
        @test step.total_range_time == 50ns
        @test step.instances == step.total_gpu_operations == 2
        @test step.average_time == step.median_time == 47.5ns
        @test step.average_level == 1
        @test step.average_children == 0
        @test step.std_dev ≈ sqrt(12.5) * ns
        devices = nvtx_gpu_projection_summary(source; group_by=:device)
        @test sort([r.device_id for r in devices if r.operation == step.operation]) == [0, 1]
        streams = nvtx_gpu_projection_trace(source; group_by=:stream)
        @test [r.duration for r in streams if r.stream_id == 2] == [20ns, 20ns]
        kernels = nvtx_kernel_summary(source; name=:base)
        @test length(kernels) == 3
        @test all(r -> r.kernel == "reduce", kernels)
        kernel = only(filter(r -> r.operation == step.operation, kernels))
        @test kernel.kernel_instances == 3
        @test kernel.range_instances == 2
        @test kernel.total_time == 80ns
        @test kernel.median_time == 20ns
        @test first(nvtx_kernel_summary(source; name=:mangled)).kernel == "reduce<T>"
        nested = merge(
            source, (; NVTX_EVENTS=[event(59, 0, 35, "r"), event(59, 10, 30, "r")])
        )
        duplicate = only(nvtx_kernel_summary(nested))
        @test duplicate.range_instances == duplicate.kernel_instances == 2
        @test duplicate.total_time == 120ns
        columns = Dict(string(k) => Tables.columntable(v) for (k, v) in pairs(source))
        @test isequal(
            Tables.rowtable(nvtx_gpu_projection_trace(columns)), Tables.rowtable(trace)
        )
    end

    @testset "Completed ranges and gaps" begin
        cpu = nvtx_pace(source, "step"; session_start=5ns)
        @test getproperty.(cpu, :delta) == [5ns, 20ns]
        @test cpu[2].cumulative_duration == 50ns
        @test cpu[2].cumulative_delta == 25ns
        projected = nvtx_gpu_projection_pace(source, "step")
        @test getproperty.(projected, :delta) == [190ns, -20ns]
        @test projected[2].cumulative_duration == 95ns
        @test projected[2].cumulative_delta == 170ns
        @test isempty(nvtx_gpu_projection_pace(source, "cross-thread"))
        @test isempty(nvtx_pace(source, "absent"))
    end

    @testset "Schema and error handling" begin
        empty_source = merge(source, (; NVTX_EVENTS=source.NVTX_EVENTS[1:0]))
        for analyze in (
            nvtx_push_pop_trace,
            nvtx_push_pop_summary,
            nvtx_start_end_summary,
            nvtx_kernel_summary,
            nvtx_gpu_projection_trace,
            nvtx_gpu_projection_summary,
        )
            result = analyze(empty_source)
            @test isempty(result)
            @test Tables.schema(result).names == fieldnames(eltype(result))
        end
        @test_throws ArgumentError nvtx_gpu_projection_trace(source; group_by=:invalid)
        @test_throws ArgumentError nvtx_kernel_summary(source; name=:unknown)
        @test_throws ArgumentError nvtx_gpu_projection_trace((;
            source.NVTX_EVENTS, source.CUPTI_ACTIVITY_KIND_RUNTIME
        ))
        @test_throws ArgumentError nvtx_push_pop_trace((;
            NVTX_EVENTS=[event(59, 9, 1, "bad")]
        ))
    end
end

if isdefined(Base, :get_extension)
    using SQLite: SQLite, DBInterface
    @testset "NVTX projection from SQLite" begin
        db = SQLite.DB()
        try
            for sql in (
                "CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER, eventType INTEGER, text TEXT)",
                "INSERT INTO NVTX_EVENTS VALUES (1, 8, 16777217, 59, 'frame')",
                "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER)",
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (2, 7, 16777217, 1)",
                "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER, globalPid INTEGER, correlationId INTEGER, name TEXT)",
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (12, 32, 16777216, 1, 'transform')",
                "PRAGMA query_only = ON",
            )
                DBInterface.execute(db, sql)
            end
            @test only(nvtx_push_pop_trace(db)).operation == ":frame"
            @test only(nvtx_gpu_projection_trace(db)).start_time == 12ns
            @test only(nvtx_gpu_projection_summary(db)).total_time == 20ns
            @test only(nvtx_kernel_summary(db)).kernel == "transform"
            @test only(nvtx_gpu_projection_pace(db, "frame")).duration == 20ns
        finally
            DBInterface.close!(db)
        end
    end
end
