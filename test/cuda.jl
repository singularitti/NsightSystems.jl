@testset "Formatted trace and summary tables" begin
    trace = load_trace((;
        Symbol("Start (ms)") => [1.5, 2.0, 3.0],
        Symbol("Duration (us)") => [1, 3, 2],
        Symbol("Reg/Trd") => ["32", "16", "-"],
        Name=["vector<int, 4>", "vector<int, 4>", "[CUDA memset]"],
        Symbol("Bytes (KiB)") => [missing, missing, 8],
        CorrId=["7", "8", "9"],
        GrdX=[1, 2, missing],
    ))
    @test Tables.istable(trace)
    @test Tables.schema(trace).names == fieldnames(TraceEvent)
    @test trace[1].start_time == 1.5ms
    @test end_time(trace[2]) == 2003μs
    @test trace[1].registers_per_thread == 32
    @test ismissing(trace[3].registers_per_thread)
    @test ismissing(trace[1].global_pid)
    @test ismissing(trace[1].green_context)
    @test trace[3].bytes == "8 KiB"
    @test only(memory_size_summary(trace)).total_bytes == 8192
    @test length(kernel_grid_block_summary(trace)) == 2
    @test getproperty.(kernel_histogram(trace), :duration) ≈ [1μs, 3μs]

    summary = gpu_summary(trace)
    @test length(summary) == 2
    @test summary[1].operation == "vector<int, 4>"
    @test summary[1].instances == 2
    @test summary[1].time_fraction ≈ 2 / 3
    @test summary[1].average_time == 2μs
    @test summary[1].median_time == 2μs
    @test summary[1].min_time == 1μs
    @test summary[1].max_time == 3μs
    @test summary[1].std_dev ≈ sqrt(2) * μs
    @test summary[2].category == MEMORY_OPER
    @test summary[2].std_dev == 0ns
    @test only(kernel_summary(trace)).time_fraction == 1.0
    @test only(memory_time_summary(trace)).time_fraction == 1.0
    @test all(is_time_consistent, summary)
    @test all(check_total_time, summary)
    @test get_total_time(summary, CUDA_KERNEL) == 4μs
    @test get_total_time(summary, (CUDA_KERNEL, MEMORY_OPER)) == 6μs
    @test get_total_time(summary, CUDA_API) == 0ns
    @test get_total_time(Summary[], CUDA_KERNEL) == 0ns
    @test isempty(gpu_summary(TraceEvent[]))
    @test isempty(memory_size_summary(TraceEvent[]))
    @test isempty(kernel_grid_block_summary(TraceEvent[]))
    @test isempty(kernel_histogram(TraceEvent[]))
    @test isempty(kernel_duration_summary(TraceEvent[]))
    distribution = only(kernel_duration_summary(trace))
    @test distribution.count == 2
    @test distribution.median == 2000ns
    @test distribution.p95 ≈ 2900ns
    @test distribution.p95_over_median ≈ 1.45
    @test distribution.maximum == 3000ns

    formatted = load_summary([(
        Operation="example",
        Max="4 μs",
        Min="1us",
        Total_Time="5 µs",
        Avg="2.5 us",
        Med="2500 ns",
        Instances="2",
        Time="80.5%",
        StdDev="2.12 us",
        Category="CUDA_KERNEL",
    )])
    @test only(formatted).time_fraction ≈ 0.805
    @test only(formatted).std_dev ≈ 2120ns
    @test check_total_time(only(formatted))

    # Column order and unit need not match across fields.
    numeric = load_summary(
        (;
            Name=["example"],
            Symbol("Num Calls") => [2],
            Symbol("Time (%)") => [50],
            Symbol("Total Time (ms)") => [0.005],
            Symbol("Max (ns)") => [4000],
            Symbol("Min (ns)") => [1000],
            Symbol("Med (μs)") => [2.5],
            Symbol("Avg (us)") => [2.5],
            Symbol("StdDev (ns)") => [2120.0],
        );
        category=CUDA_API,
    )
    @test only(numeric).time_fraction == 0.5
    @test only(numeric).total_time ≈ 5μs
    @test only(numeric).category == CUDA_API
    @test only(numeric).average_time ≈ 2.5μs
    normalized = load_trace([(Start_ms_=0.5, Duration_ns_=50, Reg_Trd=42, Name="k")])
    @test only(normalized).start_time == 0.5ms
    @test only(normalized).registers_per_thread == 42
    zero = only(gpu_summary(load_trace([(Start=0, Duration=0, Name="k")])))
    @test zero.time_fraction == 0
    @test check_total_time(zero)
    @test_throws ArgumentError load_trace([(Start=1, Duration=-1, Name="k")])
    @test_throws ArgumentError load_trace([(Start="1 fortnight", Duration=1, Name="k")])
    @test_throws ArgumentError load_trace([(Start=1, Name="k")])
    @test_throws ArgumentError load_summary([(
        Time=1, Category="CUDA_KERNEL", Operation="k"
    )])
end

@testset "Formatted time and byte units" begin
    for unit in ("us", "μs", "µs")
        trace = load_trace([(Start="1 s", Duration="2 $unit", Name="kernel")])
        @test only(trace).start_time == 1000ms
        @test only(trace).duration == 2000ns
    end

    function memory_size(bytes)
        trace = load_trace([(Start=0, Duration=1, Name="copy", Bytes=bytes)])
        return only(memory_size_summary(trace)).total_bytes
    end
    @test memory_size(2) == memory_size("2 B") == 2
    @test memory_size("2 kB") == memory_size("2 KB") == 2000
    @test memory_size("2 MB") == 2_000_000
    @test memory_size("2 MiB") == 2_097_152
    @test_throws ArgumentError memory_size("2 bits")
end

@testset "CUPTI tables and process-aware launch correlation" begin
    pid = Int64(42) << 24
    other = pid | (Int64(1) << 48)
    function activity(a, b, corr; process=pid)
        return (;
            start=a,
            :end => b,
            correlationId=corr,
            globalPid=process,
            deviceId=0,
            streamId=3,
        )
    end

    function kernel(a, b, corr; process=pid)
        return (;
            activity(a, b, corr; process)...,
            shortName=1,
            demangledName=2,
            gridX=1,
            blockX=32,
            greenContextId=0,
        )
    end

    function runtime(a, b, corr; process=pid)
        return (;
            start=a,
            :end => b,
            correlationId=corr,
            nameId=3,
            globalTid=process + 7,
            returnValue=0,
        )
    end
    source = (;
        StringIds=[
            (id=1, value="vec"),
            (id=2, value="vec<int>"),
            (id=3, value="cudaLaunchKernel_v7000"),
            (id=4, value="main"),
        ],
        ThreadNames=[(globalTid=pid + 7, priority=4, nameId=4)],
        TARGET_INFO_GPU=[(id=0, name="GPU")],
        ENUM_CUDA_MEMCPY_OPER=[(id=1, label="HtoD")],
        ENUM_CUDA_MEM_KIND=[(id=1, label="Pinned"), (id=2, label="Device")],
        CUPTI_ACTIVITY_KIND_KERNEL=[
            kernel(120, 180, 8),
            kernel(30, 60, 7),
            kernel(10, 20, 7; process=other),
            kernel(220, 225, 9),
            kernel(400, 400, 11),
        ],
        CUPTI_ACTIVITY_KIND_RUNTIME=[
            runtime(100, 120, 8),
            runtime(0, 20, 7),
            runtime(0, 15, 7; process=other),
            runtime(200, 230, 9),
        ],
        CUPTI_ACTIVITY_KIND_MEMCPY=[
            (; activity(0, 100, 7)..., bytes=300, copyKind=1, srcKind=1, dstKind=2),
            (; activity(100, 200, 8)..., bytes=100, copyKind=1, srcKind=1, dstKind=2),
        ],
        CUPTI_ACTIVITY_KIND_MEMSET=[(; activity(80, 80, 1)..., bytes=20, memKind=2)],
    )
    gpu = gpu_trace(source)
    @test length(gpu) == 8
    @test issorted(getproperty.(gpu, :start_time))
    @test first(gpu).operation == "[CUDA memcpy HtoD]"
    @test first(gpu).throughput == "3.0e9 B/s"
    @test first(gpu).source_memory_kind == "Pinned"
    @test first(gpu).destination_memory_kind == "Device"
    @test gpu[2].operation == "vec<int>"
    @test gpu[2].device == "GPU (0)"
    @test ismissing(gpu[2].green_context)
    @test ismissing(gpu[4].throughput)
    @test gpu_trace(source; name=:base)[2].operation == "vec"
    @test gpu_trace(source; name=:mangled)[2].operation == "vec<int>"
    @test length(kernel_histogram(gpu)) == 4
    @test only(kernel_summary(gpu)).instances == 5
    @test first(memory_size_summary(gpu)).total_bytes == 400
    @test first(memory_size_summary(gpu)).median_bytes == 200
    @test only(kernel_grid_block_summary(gpu)).block[1] == 32
    api = api_trace(source)
    @test api[1].pid == 42
    @test api[1].tid == 7
    @test api[1].operation == "cudaLaunchKernel"
    @test api[1].thread_name == "main"
    @test api[1].priority == 4
    @test only(api_summary(api)).total_time ≈ 85ns
    combined = api_gpu_summary(api, gpu)
    @test length(combined) == 4
    @test sum(r.time_fraction for r in combined) ≈ 1.0
    @test get_total_time(combined, CUDA_API) ≈ 85ns
    launches = kernel_execution_trace(api, gpu)
    @test length(launches) == 4
    @test launches[1].global_pid == other
    @test ismissing(launches[1].queue_duration)
    @test launches[2].queue_duration == 10ns
    @test launches[3].queue_duration == 0ns
    @test ismissing(launches[4].queue_start)
    @test launches[4].total_duration == 30ns
    stats = kernel_execution_summary(launches)
    @test length(stats) == 2
    @test stats[1].total_time.count == 3
    @test stats[1].queue_time.count == 2
    @test stats[1].queue_time.average == 5ns
    @test ismissing(stats[2].queue_time.average)

    @testset "Raw tables and report analyses" begin
        report = Report(source)
        @test report.tables === source
        @test length(kernel_histogram(report; include_zero=true)) == 5
        @test only(kernel_duration_summary(report)).count == 5
        @test ismissing(only(kernel_duration_summary(gpu[end:end])).p95_over_median)
        @test report.tables.CUPTI_ACTIVITY_KIND_KERNEL === source.CUPTI_ACTIVITY_KIND_KERNEL
        @test first(report.tables.CUPTI_ACTIVITY_KIND_KERNEL).shortName == 1
        @test !applicable(getindex, report, :CUPTI_ACTIVITY_KIND_KERNEL)
        @test !hasproperty(report, :gpu_trace)
        @test gpu_trace(report; name=:base)[2].operation == "vec"
        @test isequal(gpu_trace(report), gpu)
        @test isequal(api_trace(report), api)
        for analyze in (
            gpu_summary,
            kernel_summary,
            kernel_grid_block_summary,
            kernel_histogram,
            memory_time_summary,
            memory_size_summary,
        )
            @test isequal(analyze(report), analyze(gpu))
        end
        @test isequal(api_summary(report), api_summary(api))
        @test isequal(api_gpu_summary(report), combined)
        @test isequal(kernel_execution_trace(report), launches)
        @test isequal(kernel_execution_summary(report), stats)
        @test isequal(
            gpu_time_utilization(report; bins=4), gpu_time_utilization(gpu; bins=4)
        )
        @test isequal(gpu_gaps(report; threshold=1ns), gpu_gaps(gpu; threshold=1ns))
        @test_throws ArgumentError gpu_trace(Report((;)))
        @test_throws ArgumentError api_summary(Report((;)))
        @test_throws ArgumentError Report("capture.nsys-rep")
        @test_throws ArgumentError Report("capture.qdrep")
    end

    formatted = load_api_trace([(
        Start=0, Duration=5, CorrID=7, Pid=42, Tid=7, Name="call"
    )])
    single = [(Name="one", CorrId=7, Start=6, Duration=50)]
    @test only(kernel_execution_trace(formatted, load_trace(single; pid=42))).queue_duration ==
        1ns
    @test_throws ArgumentError kernel_execution_trace(formatted, load_trace(single))
    @test_throws ArgumentError gpu_trace(source; name=:unknown)
    @test_throws ArgumentError gpu_trace((;))
    @test_throws ArgumentError api_trace((;))
    @test_throws ArgumentError open_report(gpu_trace, "capture.nsys-rep")
    @test_throws ArgumentError open_report(gpu_trace, "absent.sqlite")
    @test_throws ArgumentError open_report(gpu_trace, @__FILE__)
end

@testset "API identity and typed export IDs" begin
    source = Dict(
        "StringIds" => [(id="1", value="cudaFoo_v1234"), (id="2", value="cudaFoo_v1235")],
        "CUPTI_ACTIVITY_KIND_RUNTIME" => [
            (; start="1", :end => "4", nameId="1"),
            (; start="6", :end => "7", nameId="2"),
        ],
        "CUPTI_ACTIVITY_KIND_KERNEL" => [(; start="1", :end => "3", shortName="2")],
    )
    api = api_trace(source)
    @test ismissing(first(api).pid)
    @test getproperty.(api_summary(api), :operation) == ["cudaFoo", "cudaFoo"]
    @test only(api_gpu_summary(api, TraceEvent[])).instances == 2
    @test only(gpu_trace(source)).operation == "cudaFoo_v1235"
    formatted = load_api_trace((;
        Symbol("Start (us)") => [0.0],
        Symbol("Duration (ns)") => [1000],
        Name=["cudaFoo"],
        CorrID=[1],
        Pid=[2],
        Tid=[3],
        Symbol("T-Pri") => [4],
        Symbol("Thread Name") => ["runtime"],
    ))
    @test only(formatted).thread_name == "runtime"
    @test only(formatted).priority == 4
    @test only(formatted).duration == 1000ns
end

@testset "Tabular schemas survive empty results" begin
    gpu = TraceEvent[]
    api = ApiEvent[]
    launches = kernel_execution_trace(api, gpu)
    for result in (
        gpu,
        api,
        launches,
        kernel_execution_summary(launches),
        gpu_summary(gpu),
        kernel_grid_block_summary(gpu),
        memory_size_summary(gpu),
        kernel_histogram(gpu),
        gpu_time_utilization(gpu),
        gpu_gaps(gpu),
        nvtx_summary((NVTX_EVENTS=NamedTuple[],)),
        os_runtime_summary((OSRT_API=NamedTuple[],)),
        mpi_event_trace((;)),
        mpi_event_summary((;)),
        mpi_message_size_summary((;)),
    )
        @test Tables.istable(result)
        @test Tables.schema(result) !== nothing
    end
end
