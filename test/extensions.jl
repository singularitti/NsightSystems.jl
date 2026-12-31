using DataFrames: DataFrame
using SQLite: SQLite, DBInterface

@testset "DataFrames extension" begin
    frame = DataFrame(; Start=["1 ms"], Duration=["3 μs"], Name=["kernel"], CorrId=[4])
    trace = load_trace(frame; pid=5)
    @test trace isa DataFrame
    @test only(trace.global_pid) == 5 << 24
    @test only(gpu_summary(trace)).total_time == 3μs
    @test only(gpu_time_utilization(trace; bins=1)).utilization == 1.0
    @test isempty(load_trace(frame[1:0, :]))
    summary = load_summary(
        DataFrame(;
            Time=["100%"],
            Total_Time=["3 μs"],
            Instances=[1],
            Avg=["3 μs"],
            Med=["3 μs"],
            Min=["3 μs"],
            Max=["3 μs"],
            StdDev=["0 ns"],
            Name=["kernel"],
        );
        category=CUDA_KERNEL,
    )
    @test summary isa DataFrame
    @test get_total_time(summary, CUDA_KERNEL) == 3μs
end

@testset "Existing SQLite export" begin
    mktempdir() do dir
        path = joinpath(dir, "capture.sqlite")
        db = SQLite.DB(path)
        try
            statements = [
                "CREATE TABLE StringIds(id INTEGER, value TEXT)",
                "INSERT INTO StringIds VALUES (1, 'foo'), (2, 'cudaLaunchKernel_v7000'), (3, 'bar')",
                "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER, globalPid INTEGER, correlationId INTEGER, shortName INTEGER, deviceId INTEGER)",
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (20, 100, 16777216, 1, 1, 0), (100, 120, 16777216, 2, 3, 0)",
                "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER)",
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (0, 10, 16777217, 1, 2)",
                "CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, text TEXT, eventType INTEGER)",
                "INSERT INTO NVTX_EVENTS VALUES (0, 30, 'step', 59), (10, NULL, 'iteration', 60)",
                "CREATE TABLE OSRT_API(start INTEGER, end INTEGER, eventClass INTEGER, nameId INTEGER)",
                "INSERT INTO OSRT_API VALUES (10, 20, 27, 1)",
                "CREATE TABLE empty_events(start INTEGER, end INTEGER)",
                "CREATE TABLE extra(name TEXT, path TEXT, cache INT, lock INT)",
                "INSERT INTO extra VALUES ('raw', NULL, 1, 2)",
            ]
            for sql in statements
                DBInterface.execute(db, sql)
            end
        finally
            DBInterface.close!(db)
        end
        original = read(path)
        tables = open_report(SQLite.tables, path)
        @test sort([table.name for table in tables]) == [
            "CUPTI_ACTIVITY_KIND_KERNEL",
            "CUPTI_ACTIVITY_KIND_RUNTIME",
            "NVTX_EVENTS",
            "OSRT_API",
            "StringIds",
            "empty_events",
            "extra",
        ]
        gpu, api = open_report(path) do source
            @test only(os_runtime_summary(source)).operation == "foo"
            @test last(nvtx_summary(source)).total_time ≈ 20ns
            @test_throws SQLite.SQLiteException DBInterface.execute(
                source, "DELETE FROM StringIds"
            )
            return gpu_trace(source), api_trace(source)
        end
        @test getproperty.(gpu, :operation) == ["foo", "bar"]
        @test length(open_report(gpu_trace, path)) == 2
        @test only(kernel_execution_trace(api, gpu)).queue_duration == 10ns
        @test first(gpu_summary(gpu)).time_fraction == 0.8
        @testset "Raw SQLite tables" begin
            report = Report(path)
            @test sort(string.(collect(propertynames(report.tables)))) ==
                sort([table.name for table in tables])
            kernels = report.tables.CUPTI_ACTIVITY_KIND_KERNEL
            @test Tables.istable(kernels)
            @test :shortName in propertynames(kernels)
            @test kernels.start == [20, 100]
            @test kernels.shortName == [1, 3]
            @test Tables.getcolumn(kernels, 1) === kernels.start
            @test Tables.columntable(kernels).start == kernels.start
            @test DataFrame(kernels).shortName == [1, 3]
            @test Tables.schema(report.tables.empty_events).names == (:start, :end)
            @test isempty(report.tables.empty_events.start)
            @test report.tables.StringIds.value[2] == "cudaLaunchKernel_v7000"
            @test only(api_trace(report)).operation == "cudaLaunchKernel"
            @test isequal(gpu_trace(report), gpu)
            @test isequal(kernel_summary(report), kernel_summary(gpu))
            @test only(kernel_execution_trace(report)).queue_duration == 10ns
            @test only(os_runtime_summary(report)).operation == "foo"
            @test last(nvtx_summary(report)).total_time ≈ 20ns

            # Reading and displaying the report must leave unrelated tables
            # unloaded. Cached tables remain available without an open handle.
            @test occursin("7 tables", repr(report))
            extra = report.tables.extra
            @test propertynames(extra) == (:name, :path, :cache, :lock)
            moved = joinpath(dir, "moved.sqlite")
            mv(path, moved)
            try
                @test kernels.start == [20, 100]
                @test_throws ArgumentError extra.name
                @test !isfile(path)
            finally
                mv(moved, path)
            end
            @test only(extra.name) == "raw"
            @test ismissing(only(extra.path))
            @test only(extra.cache) == 1
            @test only(extra.lock) == 2
        end
        @test read(path) == original
    end
end
