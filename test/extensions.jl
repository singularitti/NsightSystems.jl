using DataFrames: DataFrame
using SQLite: SQLite, DBInterface

@testset "DataFrames extension" begin
    frame = DataFrame(; Start=["1 ms"], Duration=["3 μs"], Name=["kernel"], CorrId=[4])
    trace = load_trace(frame; pid=5)
    @test trace isa DataFrame
    @test only(trace.global_pid) == 5 << 24
    @test only(cuda_gpu_sum(trace)).total_time == 3μs
    @test only(cuda_gpu_time_util_map(trace; bins=1)).utilization == 1.0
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
            ]
            for sql in statements
                DBInterface.execute(db, sql)
            end
        finally
            DBInterface.close!(db)
        end
        original = read(path)
        gpu, api = open_report(path) do source
            @test only(osrt_sum(source)).operation == "foo"
            @test last(nvtx_sum(source)).total_time ≈ 20ns
            @test_throws SQLite.SQLiteException DBInterface.execute(
                source, "DELETE FROM StringIds"
            )
            return cuda_gpu_trace(source), cuda_api_trace(source)
        end
        @test getproperty.(gpu, :operation) == ["foo", "bar"]
        @test length(open_report(cuda_gpu_trace, path)) == 2
        @test only(cuda_kern_exec_trace(api, gpu)).queue_duration == 10ns
        @test first(cuda_gpu_sum(gpu)).time_fraction == 0.8
        @test read(path) == original
    end
end
