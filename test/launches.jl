using DataFrames: DataFrame

@testset "CUDA launch table interoperability" begin
    api = load_api_trace([
        (Start=10, Duration=5, Name="cudaLaunchKernel", Pid=4, Tid=7, CorrID=2),
        (Start=0, Duration=4, Name="cudaLaunchKernel", Pid=4, Tid=7, CorrID=1),
    ])
    gpu = load_trace(
        [
            (Start=11, Duration=4, Name="kernel", Device="GPU", CorrId=2),
            (Start=6, Duration=2, Name="kernel", Device="GPU", CorrId=1),
        ];
        pid=4,
    )
    launches = kernel_execution_trace(api, gpu)
    summaries = kernel_execution_summary(launches)
    expected_launches = Tables.rowtable(launches)
    expected_summaries = Tables.rowtable(summaries)
    @test isequal(getproperty.(launches, :queue_duration), [2ns, missing])
    @test only(summaries).queue_time.count == 1

    representations = (
        "native rows" => identity,
        "named tuple rows" => Tables.rowtable,
        "named tuple columns" => Tables.columntable,
        "dictionary rows" => Tables.dictrowtable,
        "DataFrame" => DataFrame,
    )

    @testset "$name" for (name, as_table) in representations
        @test isequal(
            Tables.rowtable(kernel_execution_trace(as_table(api), gpu)), expected_launches
        )
        @test isequal(
            Tables.rowtable(kernel_execution_trace(api, as_table(gpu))), expected_launches
        )
        @test isequal(
            Tables.rowtable(kernel_execution_trace(as_table(api), as_table(gpu))),
            expected_launches,
        )
        @test isequal(
            Tables.rowtable(kernel_execution_summary(as_table(launches))),
            expected_summaries,
        )
        @test only(api_summary(as_table(api))).instances == 2
        @test only(gpu_summary(as_table(gpu))).instances == 2
        @test only(gpu_time_utilization(as_table(gpu); bins=1)).busy_time ≈ 6ns
        @test only(gpu_gaps(as_table(gpu); threshold=0ns)).duration ≈ 3ns

        empty_launches = kernel_execution_trace(as_table(api[1:0]), as_table(gpu[1:0]))
        empty_summaries = kernel_execution_summary(as_table(empty_launches))
        @test isempty(empty_launches)
        @test isempty(empty_summaries)
        @test Tables.schema(empty_launches) == Tables.schema(launches)
        @test Tables.schema(empty_summaries) == Tables.schema(summaries)
    end
end
