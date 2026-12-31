@testset "Sampled GPU metrics" begin
    label(type, id, name) = (typeId=type, metricId=id, metricName=name)

    sample(time, type, id, value) =
        (timestamp=time, rawTimestamp=time + 100, typeId=type, metricId=id, value=value)
    tables = (;
        TARGET_INFO_GPU_METRICS=[
            label(512, 1, "SMs Active [Throughput %]"),
            label(512, 2, "Tensor Active / FP16 Active"),
            label(512, 3, "DRAM Read Bandwidth [Throughput %]"),
            label(512, 4, "Clock [MHz]"),
            label(512, 5, "GPU Active [Throughput %]"),
            label(513, 1, "SM Issue"),
            label(513, 2, "DRAM Write Bandwidth"),
            label(513, 3, "SM Active"),
        ],
        GPU_METRICS=[
            sample(30, 512, 1, 100),
            sample(0, 512, 1, 0),
            sample(5, 512, 1, 20),
            sample(10, 512, 1, 40),
            sample(10, 512, 2, 8.5),
            sample(5, 512, 3, 9),
            sample(20, 512, 4, 1200),
            sample(5, 512, 5, 94),
            sample(20, 513, 1, 0),
            sample(15, 513, 2, 52),
            sample(20, 513, 3, 75),
            sample(10, 513, 4, 123),
            sample(10, 512, 1, missing),
            sample(10, 512, 1, NaN),
        ],
    )
    report = Report(tables)
    samples = gpu_metrics(report)
    @test length(samples) == 11
    @test issorted(getproperty.(samples, :timestamp))
    @test first(samples).timestamp == 0ns
    @test first(samples).metric == "SMs Active [Throughput %]"
    @test last(samples).timestamp == 30ns
    @test last(samples).gpu_id == 0
    @test Tables.schema(samples).names == (:timestamp, :gpu_id, :metric, :value)

    bins = gpu_utilization(samples; bins=3)
    @test isequal(bins, gpu_utilization(report; bins=3, window=(0ns, 0.03μs)))
    @test getproperty.(bins, :gpu_id) == [0, 0, 0, 1, 1, 1]
    @test getproperty.(bins, :start_time) == repeat([0ns, 10ns, 20ns], 2)
    @test all(row -> row.duration == 10ns, bins)
    @test bins[1].gpu_active == 94
    @test ismissing(bins[2].gpu_active)
    @test bins[1].sm_active == 20
    @test bins[1].tensor_active == 8.5
    @test bins[1].dram_read == 9
    @test ismissing(bins[2].sm_active)
    @test bins[3].sm_active == 100
    @test ismissing(bins[4].sm_issue)
    @test bins[5].sm_issue == 0
    @test bins[5].sm_active == 75
    @test bins[5].dram_write == 52
    @test ismissing(bins[6].dram_write)
    clipped = gpu_utilization(tables; bins=1, window=(5ns, 10ns))
    @test clipped[1].sm_active == 30
    @test ismissing(clipped[2].sm_active)

    stats = gpu_metric_summary(report)
    @test length(stats) == 8
    clock = only(filter(row -> row.metric == "Clock [MHz]", stats))
    @test clock.gpu_id == 0
    @test clock.mean == 1200
    @test clock.std_dev == 0
    active = only(filter(row -> row.metric == first(samples).metric, stats))
    @test active.count == 4
    @test active.mean == 40
    @test active.std_dev ≈ sqrt(5600 / 3)
    @test active.minimum == 0
    @test (active.q1, active.median, active.q3) == (15, 30, 55)
    @test active.maximum == 100
    @test active.sum == 160
    @test only(gpu_metric_summary(samples; window=(21ns, 30ns))).mean == 100

    empty_report = Report((;))
    for f in (gpu_metrics, gpu_utilization, gpu_metric_summary)
        @test isempty(f(empty_report))
        @test Tables.schema(f(empty_report)).names == Tables.schema(f(report)).names
    end
    @test_throws ArgumentError gpu_utilization(report; bins=0)
    @test_throws ArgumentError gpu_utilization(report; window=(1ns, 1ns))
    @test_throws ArgumentError gpu_metric_summary(report; window=(1, 2))
end

@testset "Legacy GPU metric samples" begin
    generic = (;
        GENERIC_EVENT_SOURCES=[
            (sourceId=1, data="""{"Name":"GpuMetrics"}"""),
            (sourceId=2, data="""{"Name":"Other"}"""),
        ],
        GENERIC_EVENT_TYPES=[
            (sourceId=1, typeId=258, data="""{"Fields":[{"Name":"SM Active"}]}"""),
            (sourceId=2, typeId=259, data="""{"Fields":[{"Name":"SM Active"}]}"""),
        ],
        GENERIC_EVENTS=[
            (typeId=258, rawTimestamp=10, data="""{"SM Active":"20.5","id":5}"""),
            (typeId=258, rawTimestamp=15, data="""{"SM Active":null}"""),
            (typeId=259, rawTimestamp=10, data="""{"SM Active":76}"""),
        ],
    )
    sample = only(gpu_metrics(generic))
    @test sample.gpu_id == 2
    @test sample.metric == "SM Active"
    @test sample.timestamp == 10ns
    @test sample.value == 20.5
    @test only(gpu_utilization(generic; bins=1, window=(0ns, 10ns))).sm_active == 20.5

    direct = [(timestamp=1, gpuId=6, metricName="SM Issue", value=15)]
    resolved = only(gpu_metrics((; generic..., GPU_METRICS=direct)))
    @test resolved.gpu_id == 6
    @test resolved.metric == "SM Issue"
    @test resolved.value == 15
end

@testset "GPU-specific counter labels" begin
    metadata(gpu, name) = (gpuId=gpu, typeId=256, metricId=1, metricName=name)

    point(gpu) = (gpuId=gpu, typeId=256, metricId=1, timestamp=gpu, value=10)
    source = (;
        TARGET_INFO_GPU_METRICS=[
            metadata(1, "SM Active"), metadata(2, "SM Issue"), metadata(missing, "Clock")
        ],
        GPU_METRICS=point.(1:3),
    )
    @test [s.metric for s in gpu_metrics(source)] == ["SM Active", "SM Issue", "Clock"]
    scoped = (; source..., TARGET_INFO_GPU_METRICS=source.TARGET_INFO_GPU_METRICS[1:2])
    @test [s.gpu_id for s in gpu_metrics(scoped)] == [1, 2]
end

@testset "GPU samples by kernel and projected NVTX range" begin
    pid = Int64(7) << 24
    thread = pid + 1
    point(gpu, time, value) =
        (gpuId=gpu, timestamp=time, metricName="SM Active", value=value)

    kernel(device, id, start, stop, name) = (;
        start,
        :end => stop,
        deviceId=device,
        globalPid=pid,
        correlationId=id,
        shortName=name,
        demangledName="full name",
    )

    call(id, start) = (; globalTid=thread, correlationId=id, start, :end => start + 1)

    nvtx(start, stop) = (; start, :end => stop, globalTid=thread, text="step", eventType=59)
    tables = (;
        GPU_METRICS=[
            point(1, 9, 90),
            point(1, 10, 1),
            point(1, 12, 2),
            point(1, 15, 3),
            point(1, 20, 4),
            point(1, 25, 5),
            point(1, 30, 6),
            point(0, 10, 50),
            point(0, 11, 60),
            point(0, 12, 70),
            point(2, 10, 80),
        ],
        TARGET_INFO_CUDA_DEVICE=[
            (pid=7, cudaId=0, gpuId=1),
            (pid=7, cudaId=0, gpuId=1),
            (pid=7, cudaId=1, gpuId=0),
            (pid=9, cudaId=0, gpuId=2),
        ],
        StringIds=[(id=1, value="work"), (id=2, value="work_more")],
        CUPTI_ACTIVITY_KIND_KERNEL=[
            kernel(0, 1, 10, 15, 1),
            kernel(0, 2, 20, 30, 1),
            kernel(1, 3, 10, 12, 1),
            kernel(0, 4, 12, 25, 2),
            kernel(0, 5, 12, 15, 1),
        ],
        NVTX_EVENTS=[nvtx(0, 4), nvtx(5, 8)],
        CUPTI_ACTIVITY_KIND_RUNTIME=[call(1, 0), call(2, 2), call(3, 3), call(1, 6)],
    )
    report = Report(tables)
    by_kernel = gpu_metric_summary(report; per_kernel=true)
    @test length(by_kernel) == 3
    @test [r.gpu_id for r in by_kernel] == [0, 1, 1]
    @test [r.operation for r in by_kernel] == ["work", "work", "work_more"]
    @test [r.count for r in by_kernel] == [2, 5, 3]
    @test [r.sum for r in by_kernel] == [110, 14, 9]
    @test by_kernel[2].median == 2
    @test by_kernel[2].std_dev ≈ sqrt(2.7)
    @test gpu_metric_summary(report; per_kernel=true, longest_n=1) == by_kernel[1:2]
    @test gpu_metric_summary(report; per_kernel=true, match_ranges="work") == by_kernel[1:2]
    @test gpu_metric_summary(report; per_kernel=true, match_ranges=r"WORK|WORK_MORE"i) ==
        by_kernel
    clipped = only(
        gpu_metric_summary(
            tables; per_kernel=true, match_ranges=[r"work_.*"], window=(15ns, 20ns)
        ),
    )
    @test clipped.count == 2
    @test clipped.sum == 7

    # The first projection spans the gap at 15 ns. A second instance of the
    # same label matches 10 and 12 ns again on GPU 1.
    projected = gpu_metric_summary(report; per_projected_nvtx=true, longest_n=nothing)
    @test [r.operation for r in projected] == ["step", "step"]
    @test [r.gpu_id for r in projected] == [0, 1]
    @test [r.count for r in projected] == [2, 7]
    @test [r.sum for r in projected] == [110, 18]
    @test isempty(gpu_metric_summary(report; per_kernel=true, window=(30ns, 31ns)))
    @test_throws ArgumentError gpu_metric_summary(report; per_kernel=true, longest_n=0)
    @test_throws ArgumentError gpu_metric_summary(
        report; per_kernel=true, per_projected_nvtx=true
    )
    @test_throws ArgumentError gpu_metric_summary(gpu_metrics(report); per_kernel=true)
    @test_throws ArgumentError gpu_metric_summary(report; match_ranges="step")
end
