@testset "CPU frame sources" begin
    thread = (2 << 24) + 3
    event(t, id=1, tid=thread) = (; start=t - 1, var"end"=t, globalTid=tid, nameId=id)
    strings = [
        (; id=i, value=s) for (i, s) in enumerate([
            "vkQueuePresentKHR",
            "IDXGISwapChain1::Present1",
            "Present",
            "Microsoft-Windows-DXGI",
        ])
    ]
    source = (;
        StringIds=strings,
        VULKAN_API=[event(12), event(0)],
        DXGI_API=[event(9, 2), event(2, 2)],
    )
    @test only(cpu_frames(source)).source == :vulkan
    dx = merge(source, (; DX12_WORKLOAD=[(; globalTid=thread)]))
    f = only(cpu_frames(dx))
    @test (f.source, f.start_time, f.end_time) == (:dxgi, 3ns, 9ns)
    nvtx(t, domain, text) = (; start=t, domainId=domain, globalTid=thread, text)
    mixed = merge(
        dx,
        (;
            NVTX_EVENTS=[
                nvtx(0, 1, "Application Present Request"),
                nvtx(4, 1, "a"),
                nvtx(8, 1, "b"),
                nvtx(0, 2, "Present - frame"),
                nvtx(12, 2, "Present - frame"),
            ]
        ),
    )
    fs = cpu_frames(mixed)
    @test getproperty.(fs, :source) == [:reflex, :application, :reflex]
    @test getproperty.(fs, :start_time) == [0ns, 4ns, 8ns]
    @test getproperty.(fs, :end_time) == [3ns, 7ns, 11ns]
    etw = (;
        StringIds=strings,
        GENERIC_EVENT_TYPES=[(;
            typeId=9, etwProviderNameId=4, etwTaskNameId=3, etwEventId=43
        )],
        ETW_EVENTS=[(; typeId=9, timestamp=t, globalTid=thread) for t in (3, 3, 15)],
    )
    @test only(cpu_frames(etw)).source == :dxgi_stop
    other = merge(
        source,
        (;
            VULKAN_API=[
                source.VULKAN_API;
                event(0, 1, thread + (1 << 48));
                event(12, 1, thread + (1 << 48))
            ]
        ),
    )
    @test length(cpu_frames(other)) == 2
    @test_throws ArgumentError gfx_frame_analysis(other; frame=1)
    @test Tables.schema(cpu_frames((;))).names[1] == :global_pid
end

@testset "Graphics API windows and session chains" begin
    tid = (5 << 24) + 1
    call(a, b, id=1, thread=tid, c=53) =
        (; start=a, var"end"=b, nameId=id, globalTid=thread, eventClass=c)
    source = (;
        StringIds=[(; id=1, value="vkDraw"), (; id=2, value="vkQueuePresentKHR")],
        VULKAN_API=[
            call(0, 10),
            call(5, 7),
            call(8, 20),
            call(23, 27),
            call(0, 4, 2),
            call(12, 14, 2),
            call(0, 30, 1, tid, 54),
            call(12, 11),
            call(0, 3, 3, missing),
        ],
        VULKAN_WORKLOAD=[call(0, 20, 4)],
    )
    r = gfx_api_analysis(source; frame=1, operation="draw", gap_threshold=1ns)
    row = only(r.api_summary)
    @test (row.instances, row.total_time, row.in_frame_time) == (3, 24ns, 13ns)
    @test row.frame_fraction ≈ 13 / 9
    @test only(r.api_distribution).instances == 4
    @test only(r.workload_summary).operation == "nameId=4"
    @test getproperty.(r.calls, :chain_id) == [1, 2, 2, 3]
    t = only(r.timeline)
    @test t.covered_time == 24ns
    @test t.longest_run == 2
    @test t.min_gap == -5ns
    @test length(gfx_api_analysis(source).api_summary) == 3
    @test_throws ArgumentError gfx_api_analysis(source; operation="vk")
    @test_throws ArgumentError gfx_api_analysis(source; gap_threshold=-1ns)
end

@testset "Frame pacing, scheduling and CPU samples" begin
    tid = (3 << 24) + 12
    frames(times) =
        [(; globalTid=tid, nameId=1, var"end"=t) for t in cumsum([0; times .+ 1])]
    source = (;
        StringIds=[(; id=1, value="SwapBuffers"), (; id=2, value="draw")],
        OPENGL_API=frames([10, 10, 10, 20, 20, 20, 10]),
        SCHED_EVENTS=[
            (; globalTid=tid, cpu=1, start=t, isSchedIn=s) for (s, t) in [(1, 32), (0, 45)]
        ],
        COMPOSITE_EVENTS=[(; id=i, globalTid=tid, start=40, cpuCycles=i) for i in (0, 1)],
        SAMPLING_CALLCHAINS=[
            (; id=i, stackDepth=d, symbol=2) for i in (0, 1) for d in (0, 1)
        ],
    )
    report = gfx_frame_analysis(source; frame=4, baseline=:previous)
    @test only(report.summary).median_time == 10ns
    @test only(report.episodes).slow_count == 3
    @test only(report.baseline_frame).frame_id == 3
    @test only(report.symbols).samples == 1
    @test only(report.symbols).operation == "draw"
    hot = gfx_hotspot(source; limit=1)
    @test only(hot.frames).frame_id == 4
    @test only(hot.threads).on_cpu == 11ns
    @test only(hot.symbols).operation == "draw"
    alternating = merge(source, (; OPENGL_API=frames([10, 30, 10, 30] .* 1_000_000)))
    stats = only(gfx_frame_analysis(alternating).summary)
    @test stats.oscillating && stats.even_odd_difference
    @test isempty(gfx_hotspot((;)).frames)
end

@testset "GPU hotspot regions" begin
    sample(t, value, gpuId=0, metricName="GR Active") =
        (; timestamp=t, value, gpuId, metricName)

    read_request(t, v) = sample(t, v, 0, "PCIe Read Requests to BAR1 [Requests]")
    source = (;
        GPU_METRICS=[
            sample(0, 0),
            sample(10, 0),
            sample(12, 50),
            sample(13, 0),
            sample(50, 0),
            sample(14, 0, 1),
            read_request(10, 4),
            read_request(20, 0),
            read_request(30, 2),
            read_request(40, 3),
        ],
        COMPOSITE_EVENTS=[
            (; id=i, globalTid=(i << 24) + 1, start=33, cpuCycles=1) for i in (1, 2)
        ],
    )
    @test_throws ArgumentError gfx_hotspot(source; selection=:gr_idle)
    idle = gfx_hotspot(source; selection=:gr_idle, limit=1, pid=2, gpu_id=0)
    @test only(idle.frames).duration == 37ns
    @test only(idle.baseline_frames).duration == 10ns
    @test only(idle.threads).global_pid == 2 << 24
    @test only(idle.threads).frame_id == 2
    reads = gfx_hotspot(source; selection=:bar1_reads, limit=1)
    @test only(reads.frames).total_value == 5
    @test only(reads.frames).start_time == 30ns
    @test length(reads.threads) == 2
    @test isempty(gfx_hotspot(source; selection=:bar1_writes).frames)
    periodic = (;
        StringIds=[(; id=1, value="SwapBuffers")],
        OPENGL_API=[(; globalTid=16777217, nameId=1, var"end"=t) for t in 0:10:80],
    )
    @test getproperty.(
        gfx_hotspot(periodic; selection=:periodic, limit=2).frames, :frame_id
    ) == [3, 7]
end

@testset "Incomplete frame scheduling pairs" begin
    tid = (8 << 24) + 2
    trace = (;
        StringIds=[(; id=1, value="vkQueuePresent")],
        VULKAN_API=[(; globalTid=tid, nameId=1, var"end"=t) for t in (0, 100)],
        SCHED_EVENTS=[
            (; globalTid=tid, start=t, cpu=c, isSchedIn=s) for
            (t, c, s) in [(5, 0, 1), (10, 1, 1), (20, 1, 0), (30, 0, 0)]
        ],
    )
    @test only(gfx_hotspot(trace).threads).on_cpu == 10ns
end
