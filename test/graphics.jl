@testset "Direct3D PIX and Vulkan CPU markers" begin
    # Reverse row order and reuse a correlation ID on a second thread.
    markers = (;
        start=[15, 23, 10, 4, 12, 29, 40, 42],
        :end => [17, 24, 12, 5, 13, 30, 42, 43],
        textId=[missing, missing, 2, 1, 1, missing, 3, missing],
        globalTid=[1, 2, 2, 1, 1, 1, 1, 1],
        correlationId=[5, 5, 5, 5, 6, 6, 7, 7],
    )
    source = Report((;
        StringIds=[(id=1, value="draw"), (id=2, value="draw")],
        D3D11_PIX_DEBUG_API=markers,
        D3D12_PIX_DEBUG_API=markers,
        VULKAN_DEBUG_API=markers,
    ))
    for summarize in (dx11_pix_summary, dx12_pix_summary, vulkan_marker_summary)
        result = summarize(source)
        @test [(r.operation, r.name_id, r.instances, r.total_time) for r in result] == [("draw", 1, 2, 26ns), ("draw", 2, 1, 11ns)]
        @test result[1].median_time == 13ns
        @test result[1].std_dev ≈ sqrt(18) * ns
        @test result[1].time_fraction ≈ 26 / 37
    end
end

@testset "Direct3D and Vulkan GPU markers" begin
    workloads = (;
        start=[0, 12, 20, 25, 30, 35],
        :end => [12, 16, 24, 30, 30, missing],
        textId=[1, 1, missing, 2, 3, 2],
    )
    source = (;
        StringIds=[(id=1, value="draw")], DX12_WORKLOAD=workloads, VULKAN_WORKLOAD=workloads
    )
    for summarize in (dx12_gpu_marker_summary, vulkan_gpu_marker_summary)
        result = summarize(source)
        @test [(r.name_id, r.instances, r.total_time) for r in result] == [(1, 2, 16ns), (2, 1, 5ns)]
        @test result[1].operation == "draw"
        @test result[1].time_fraction ≈ 16 / 21
        @test ismissing(result[2].operation)
    end
end

@testset "OpenGL KHR CPU and GPU ranges" begin
    source = (;
        StringIds=[(id=1, value="draw"), (id=2, value="draw"), (id=3, value="7")],
        KHR_DEBUG_EVENTS=(;
            start=[1, 10, 9, 22, 30, 40],
            :end => [10, 15, missing, 25, 34, 50],
            eventClass=[62, 62, 63, 63, 63, 64],
            textId=[1, 2, 1, missing, 3, 1],
            id=[5, 6, 5, 7, 8, 9],
        ),
    )
    cpu = only(opengl_khr_range_summary(source))
    @test (cpu.operation, cpu.instances, cpu.total_time) == ("draw", 2, 14ns)
    gpu = opengl_khr_gpu_range_summary(source)
    @test [(r.operation, r.total_time) for r in gpu] == [("draw", 41ns), ("7", 4ns), (7, 3ns)]
    @test gpu[1].time_fraction ≈ 41 / 48
end

@testset "Vulkan API trace and summary" begin
    thread = (Int64(1) << 48) | (Int64(42) << 24) | 17
    source = (;
        StringIds=[(id=1, value="vkDraw_v1234"), (id=2, value="renderer")],
        ThreadNames=[(globalTid=thread, nameId=2, priority=8)],
        VULKAN_API=(;
            start=[21, 10, 50, 65],
            :end => [28, 20, 56, missing],
            eventClass=[53, 54, 53, 53],
            nameId=[1, 1, 3, 1],
            contextId=[4, 5, 6, 7],
            correlationId=[8, 9, 10, 11],
            globalTid=[thread, thread + 1, thread, thread],
        ),
    )
    trace = vulkan_api_trace(source)
    @test [r.start_time for r in trace] == [10ns, 21ns, 50ns, 65ns]
    @test trace[1].event_class == 54
    @test ismissing(trace[1].thread_name)
    @test (trace[2].pid, trace[2].tid, trace[2].thread_name, trace[2].priority) ==
        (42, 17, "renderer", 8)
    @test (trace[2].duration, trace[2].context_id, trace[2].correlation_id) == (7ns, 4, 8)
    @test trace[2].operation == "vkDraw_v1234"
    @test ismissing(trace[3].operation)
    @test ismissing(trace[4].duration)

    result = vulkan_api_summary(source)
    @test [(r.name_id, r.instances, r.total_time) for r in result] == [(1, 1, 7ns), (3, 1, 6ns)]
    @test result[1].operation == "vkDraw"
    @test result[1].time_fraction ≈ 7 / 13
    @test ismissing(result[2].operation)
end

@testset "NVVideo API timings across tables" begin
    source = (;
        StringIds=[(id=1, value="call_v12345"), (id=2, value="jpeg")],
        NVVIDEO_ENCODER_API=(; start=[1, 4], :end => [3, 9], nameId=[1, 1]),
        NVVIDEO_DECODER_API=[(; start=5, :end => 8, nameId=1)],
        NVVIDEO_JPEG_API=[(; start=7, :end => 7, nameId=2)],
    )
    result = nvvideo_api_summary(source)
    @test [(r.event_type, r.operation, r.total_time) for r in result] == [("Encoder", "call", 7ns), ("Decoder", "call", 3ns), ("JPEG", "jpeg", 0ns)]
    @test result[1].time_fraction ≈ 0.7
    @test result[1].instances == 2
    @test isempty(nvvideo_api_summary((;)))
    @test_throws ArgumentError nvvideo_api_summary((;
        NVVIDEO_JPEG_API=[(; start=8, :end => 7, nameId=1)]
    ))
end

@testset "WDDM queue occupancy and packet statistics" begin
    pid = Int64(42) << 24
    source = (;
        WDDM_QUEUE_PACKET_START_EVENTS=(;
            start=[0, 5, 40, 2],
            globalTid=[pid, pid + 1, pid + (1 << 24), pid],
            gpu=[1, 1, 1, 1],
            engineType=[1, 1, 6, 1],
            context=[9, 9, 10, 12],
            submitSequence=[1, 2, 1, 1],
        ),
        WDDM_QUEUE_PACKET_STOP_EVENTS=(;
            start=[10, 15, 48, 1], context=[9, 9, 10, 9], submitSequence=[1, 2, 1, 2]
        ),
        WDDM_DMA_PACKET_START_EVENTS=[(
            start=20, globalTid=pid, gpu=1, engineType=0, context=11, uliSubmissionId=7
        )],
        WDDM_DMA_PACKET_STOP_EVENTS=[(start=30, context=11, uliCompletionId=7)],
        TARGET_INFO_WDDM_CONTEXTS=[(context=11, friendlyName="Upload", nodeOrdinal=4)],
        WDDM_HW_QUEUE_EVENTS=[(parentDxgHwQueue=9, context=i) for i in 9:12],
    )
    result = wddm_queue_summary(source)
    @test [(r.pid, r.queue_type, r.name, r.utilization) for r in result] == [(43, 0, "Copy", 1.0), (42, 0, "3D/Comp", 0.5), (42, 1, "Upload", 1 / 3)]
    @test (result[2].instances, result[2].busy_time, result[2].duration) == (2, 15ns, 30ns)
    @test result[2].average_time == 10ns
    @test result[2].std_dev == 0ns
    @test result[2].node_ordinal == 0
    @test (result[3].queue_name, result[3].gpu_id, result[3].node_ordinal) == ("dma", 1, 4)
    @test isempty(
        wddm_queue_summary((;
            WDDM_DMA_PACKET_START_EVENTS=source.WDDM_DMA_PACKET_START_EVENTS
        )),
    )
end
