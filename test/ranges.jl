@testset "NVTX and OS runtime summaries" begin
    pid1 = Int64(1) << 24
    pid2 = Int64(2) << 24
    nvtx_event(event_type, start, stop, thread; domain=0, text=missing, text_id=missing) =
        (;
            eventType=event_type,
            start,
            :end => stop,
            globalTid=thread,
            domainId=domain,
            text,
            textId=text_id,
        )
    source = (;
        StringIds=[(id=1, value="training"), (id=2, value="step")],
        NVTX_EVENTS=[
            nvtx_event(59, 10, 40, pid1 + 3; domain=8, text_id=2),
            nvtx_event(70, 20, 25, pid1 + 3; domain=8, text_id=2),
            nvtx_event(60, 30, missing, pid1 + 4; domain=8, text_id=2),
            nvtx_event(71, 35, 40, pid2 + 2; domain=8, text="step"),
            nvtx_event(75, 0, missing, pid1 + 1; domain=8, text_id=1),
            nvtx_event(75, 1, missing, pid1 + 5; domain=8, text="duplicate"),
            nvtx_event(75, 0, missing, pid2 + 1; domain=8, text="evaluation"),
            nvtx_event(59, 2, 7, pid1 + 3; text="work"),
            nvtx_event(34, 50, missing, pid1 + 3; text="marker"),
        ],
    )
    ranges = nvtx_summary(source)
    @test [(r.operation, r.style, r.instances) for r in ranges] == [
        ("training:step", "PushPop", 2),
        ("training:step", "StartEnd", 1),
        (":work", "PushPop", 1),
        ("evaluation:step", "StartEnd", 1),
    ]
    @test [r.total_time for r in ranges] ≈ [35ns, 20ns, 5ns, 5ns]
    @test ranges[1].time_fraction ≈ 35 / 65
    @test ranges[1].median_time ≈ 17.5ns
    inline = nvtx_summary((; NVTX_EVENTS=[nvtx_event(60, 0, 5, pid1; text="inline")]))
    @test only(inline).operation == ":inline"
    open_only = nvtx_summary((;
        NVTX_EVENTS=[
            nvtx_event(60, 1, missing, pid1; text="open"),
            nvtx_event(34, 8, missing, pid1; text="last marker"),
        ]
    ))
    @test only(open_only).total_time ≈ 7ns

    osrt = os_runtime_summary((
        StringIds=[(id=1, value="read"), (id=2, value="read"), (id=3, value="write")],
        OSRT_API=(;
            eventClass=[27, 27, 27, 1, 27],
            start=[0, 10, 4, 0, 9],
            :end => [15, 15, 9, 500, missing],
            nameId=[1, 1, 2, 3, 3],
        ),
    ))
    @test [(r.operation, r.name_id, r.instances) for r in osrt] == [("read", 1, 2), ("read", 2, 1)]
    @test [r.total_time for r in osrt] ≈ [20ns, 5ns]
    @test osrt[1].time_fraction ≈ 0.8
    @test osrt[1].median_time ≈ 10ns
end
