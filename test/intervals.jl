@testset "CUDA interval analysis" begin
    event(start, duration; pid=1, device="GPU 0", name="kernel", bytes=missing) = (
        Start="$start ns",
        Duration="$duration ns",
        Name=name,
        Device=device,
        globalPid=pid,
        Bytes=bytes,
    )
    trace = load_trace([
        event(15, 4),
        event(3, 6),
        event(18, 2; name="[CUDA memcpy HtoD]", bytes="42 B"),
        event(0, 7),
        event(1, 3),
        event(8, 4; name="[CUDA memcpy HtoD]", bytes="42 B"),
        event(8, 4; pid=2),
        event(4, 2; pid=1, device="GPU 1"),
        event(4, 2; pid=missing),
    ])
    starts = getproperty.(trace, :start_time)

    ordinary = gpu_time_utilization(trace; bins=2)
    @test isequal(getproperty.(ordinary, :global_pid), [1, 1, 1, 1, 2, 2, missing, missing])
    @test getproperty.(ordinary, :device) ==
        repeat(["GPU 0", "GPU 1", "GPU 0", "GPU 0"]; inner=2)
    @test getproperty.(ordinary, :start_time) ≈ repeat([0ns, 10ns], 4)
    @test getproperty.(ordinary, :duration) ≈ fill(10ns, 8)
    @test getproperty.(ordinary, :busy_time) ≈ [9ns, 4ns, 2ns, 0ns, 2ns, 2ns, 2ns, 0ns]
    @test getproperty.(ordinary, :utilization) ≈ [0.9, 0.4, 0.2, 0.0, 0.2, 0.2, 0.2, 0.0]

    cumulative = gpu_time_utilization(trace; bins=2, cumulative=true)
    @test cumulative[1].busy_time ≈ 16ns
    @test cumulative[1].utilization ≈ 1.6
    @test cumulative[2].busy_time ≈ 4ns
    clipped = gpu_time_utilization(trace; bins=2, window=(4ns, 16ns))
    @test getproperty.(clipped[1:2], :start_time) ≈ [4ns, 10ns]
    @test getproperty.(clipped[1:2], :busy_time) ≈ [5ns, 1ns]

    # Fractional bin widths keep the last edge at the requested window end.
    fractional = gpu_time_utilization(load_trace([event(3, 4)]); bins=3, window=(0ns, 10ns))
    @test getproperty.(fractional, :duration) ≈ fill((10 / 3) * ns, 3)
    @test getproperty.(fractional, :utilization) ≈ [0.1, 1.0, 0.1]
    @test sum(row -> row.busy_time, fractional) ≈ 4ns

    gaps = gpu_gaps(trace; threshold=0ns)
    @test length(gaps) == 1
    @test only(gaps).global_pid == 1
    @test only(gaps).device == "GPU 0"
    @test only(gaps).start_time ≈ 12ns
    @test only(gaps).duration ≈ 3ns
    @test gpu_gaps(trace; threshold=only(gaps).duration) == gaps
    @test isempty(gpu_gaps(trace; threshold=4ns))
    @test getproperty.(trace, :start_time) == starts

    @test isempty(gpu_time_utilization(trace[1:0]; bins=2))
    @test isempty(gpu_gaps(trace[1:0]))
    @test_throws ArgumentError gpu_time_utilization(trace; bins=0)
    @test_throws ArgumentError gpu_time_utilization(trace; window=(2ns, 1ns))
    @test_throws ArgumentError gpu_gaps(trace; threshold=-1ns)
end
