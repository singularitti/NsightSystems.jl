@testset "GPU timeline" begin
    trace = load_trace([
        (
            Start="10 ns",
            Duration="20 ns",
            Name="kernel <a>&",
            Device="GPU & <test>",
            Ctx=1,
            Strm=2,
            globalPid=5 << 24,
        ),
        (
            Start="15 ns",
            Duration="40 ns",
            Name="[CUDA memcpy HtoD]",
            Device="GPU & <test>",
            Ctx=1,
            Strm=2,
            globalPid=5 << 24,
        ),
        (
            Start="30 ns",
            Duration="10 ns",
            Name="other stream",
            Device="GPU & <test>",
            Ctx=1,
            Strm=3,
            globalPid=5 << 24,
        ),
    ])
    mime = MIME"image/svg+xml"()
    plot = gpu_timeline(trace; window=(12ns, 40ns), width=800)
    @test showable(mime, plot)
    svg = sprint(show, mime, plot)
    @test occursin("width=\"800\"", svg)
    @test occursin("Time from window start (ns)", svg)
    @test occursin("kernel &lt;a&gt;&amp;", svg)
    @test occursin("GPU &amp; &lt;test&gt;", svg)
    @test occursin("PID 5", svg)
    @test occursin("Stream 2", svg)
    @test occursin("Stream 3", svg)
    @test occursin("[CUDA memcpy HtoD]", svg)
    @test !occursin("kernel <a>", svg)
    @test !occursin("GPU & <test>", svg)

    # The overlapping kernel and copy occupy rows 21 pixels apart in stream 2.
    @test occursin(
        r"y=\"79\" width=\"[^\"]+\" height=\"17\" rx=\"2\" fill=\"#1d4ed8\"", svg
    )
    @test occursin(
        r"y=\"100\" width=\"[^\"]+\" height=\"17\" rx=\"2\" fill=\"#0f766e\"", svg
    )

    @test_throws ArgumentError gpu_timeline(trace; window=(10ns, 10ns))
    @test_throws ArgumentError gpu_timeline(trace; width=300)
    @test occursin("No CUDA GPU activity", sprint(show, mime, gpu_timeline(trace[1:0])))
    @test occursin(
        "No CUDA GPU activity",
        sprint(show, mime, gpu_timeline(trace; window=(100ns, 200ns))),
    )

    no_metadata = load_trace([(
        Start="0 ns", Duration="10 ns", Name="kernel", Device="GPU"
    )])
    @test occursin(
        "PID — · Ctx — · Stream —", sprint(show, mime, gpu_timeline(no_metadata))
    )
end
