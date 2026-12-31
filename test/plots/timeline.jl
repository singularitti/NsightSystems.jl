using RecipesBase: apply_recipe
using NsightSystems: GpuTimelinePlot

# Exercise the recipe without loading a plotting backend.
_timeline_series(trace; kwargs...) =
    apply_recipe(Dict{Symbol,Any}(kwargs), GpuTimelinePlot((trace,)))

@testset "RecipesBase GPU timeline" begin
    event(start, duration, stream, name) = (;
        Start=start,
        Duration=duration,
        Name=name,
        Device="GPU & <test>",
        Ctx=1,
        Strm=stream,
        globalPid=5 << 24,
    )
    trace = load_trace([
        event(15, 40, 2, "[CUDA memcpy HtoD]"),
        event(10, 20, 2, "kernel <a>&"),
        event(30, 10, 3, "other stream"),
        event(40, 0, 3, "instantaneous"),
    ])
    before = Tables.rowtable(trace)
    series = _timeline_series(trace; window=(12ns, 40ns), size=(800, 360), title="Window")
    @test isequal(Tables.rowtable(trace), before)
    @test length(series) == 2
    kernels, memory = series
    attributes = kernels.plotattributes
    @test attributes[:title] == "Window"
    @test attributes[:size] == (800, 360)
    @test attributes[:xlims] == (0, 28)
    @test !haskey(attributes, :window)
    @test attributes[:seriestype] == :shape
    @test attributes[:legend_columns] == 2
    @test attributes[:label] == "Kernel"
    @test memory.plotattributes[:label] == "Memory"
    @test attributes[:seriescolor] != memory.plotattributes[:seriescolor]
    @test last(attributes[:yticks]) == [
        "GPU & <test> · PID 5 · Ctx 1 · Stream 2",
        "",
        "GPU & <test> · PID 5 · Ctx 1 · Stream 3",
    ]
    @test first(attributes[:annotations])[3][1] == "kernel <a>&"

    # Overlap in stream 2 occupies rows one and two. Stream 3 uses row three.
    x, y = kernels.args
    @test x[1:2] == [0, 18]
    @test x[7:8] == [18, 28]
    @test count(isnan, x) == 1
    @test !isnan(last(x))
    @test y[1] ≈ 1 - 0.34
    @test y[7] ≈ 3 - 0.34
    @test memory.args[1][1:2] == [3, 28]
    @test memory.args[2][1] ≈ 2 - 0.34

    for wrap in (Tables.rowtable, Tables.columntable)
        data = _timeline_series(wrap(trace); window=(12ns, 40ns))
        @test isequal(getproperty.(data, :args), getproperty.(series, :args))
    end
    @test_throws ArgumentError _timeline_series(trace; window=(10ns, 10ns))
    @test_throws ArgumentError _timeline_series(trace; timeline_width=300)
    wide = first(_timeline_series(trace; timeline_width=1200))
    @test first(wide.plotattributes[:size]) == 1200
    @test !haskey(wide.plotattributes, :timeline_width)
    sized = first(_timeline_series(trace; timeline_width=1200, size=(800, 360)))
    @test sized.plotattributes[:size] == (800, 360)
    for empty in (trace[1:0], trace)
        data = only(_timeline_series(empty; window=(100ns, 200ns)))
        @test isempty(first(data.args))
        @test occursin("No CUDA GPU activity", only(data.plotattributes[:annotations])[3])
    end

    no_metadata = load_trace([(Start="0 ns", Duration="2 μs", Name="kernel")])
    data = only(_timeline_series(no_metadata))
    @test occursin("PID — · Ctx — · Stream —", only(last(data.plotattributes[:yticks])))
    @test data.plotattributes[:xlabel] == "Time (μs)"
    @test data.plotattributes[:xlims] == (0, 2)

    # Two hosts may reuse the same PID, context and stream. The first two
    # bars share a series but must retain their own hover labels.
    hosts = load_trace([
        (Start=1, Duration=2, Name="first", globalPid=5 << 24),
        (Start=3, Duration=1, Name="second", globalPid=5 << 24),
        (Start=1, Duration=2, Name="third", globalPid=(Int64(1) << 48) | (5 << 24)),
    ])
    bars, ticks, _, _, _ = NsightSystems._timeline_data(hosts, nothing, 1000, true)
    @test length(unique(ticks)) == 2
    @test all(occursin("PID 5", label) for label in ticks)
    @test length(bars.kernel.hover) == 3
    @test startswith.(bars.kernel.hover, ["first", "second", "third"]) == fill(true, 3)

    report = Report((;
        StringIds=[(id=1, value="first")],
        CUPTI_ACTIVITY_KIND_KERNEL=[(; start=5, :end => 15, shortName=1)],
    ))
    plotted = only(_timeline_series(report))
    @test plotted.args == only(_timeline_series(gpu_trace(report))).args
    @test plotted.plotattributes[:legend_columns] == 1
    @test plotted.plotattributes[:xlims] == (0, 10)
end
