using NsightSystems.Recipes: CpuUtilizationPlot, GpuUtilizationPlot, GpuTimeUtilizationPlot
using RecipesBase: apply_recipe

function utilization_recipe(T, source; kwargs...)
    return only(apply_recipe(Dict{Symbol,Any}(kwargs), T((source,))))
end

@testset "Utilization recipes" begin
    switches = [
        (start=0, cpu=2, isSchedIn=1, globalTid=3),
        (start=4, cpu=2, isSchedIn=0, globalTid=3),
        (start=4, cpu=2, isSchedIn=1, globalTid=0),
        (start=10, cpu=2, isSchedIn=0, globalTid=0),
    ]
    source = Report((; SCHED_EVENTS=switches))
    cpu = utilization_recipe(CpuUtilizationPlot, source; bins=3, window=(0ns, 15ns))
    @test cpu.plotattributes[:seriestype] == :path
    @test occursin("CPU 2", cpu.plotattributes[:title])
    @test cpu.args[1] == [0, 5, 5, 10, 10, 15]
    @test isequal(cpu.args[2], [80, 80, 0, 0, NaN, NaN])
    @test !haskey(cpu.plotattributes, :window)
    @test !haskey(cpu.plotattributes, :bins)
    push!(switches, (start=1, cpu=10, isSchedIn=1, globalTid=4))
    push!(switches, (start=10, cpu=10, isSchedIn=0, globalTid=4))
    rows = cpu_utilization(source; bins=2)
    heatmap = utilization_recipe(CpuUtilizationPlot, rows)
    @test heatmap.plotattributes[:seriestype] == :heatmap
    @test last(heatmap.plotattributes[:yticks]) == ["CPU 2", "CPU 10"]
    @test heatmap.args[3] == [80 0; 80 100]
    @test_throws ArgumentError utilization_recipe(CpuUtilizationPlot, rows; bins=1)

    hardware = Report((;
        GPU_METRICS=[
            (timestamp=0, gpuId=0, metricName="SM Active", value=10.0),
            (timestamp=10, gpuId=0, metricName="SM Active", value=50.0),
            (timestamp=10, gpuId=0, metricName="DRAM Read", value=80.0),
        ],
    ))
    metrics = utilization_recipe(GpuUtilizationPlot, hardware; bins=2)
    @test metrics.plotattributes[:clims] == (0, 100)
    @test last(metrics.plotattributes[:yticks]) ==
        ["GPU 0 · SM active", "GPU 0 · DRAM read"]
    @test isequal(metrics.args[3], [10 50; NaN 80])
    single = utilization_recipe(GpuUtilizationPlot, hardware; bins=1, window=(0ns, 1ns))
    @test occursin("SM active", single.plotattributes[:title])
    @test single.plotattributes[:ylabel] == "Utilization (%)"
    @test single.args[2] == [10, 10]
    @test_throws ArgumentError utilization_recipe(GpuUtilizationPlot, source)

    kernels = Report((;
        StringIds=[(id=1, value="work")],
        CUPTI_ACTIVITY_KIND_KERNEL=[(; start=3, :end => 9, shortName=1, deviceId=0)],
    ))
    times = utilization_recipe(GpuTimeUtilizationPlot, kernels; bins=2, window=(0ns, 10ns))
    @test times.args[2] == [40, 40, 80, 80]
    @test times.plotattributes[:ylims] == (0, 100)
end
