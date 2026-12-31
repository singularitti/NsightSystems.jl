using NsightSystems
using NsightSystems.Recipes
using Tables
using Unitful: ns, μs, ms
using Test

@testset "NsightSystems.jl" begin
    include("cuda.jl")
    include("launches.jl")
    include("intervals.jl")
    include("ranges.jl")
    include("mpi.jl")
    include("visualization.jl")
    include("cpu.jl")
    include("gpu_metrics.jl")
    include("graphics.jl")
    include("frames.jl")
    include("system.jl")
    include("file_access.jl")
    include("network.jl")
    include("diagnostics.jl")
    include("activity.jl")
    include("projection.jl")
    include("topdown.jl")
    include("nccl.jl")
    include("utilization_plots.jl")
    if isdefined(Base, :get_extension)
        include("extensions.jl")
    end
end
