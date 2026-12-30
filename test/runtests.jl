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
    if isdefined(Base, :get_extension)
        include("extensions.jl")
    end
end
