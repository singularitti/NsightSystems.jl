module NsightSystems

using Base: @kwdef
using JSON: JSON
using RecipesBase: RecipesBase, @recipe, @series, @userplot
using Tables: Tables, rows
using Unitful: Quantity, s, ms, μs, ns, uconvert, ustrip

export Category, CUDA_API, CUDA_KERNEL, MEMORY_OPER

const Microsecond = typeof(1.0μs)
const Nanosecond = typeof(1.0ns)
const LaunchDims = NTuple{3,Union{Missing,Int64}}

# A vector of report rows is a table, including when it has no records.
abstract type ReportRow <: Tables.AbstractRow end
Tables.columnnames(row::ReportRow) = fieldnames(typeof(row))
Tables.getcolumn(row::ReportRow, name::Symbol) = getfield(row, name)
Tables.getcolumn(row::ReportRow, i::Int) = getfield(row, i)
function Tables.schema(::AbstractVector{T}) where {T<:ReportRow}
    return Tables.Schema(fieldnames(T), fieldtypes(T))
end

"Operation categories used by the CUDA summary reports."
@enum Category CUDA_API CUDA_KERNEL MEMORY_OPER

include("columns.jl")
include("statistics.jl")
include("report.jl")
include("tables.jl")

include("analysis/cuda_gpu_trace.jl")
include("analysis/cuda_gpu_sum.jl")
include("analysis/launches.jl")
include("analysis/intervals.jl")
include("analysis/cpu.jl")
include("analysis/gpu_metrics.jl")
include("analysis/ranges.jl")
include("analysis/projection.jl")
include("analysis/topdown.jl")
include("analysis/graphics.jl")
include("analysis/frames.jl")
include("analysis/system.jl")
include("analysis/file_access.jl")
include("analysis/network.jl")
include("analysis/mpi.jl")
include("analysis/activity.jl")
include("analysis/nccl.jl")
include("analysis/diagnostics.jl")

include("show.jl")
include("plots/timeline.jl")
include("plots/utilization.jl")

end
