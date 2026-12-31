module Recipes

using Base: @kwdef
using JSON: JSON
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
include("cuda_gpu_trace.jl")
include("cuda_gpu_sum.jl")
include("tables.jl")
include("launches.jl")
include("ranges.jl")
include("mpi.jl")
include("intervals.jl")
include("report.jl")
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
include("visualization.jl")
include("utilization_plots.jl")
include("show.jl")

end
