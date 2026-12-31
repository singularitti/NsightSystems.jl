export Report

function _report_tables end

"""
    Report(tables::NamedTuple)
    Report(path::AbstractString)

Access the raw tables of one Nsight Systems export by their original names.
Use `propertynames(report.tables)` to list them. For example,
`report.tables.CUPTI_ACTIVITY_KIND_KERNEL` gives the kernel table, while
[`kernel_summary`](@ref) computes timing statistics from the report.

A named tuple holds the supplied Tables.jl sources without copying them.
For an existing SQLite export, load SQLite.jl first. The first read of each
table loads its columns into memory and closes the connection. Keep the
file available and unchanged while using the report. For a single pass
over a large export, use [`open_report`](@ref) instead.
"""
struct Report{T<:NamedTuple}
    "Raw tables keyed by the original Nsight Systems export names."
    tables::T
end
function Report(path::AbstractString)
    filename = abspath(path)
    return open_report(filename) do db
        return Report(_report_tables(db, filename))
    end
end

_table_names(report::Report) = _table_names(report.tables)

_source_table(report::Report, key) = _source_table(report.tables, key)

# A report contains raw data only. Trace-based methods also accept a trace
# explicitly so callers can reuse it across several analyses.
gpu_summary(report::Report) = gpu_summary(gpu_trace(report))

kernel_summary(report::Report) = kernel_summary(gpu_trace(report))

kernel_grid_block_summary(report::Report) = kernel_grid_block_summary(gpu_trace(report))

kernel_histogram(report::Report; kwargs...) = kernel_histogram(gpu_trace(report); kwargs...)

kernel_duration_summary(report::Report) = kernel_duration_summary(gpu_trace(report))

memory_time_summary(report::Report) = memory_time_summary(gpu_trace(report))

memory_size_summary(report::Report) = memory_size_summary(gpu_trace(report))

api_summary(report::Report) = api_summary(api_trace(report))

api_gpu_summary(report::Report) = api_gpu_summary(api_trace(report), gpu_trace(report))

kernel_execution_trace(report::Report) =
    kernel_execution_trace(api_trace(report), gpu_trace(report))

kernel_execution_summary(report::Report) =
    kernel_execution_summary(kernel_execution_trace(report))

gpu_time_utilization(report::Report; kwargs...) =
    gpu_time_utilization(gpu_trace(report); kwargs...)

gpu_gaps(report::Report; kwargs...) = gpu_gaps(gpu_trace(report); kwargs...)
