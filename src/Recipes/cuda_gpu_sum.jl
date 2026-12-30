export Summary, load_summary, is_time_consistent, check_total_time, get_total_time
export cuda_gpu_sum, cuda_gpu_kern_sum, cuda_gpu_kern_gb_sum, cuda_gpu_kern_hist
export cuda_gpu_mem_time_sum, cuda_gpu_mem_size_sum, cuda_api_sum, cuda_api_gpu_sum

const BYTE_SCALES = Dict(
    "" => 1,
    "B" => 1,
    "kB" => 1e3,
    "KB" => 1e3,
    "MB" => 1e6,
    "GB" => 1e9,
    "TB" => 1e12,
    "KiB" => 1024,
    "MiB" => 1024^2,
    "GiB" => 1024.0^3,
    "TiB" => 1024.0^4,
)

"Timing statistics for a group of CUDA operations."
@kwdef struct Summary <: ReportRow
    "Fraction of the summed operation time, between zero and one."
    time_fraction::Float64
    "Sum of the individual durations in microseconds, including overlaps."
    total_time::Microsecond
    "Number of calls or GPU operations."
    instances::Int64
    "Arithmetic mean of the durations in microseconds."
    average_time::Microsecond
    "Median duration in microseconds."
    median_time::Microsecond
    "Shortest duration in microseconds."
    min_time::Microsecond
    "Longest duration in microseconds."
    max_time::Microsecond
    "Sample standard deviation in nanoseconds, zero for a single observation."
    std_dev::Nanosecond
    "Operation category, one of CUDA_API, CUDA_KERNEL and MEMORY_OPER."
    category::Category
    "Displayed API, kernel or memory operation name."
    operation::String
end

struct CUDAGroup
    category::Category
    operation::String
    name_id::Union{Int64,Missing}
end

struct KernelConfiguration
    operation::String
    grid::LaunchDims
    block::LaunchDims
end

@kwdef struct GridBlockSummary <: ReportRow
    time_fraction::Float64
    total_time::Nanosecond
    instances::Int
    average_time::Nanosecond
    median_time::Nanosecond
    min_time::Nanosecond
    max_time::Nanosecond
    std_dev::Nanosecond
    operation::String
    grid::LaunchDims
    block::LaunchDims
end

struct KernelDuration <: ReportRow
    operation::String
    duration::Nanosecond
    device::String
end

@kwdef struct MemorySizeSummary <: ReportRow
    operation::String
    total_bytes::Float64
    instances::Int
    average_bytes::Float64
    median_bytes::Float64
    min_bytes::Float64
    max_bytes::Float64
    std_dev_bytes::Float64
end

function _parse_category(value)
    value isa Category && return value
    for category in instances(Category)
        string(category) == value && return category
    end
    return throw(ArgumentError("unknown CUDA category '$value'"))
end

"""
    load_summary(table; category=nothing)

Read a formatted CUDA summary. Supply `category=CUDA_KERNEL`, `CUDA_API` or
`MEMORY_OPER` for reports without a Category column. Time is a percentage
in the report and a fraction in the result.
"""
function load_summary(table; category=nothing)
    return _load_rows(Summary, table) do row, columns
        value = _required(_cell(row, columns, "time"), "Time")
        percent = value isa Real ? value : parse(Float64, replace(value, "%" => ""))
        kind = _cell(row, columns, "category", category)
        isnothing(kind) && throw(ArgumentError("supply category for this summary"))
        operation = _cell(row, columns, "operation", _cell(row, columns, "name"))
        count = _cell(
            row,
            columns,
            "instances",
            _cell(row, columns, "numcalls", _cell(row, columns, "count")),
        )
        n = _int(_required(count, "Instances"))
        return Summary(;
            time_fraction=percent / 100,
            total_time=_time(row, columns, "totaltime"),
            instances=n,
            average_time=_time(row, columns, "avg"),
            median_time=_time(row, columns, "med"),
            min_time=_time(row, columns, "min"),
            max_time=_time(row, columns, "max"),
            std_dev=_time(row, columns, "stddev"; default=n == 1 ? 0ns : missing),
            category=_parse_category(kind),
            operation=string(_required(operation, "Operation")),
        )
    end
end

"""
    is_time_consistent(summary)

Check that the mean and median lie between the reported minimum and maximum.
"""
is_time_consistent(summary::Summary) =
    summary.min_time <= summary.median_time <= summary.max_time &&
    summary.min_time <= summary.average_time <= summary.max_time

"""
    check_total_time(summary, rtol=0.01)

Check whether the instance count times the mean matches the total within
the relative tolerance `rtol`.
"""
function check_total_time(summary::Summary, rtol=0.01)
    expected = summary.instances * summary.average_time
    return abs(expected - summary.total_time) <= rtol * abs(summary.total_time)
end

"""
    get_total_time(summary, categories)

Sum durations in microseconds for one or more CUDA categories, returning
zero for absent categories.
"""
get_total_time(summary, category::Category) = get_total_time(summary, (category,))
function get_total_time(summary, categories)
    total = 0.0μs
    for item in _report_rows(summary)
        item.category in categories && (total += item.total_time)
    end
    return total
end

function _summarize(gpu, api, filter_category=nothing)
    groups = Dict{CUDAGroup,Vector{Float64}}()
    overall = 0.0
    for (events, is_api) in ((gpu, false), (api, true))
        for event in events
            category = is_api ? CUDA_API : _category(event)
            isnothing(filter_category) || category == filter_category || continue
            duration = ustrip(ns, event.duration)
            # Only the API report distinguishes versions with the same displayed name.
            id = filter_category === CUDA_API ? event.name_id : missing
            key = CUDAGroup(category, event.operation, id)
            push!(get!(Vector{Float64}, groups, key), duration)
            overall += duration
        end
    end
    result = Summary[]
    for (key, durations) in groups
        stats = _time_stats(durations, overall)
        push!(result, Summary(; stats..., category=key.category, operation=key.operation))
    end
    return sort!(result; by=r -> (-r.total_time, r.category, r.operation))
end

"""
    cuda_gpu_sum(trace)

Summarize GPU time by operation. Concurrent operations contribute their full durations.
"""
cuda_gpu_sum(trace) = _summarize(_report_rows(trace), ())

"""
    cuda_gpu_kern_sum(trace)

Summarize kernels only, with fractions relative to the sum of kernel durations.
"""
cuda_gpu_kern_sum(trace) = _summarize(_report_rows(trace), (), CUDA_KERNEL)

"""
    cuda_gpu_mem_time_sum(trace)

Summarize copies and sets, with fractions relative to total memory operation time.
"""
cuda_gpu_mem_time_sum(trace) = _summarize(_report_rows(trace), (), MEMORY_OPER)

"""
    cuda_api_sum(api)

Summarize CUDA runtime calls by name ID, falling back to displayed names for formatted traces.
"""
cuda_api_sum(api) = _summarize((), _report_rows(api), CUDA_API)

"""
    cuda_api_gpu_sum(api, gpu)

Combine CUDA runtime calls and GPU operations with a shared time denominator.
"""
cuda_api_gpu_sum(api, gpu) = _summarize(_report_rows(gpu), _report_rows(api))

_grid(e) = (e.grid_x, e.grid_y, e.grid_z)
_block(e) = (e.block_x, e.block_y, e.block_z)

"""
    cuda_gpu_kern_gb_sum(trace)

Group kernel times in nanoseconds by name, grid dimensions and block dimensions.
"""
function cuda_gpu_kern_gb_sum(trace)
    groups = Dict{KernelConfiguration,Vector{Float64}}()
    overall = 0.0
    for event in _report_rows(trace)
        _category(event) == CUDA_KERNEL || continue
        duration = ustrip(ns, event.duration)
        key = KernelConfiguration(event.operation, _grid(event), _block(event))
        push!(get!(Vector{Float64}, groups, key), duration)
        overall += duration
    end
    result = GridBlockSummary[
        GridBlockSummary(;
            _time_stats(times, overall)...,
            operation=key.operation,
            grid=key.grid,
            block=key.block,
        ) for (key, times) in groups
    ]
    return sort!(result; by=r -> (-r.total_time, r.operation, r.grid, r.block))
end

"""
    cuda_gpu_kern_hist(trace)

Return positive kernel durations in nanoseconds for histogramming, one row per observed kernel.
"""
function cuda_gpu_kern_hist(trace)
    return KernelDuration[
        KernelDuration(e.operation, e.duration, e.device) for
        e in _report_rows(trace) if _category(e) == CUDA_KERNEL && e.duration > 0ns
    ]
end

"""
    cuda_gpu_mem_size_sum(trace)

Summarize the sizes of memory operations in bytes. SI and binary prefixes
are supported. Use raw exported tables for exact, unrounded input sizes.
"""
function cuda_gpu_mem_size_sum(trace)
    groups = Dict{String,Vector{Float64}}()
    for event in _report_rows(trace)
        _category(event) == MEMORY_OPER || continue
        number, unit = _measurement(_required(event.bytes, "Bytes"), "B")
        haskey(BYTE_SCALES, unit) || throw(ArgumentError("unknown byte unit '$unit'"))
        bytes = number * BYTE_SCALES[unit]
        isfinite(bytes) && bytes >= 0 || throw(ArgumentError("invalid number of bytes"))
        push!(get!(Vector{Float64}, groups, event.operation), bytes)
    end
    result = MemorySizeSummary[
        MemorySizeSummary(; operation, _size_stats(sizes)...) for
        (operation, sizes) in groups
    ]
    return sort!(result; by=r -> (-r.total_bytes, r.operation))
end
