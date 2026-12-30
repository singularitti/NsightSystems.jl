export Summary, load_summary, is_time_consistent, check_total_time, get_total_time
export cuda_gpu_sum, cuda_gpu_kern_sum, cuda_gpu_kern_gb_sum, cuda_gpu_kern_hist
export cuda_gpu_mem_time_sum, cuda_gpu_mem_size_sum, cuda_api_sum, cuda_api_gpu_sum

"CUDA operation timing statistics. The time fraction is on a scale of 0 to 1."
struct Summary <: ReportRow
    time_fraction::Float64
    total_time::Microsecond
    instances::Int64
    average_time::Microsecond
    median_time::Microsecond
    min_time::Microsecond
    max_time::Microsecond
    std_dev::Nanosecond
    category::Category
    operation::String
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
        return Summary(
            percent / 100,
            _time(row, columns, "totaltime"),
            n,
            _time(row, columns, "avg"),
            _time(row, columns, "med"),
            _time(row, columns, "min"),
            _time(row, columns, "max"),
            _time(row, columns, "stddev"; default=n == 1 ? 0ns : missing),
            _parse_category(kind),
            string(_required(operation, "Operation")),
        )
    end
end

"Check that the mean and median lie between the reported minimum and maximum."
is_time_consistent(summary::Summary) =
    summary.min_time <= summary.median_time <= summary.max_time &&
    summary.min_time <= summary.average_time <= summary.max_time

"Check whether the instance count times the mean matches the total within relative tolerance."
function check_total_time(summary::Summary, rtol=0.01)
    expected = summary.instances * summary.average_time
    return abs(expected - summary.total_time) <= rtol * abs(summary.total_time)
end

"Sum durations for one or more CUDA categories, returning zero for absent categories."
get_total_time(summary, category::Category) = get_total_time(summary, (category,))
function get_total_time(summary, categories)
    total = 0.0μs
    for item in rows(summary)
        item.category in categories && (total += item.total_time)
    end
    return total
end

_stddev(values) = length(values) == 1 ? 0.0 : std(values)

# Declare column types even when the report is empty or some IDs are missing.
const TimeStats{T} = @NamedTuple{
    time_fraction::Float64,
    total_time::T,
    instances::Int,
    average_time::Nanosecond,
    median_time::Nanosecond,
    min_time::T,
    max_time::T,
    std_dev::Nanosecond,
}
const ExportTimeStats = TimeStats{typeof(Int64(1) * ns)}

function _summary_row(stats, labels)
    names = (fieldnames(stats)..., fieldnames(labels)...)
    types = Tuple{fieldtypes(stats)...,fieldtypes(labels)...}
    return NamedTuple{names,types}
end

# Compute on the original nanoseconds and round only when displaying the table.
function _time_stats(durations, overall)
    total = sum(durations)
    return (;
        time_fraction=iszero(overall) ? 0.0 : total / overall,
        total_time=total * ns,
        instances=length(durations),
        average_time=mean(durations) * ns,
        median_time=median(durations) * ns,
        min_time=minimum(durations) * ns,
        max_time=maximum(durations) * ns,
        std_dev=_stddev(durations) * ns,
    )
end

function _summarize(gpu, api, filter_category=nothing)
    groups = Dict{Tuple{Category,String,Union{Int64,Missing}},Vector{Float64}}()
    overall = 0.0
    for (events, is_api) in ((gpu, false), (api, true))
        for event in events
            category = is_api ? CUDA_API : _category(event)
            isnothing(filter_category) || category == filter_category || continue
            duration = ustrip(ns, event.duration)
            # The API-only report groups versioned entry points before formatting names.
            id = filter_category === CUDA_API ? event.name_id : missing
            key = (category, event.operation, id)
            push!(get!(Vector{Float64}, groups, key), duration)
            overall += duration
        end
    end
    result = Summary[]
    for ((category, name, _), durations) in groups
        stats = _time_stats(durations, overall)
        push!(result, Summary(values(stats)..., category, name))
    end
    return sort!(result; by=r -> (-r.total_time, r.category, r.operation))
end

"Summarize GPU time by operation. Concurrent operations contribute their full durations."
cuda_gpu_sum(trace) = _summarize(_events(trace), ())

"Summarize kernels only, with fractions relative to the sum of kernel durations."
cuda_gpu_kern_sum(trace) = _summarize(_events(trace), (), CUDA_KERNEL)

"Summarize copies and sets, with fractions relative to total memory operation time."
cuda_gpu_mem_time_sum(trace) = _summarize(_events(trace), (), MEMORY_OPER)

"Summarize CUDA runtime calls by name ID, falling back to displayed names for formatted traces."
cuda_api_sum(api) = _summarize((), _events(api), CUDA_API)

"Combine CUDA runtime calls and GPU operations with a shared time denominator."
cuda_api_gpu_sum(api, gpu) = _summarize(_events(gpu), _events(api))

_grid(e) = (e.grid_x, e.grid_y, e.grid_z)
_block(e) = (e.block_x, e.block_y, e.block_z)

const LaunchDims = NTuple{3,Union{Missing,Int64}}
const GridBlockRow = _summary_row(
    TimeStats{Nanosecond},
    @NamedTuple{operation::String, grid::LaunchDims, block::LaunchDims},
)

"Group kernel times by name, grid dimensions and block dimensions."
function cuda_gpu_kern_gb_sum(trace)
    groups = Dict{Tuple{String,LaunchDims,LaunchDims},Vector{Float64}}()
    overall = 0.0
    for event in _events(trace)
        _category(event) == CUDA_KERNEL || continue
        duration = ustrip(ns, event.duration)
        key = (event.operation, _grid(event), _block(event))
        push!(get!(Vector{Float64}, groups, key), duration)
        overall += duration
    end
    result = GridBlockRow[
        (; _time_stats(times, overall)..., operation, grid, block) for
        ((operation, grid, block), times) in groups
    ]
    return sort!(result; by=r -> (-r.total_time, r.operation, r.grid, r.block))
end

const HistogramRow = @NamedTuple{operation::String, duration::Nanosecond, device::String}

"Return positive kernel durations for histogramming, one row per observed kernel."
function cuda_gpu_kern_hist(trace)
    return HistogramRow[
        (operation=e.operation, duration=e.duration, device=e.device) for
        e in _events(trace) if _category(e) == CUDA_KERNEL && e.duration > 0ns
    ]
end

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

const SizeStats{T} = @NamedTuple{
    total_bytes::T,
    instances::Int,
    average_bytes::Float64,
    median_bytes::Float64,
    min_bytes::T,
    max_bytes::T,
    std_dev_bytes::Float64,
}
const MemorySizeRow = _summary_row(@NamedTuple{operation::String}, SizeStats{Float64})

function _size_stats(sizes)
    return (;
        total_bytes=sum(sizes),
        instances=length(sizes),
        average_bytes=mean(sizes),
        median_bytes=median(sizes),
        min_bytes=minimum(sizes),
        max_bytes=maximum(sizes),
        std_dev_bytes=_stddev(sizes),
    )
end

"""
    cuda_gpu_mem_size_sum(trace)

Summarize the sizes of memory operations in bytes. SI and binary prefixes
are supported. Use raw exported tables for exact, unrounded input sizes.
"""
function cuda_gpu_mem_size_sum(trace)
    groups = Dict{String,Vector{Float64}}()
    for event in _events(trace)
        _category(event) == MEMORY_OPER || continue
        number, unit = _measurement(_required(event.bytes, "Bytes"), "B")
        haskey(BYTE_SCALES, unit) || throw(ArgumentError("unknown byte unit '$unit'"))
        bytes = number * BYTE_SCALES[unit]
        isfinite(bytes) && bytes >= 0 || throw(ArgumentError("invalid number of bytes"))
        push!(get!(Vector{Float64}, groups, event.operation), bytes)
    end
    result = MemorySizeRow[
        (; operation, _size_stats(sizes)...) for (operation, sizes) in groups
    ]
    return sort!(result; by=r -> (-r.total_bytes, r.operation))
end
