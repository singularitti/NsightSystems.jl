export gpu_metrics, gpu_utilization, gpu_metric_summary

"A single hardware counter sample, with the metric name and scale from the export."
struct GpuMetric <: ReportRow
    timestamp::Nanosecond
    gpu_id::Int64
    metric::String
    value::Float64
end

"Sample means in percent for one GPU and time bin. Unsampled counters are missing."
struct GpuMetricUtilization <: ReportRow
    gpu_id::Int64
    start_time::Nanosecond
    duration::Nanosecond
    gpu_active::Union{Missing,Float64}
    sm_active::Union{Missing,Float64}
    sm_issue::Union{Missing,Float64}
    tensor_active::Union{Missing,Float64}
    dram_read::Union{Missing,Float64}
    dram_write::Union{Missing,Float64}
end

"Descriptive statistics for a single sampled metric on one GPU."
Base.@kwdef struct GpuMetricSummary <: ReportRow
    gpu_id::Int64
    metric::String
    count::Int
    mean::Float64
    std_dev::Float64
    minimum::Float64
    q1::Float64
    median::Float64
    q3::Float64
    maximum::Float64
    sum::Float64
end

"""
    gpu_metrics(source)

Read sampled GPU hardware counters in timestamp order from a report or its
export tables. Resolve `GPU_METRICS` names through `TARGET_INFO_GPU_METRICS`
using `typeId`, `metricId` and the GPU ID when the metadata includes it.
The low byte of `typeId` identifies the GPU
unless the sample supplies an explicit `gpuId`. When there are no resolved
samples, also check legacy `GpuMetrics` JSON records in `GENERIC_EVENTS`.

Each row contains `timestamp` in nanoseconds, `gpu_id`, the original `metric`
label and its numeric `value` in the exported units. Skip samples without a
resolved label or finite value. Reports without GPU samples yield an empty
table. No CUDA kernel activity is required.
"""
function gpu_metrics(source)
    names = Dict{NTuple{3,Union{Missing,Int64}},String}()
    for row in _table(source, :TARGET_INFO_GPU_METRICS; optional=true)
        name = _field(row, :metricName)
        id = _int_field(row, :metricId)
        (ismissing(name) || ismissing(id)) && continue
        names[(_int_field(row, :typeId), id, _int_field(row, :gpuId))] = string(name)
    end
    samples = _read_gpu_metrics(_table(source, :GPU_METRICS; optional=true), names)
    isempty(samples) && _legacy_gpu_metrics!(samples, source)
    issorted(samples; by=sample -> sample.timestamp) && return samples
    return sort!(samples; by=sample -> sample.timestamp)
end

# Specialize the sample loop on the concrete row iterator of a lazy export.
function _read_gpu_metrics(table, names)
    samples = GpuMetric[]
    Base.haslength(table) && sizehint!(samples, length(table))
    for row in table
        value = _field(row, :value)
        (ismissing(value) || !isfinite(value)) && continue
        type_id = _int_field(row, :typeId)
        id = _int_field(row, :metricId)
        gpu_id = _int_field(row, :gpuId)
        ismissing(gpu_id) && !ismissing(type_id) && (gpu_id = type_id & 0xff)
        name = _field(row, :metricName)
        if ismissing(name)
            name = get(names, (type_id, id, gpu_id), missing)
            ismissing(name) && (name = get(names, (missing, id, gpu_id), missing))
            ismissing(name) && (name = get(names, (type_id, id, missing), missing))
            ismissing(name) && (name = get(names, (missing, id, missing), missing))
        end
        ismissing(name) && continue
        _required(gpu_id, "GPU_METRICS.typeId or gpuId")
        time = _required(_int_field(row, :timestamp), "GPU_METRICS.timestamp")
        push!(samples, GpuMetric(time * ns, gpu_id, name, value))
    end
    return samples
end

# Earlier exports can contain the same counters in both event formats.
function _legacy_gpu_metrics!(samples, source)
    sources = Set{Int64}()
    for row in _table(source, :GENERIC_EVENT_SOURCES; optional=true)
        data = _field(row, :data)
        ismissing(data) && continue
        info = JSON.parse(data)
        info isa AbstractDict && get(info, "Name", nothing) == "GpuMetrics" || continue
        push!(sources, _int_field(row, :sourceId))
    end
    isempty(sources) && return samples

    names = Dict{Int64,Vector{String}}()
    for row in _table(source, :GENERIC_EVENT_TYPES; optional=true)
        _int_field(row, :sourceId) in sources || continue
        data = _field(row, :data)
        ismissing(data) && continue
        fields = get(JSON.parse(data), "Fields", ())
        names[_int_field(row, :typeId)] = [field["Name"] for field in fields]
    end
    isempty(names) && return samples

    for row in _table(source, :GENERIC_EVENTS; optional=true)
        type_id = _int_field(row, :typeId)
        haskey(names, type_id) || continue
        data = _field(row, :data)
        ismissing(data) && continue
        event = JSON.parse(data)
        timestamp = _int_field(row, :timestamp, _field(row, :rawTimestamp))
        ismissing(timestamp) && continue
        for name in names[type_id]
            value = get(event, name, nothing)
            value isa AbstractString && (value = tryparse(Float64, value))
            value isa Real && isfinite(value) || continue
            push!(samples, GpuMetric(timestamp * ns, type_id & 0xff, name, value))
        end
    end
    return samples
end

_metric_samples(samples::AbstractVector{GpuMetric}) = samples
_metric_samples(source) = gpu_metrics(source)

function _metric_window(window)
    if !(window isa Tuple{Quantity,Quantity})
        throw(ArgumentError("window must be a (start, stop) tuple of Unitful times"))
    end
    start, stop = map(time -> Float64(ustrip(ns, time)), window)
    if !(start < stop && isfinite(stop - start))
        throw(ArgumentError("window must have a finite, positive duration"))
    end
    return start, stop
end

# The same counter has different display names across GPU generations.
const GPU_UTILIZATION_NAMES = (
    gpu_active=("GPU Active",),
    sm_active=("SM Active", "SMs Active"),
    sm_issue=("SM Issue",),
    tensor_active=("Tensor Active", "Tensor Active / FP16 Active"),
    dram_read=("DRAM Read Bandwidth", "DRAM Read Throughput", "DRAM Read"),
    dram_write=("DRAM Write Bandwidth", "DRAM Write Throughput", "DRAM Write"),
)

function _utilization_column(metric)
    label = replace(metric, r" \[(?:Throughput |Bandwidth )?%\]$" => "")
    return findfirst(names -> label in names, values(GPU_UTILIZATION_NAMES))
end

"""
    gpu_utilization(source; bins=100, window=nothing)

Average sampled hardware percentages (0–100) by GPU in equal time bins.
Accept a report, its export tables or the result of [`gpu_metrics`](@ref).
`gpu_active` measures overall GPU activity. `sm_active`, `sm_issue`,
`tensor_active`, `dram_read` and `dram_write` describe streaming multiprocessor
activity and issue, tensor activity and DRAM read and write bandwidth
utilization. Legacy combined Tensor/FP16 samples populate
`tensor_active`. Each sample has equal weight. An unsampled field is `missing`.
For the time fraction covered by kernels use [`gpu_time_utilization`](@ref).

The default window spans the first to last sample. Set `window=(start, stop)`
with Unitful times to override it. Bins include their right edge, with the
window start included in the first bin. Each row gives the bin's `start_time`
and `duration` in nanoseconds. An empty or zero-length default window yields
an empty table.
"""
function gpu_utilization(source; bins=100, window=nothing)
    bins isa Integer && bins > 0 || throw(ArgumentError("bins must be a positive integer"))
    samples = _metric_samples(source)
    result = GpuMetricUtilization[]
    if isnothing(window)
        isempty(samples) && return result
        start, stop = extrema(sample -> ustrip(ns, sample.timestamp), samples)
        start == stop && return result
    else
        start, stop = _metric_window(window)
    end
    edges = range(0.0, stop - start; length=bins + 1)
    columns = Dict{String,Union{Nothing,Int}}()
    groups = Dict{Int64,Tuple{Matrix{Float64},Matrix{Int}}}()
    n = length(GPU_UTILIZATION_NAMES)
    for sample in samples
        column = get!(columns, sample.metric) do
            return _utilization_column(sample.metric)
        end
        isnothing(column) && continue
        totals, counts = get!(groups, sample.gpu_id) do
            return zeros(n, bins), zeros(Int, n, bins)
        end
        time = ustrip(ns, sample.timestamp)
        start <= time <= stop || continue
        bin = max(1, searchsortedfirst(edges, time - start) - 1)
        totals[column, bin] += sample.value
        counts[column, bin] += 1
    end
    for gpu_id in sort!(collect(keys(groups)))
        totals, counts = groups[gpu_id]
        for i in 1:bins
            averages = ntuple(n) do j
                count = counts[j, i]
                return iszero(count) ? missing : totals[j, i] / count
            end
            time = (start + edges[i]) * ns
            duration = (edges[i + 1] - edges[i]) * ns
            push!(result, GpuMetricUtilization(gpu_id, time, duration, averages...))
        end
    end
    return result
end

"Pooled counter statistics for one kernel or projected NVTX label on one GPU."
Base.@kwdef struct GpuRangeMetricSummary <: ReportRow
    operation::String
    gpu_id::Int64
    metric::String
    count::Int
    mean::Float64
    std_dev::Float64
    minimum::Float64
    q1::Float64
    median::Float64
    q3::Float64
    maximum::Float64
    sum::Float64
end

# A process can use multiple devices, and its CUDA ordinals can be remapped.
# Conflicting or incomplete mappings must never fan a range out to every GPU.
function _metric_devices(source)
    devices = Dict{Tuple{Int64,Union{Missing,Int64}},Union{Missing,Int64}}()
    for row in _table(source, :TARGET_INFO_CUDA_DEVICE; optional=true)
        pid, gpu = _int_field(row, :pid), _int_field(row, :gpuId)
        (ismissing(pid) || ismissing(gpu)) && continue
        device = _int_field(row, :cudaId, _field(row, :deviceId))
        key = (pid, device)
        devices[key] = isequal(get(devices, key, gpu), gpu) ? gpu : missing
    end
    return devices
end

function _metric_patterns(patterns)
    isnothing(patterns) && return nothing
    if patterns isa Union{AbstractString,Regex}
        patterns = (patterns,)
    end
    return [r"\A" * (p isa Regex ? p : Regex(p)) * r"\z" for p in patterns]
end

function _metric_ranges(source, per_kernel, patterns)
    devices = _metric_devices(source)
    groups = Dict{Int64,Dict{String,Vector{Tuple{Int64,Int64}}}}()
    function add_range(pid, device, name, start, duration)
        gpu = if isempty(devices)
            device
        else
            get(devices, (pid, device), get(devices, (pid, missing), missing))
        end
        ismissing(gpu) && return nothing
        if !isnothing(patterns) && !any(pattern -> occursin(pattern, name), patterns)
            return nothing
        end
        operations = get!(Dict{String,Vector{Tuple{Int64,Int64}}}, groups, gpu)
        intervals = get!(Vector{Tuple{Int64,Int64}}, operations, name)
        return push!(intervals, (ustrip(ns, start), ustrip(ns, start + duration)))
    end
    if per_kernel
        strings = _strings(source)
        for row in _table(source, :CUPTI_ACTIVITY_KIND_KERNEL)
            packed = _int_field(row, :globalPid)
            pid = ismissing(packed) ? _int_field(row, :pid) : (packed >> 24) & ID_MASK
            name = _kernel_name(row, strings, :shortName)
            add_range(pid, _int_field(row, :deviceId), name, _export_timing(row)...)
        end
    else
        for row in nvtx_gpu_projection_trace(source; group_by=:device)
            add_range(row.pid, row.device_id, row.label, row.start_time, row.duration)
        end
    end
    return groups
end

function _range_metric_summary(source, start, stop, per_kernel, match_ranges, longest_n)
    source isa AbstractVector{GpuMetric} &&
        throw(ArgumentError("range summaries require a report with CUDA activity"))
    if !(isnothing(longest_n) || (longest_n isa Integer && longest_n > 0))
        throw(ArgumentError("longest_n must be a positive integer or nothing"))
    end
    result = GpuRangeMetricSummary[]
    samples = gpu_metrics(source)
    isempty(samples) && return result
    ranges = _metric_ranges(source, per_kernel, _metric_patterns(match_ranges))
    for gpu_id in sort!(collect(keys(ranges)))
        groups = ranges[gpu_id]
        names = collect(keys(groups))
        if !isnothing(longest_n) && length(names) > longest_n
            totals = Dict(name => sum(s -> s[2] - s[1], groups[name]) for name in names)
            sort!(names; by=name -> (-totals[name], name))
            resize!(names, longest_n)
        end
        for operation in sort!(names)
            counters = Dict{String,Vector{Float64}}()
            for (lo, hi) in groups[operation]
                (hi <= start || lo > stop) && continue
                first_sample = searchsortedfirst(
                    samples, max(lo, start); lt=(s, time) -> ustrip(ns, s.timestamp) < time
                )
                for i in first_sample:length(samples)
                    sample = samples[i]
                    time = ustrip(ns, sample.timestamp)
                    (time >= hi || time > stop) && break
                    sample.gpu_id == gpu_id || continue
                    push!(get!(Vector{Float64}, counters, sample.metric), sample.value)
                end
            end
            for metric in sort!(collect(keys(counters)))
                stats = _sample_stats!(counters[metric])
                push!(result, GpuRangeMetricSummary(; operation, gpu_id, metric, stats...))
            end
        end
    end
    return result
end

"""
    gpu_metric_summary(source; window=nothing, per_kernel=false,
                       per_projected_nvtx=false, match_ranges=nothing, longest_n=100)

Summarize every counter in [`gpu_metrics`](@ref) by GPU and original metric
name. Accept a report, its export tables or the samples directly. A Unitful
`window=(start, stop)` includes both endpoints. Statistics use the original
sample units and equal weights. The sum is over samples, without time
integration. The sample standard deviation is zero for a single sample.

With a report, use either `per_kernel=true` or `per_projected_nvtx=true` to
group by kernel short name or projected NVTX label in the `operation` column.
Each instance includes samples from its GPU at or after its start and strictly
before its end. Overlapping instances each contribute their samples. Compute
exact pooled statistics, including quartiles and standard deviations. Use
`TARGET_INFO_CUDA_DEVICE` to match process and CUDA device to GPU when
available, otherwise treat the CUDA device ID as the GPU ID.

`match_ranges` accepts a regular expression or list of expressions matching
whole names. Keep up to `longest_n` names per GPU by total duration before
filtering samples by `window`. Pass `nothing` to keep all names.
"""
function gpu_metric_summary(
    source;
    window=nothing,
    per_kernel=false,
    per_projected_nvtx=false,
    match_ranges=nothing,
    longest_n=100,
)
    start, stop = isnothing(window) ? (-Inf, Inf) : _metric_window(window)
    per_kernel &&
        per_projected_nvtx &&
        throw(ArgumentError("choose either per_kernel or per_projected_nvtx"))
    if per_kernel || per_projected_nvtx
        return _range_metric_summary(
            source, start, stop, per_kernel, match_ranges, longest_n
        )
    end
    isnothing(match_ranges) ||
        throw(ArgumentError("match_ranges requires per_kernel or per_projected_nvtx"))
    groups = Dict{Tuple{Int64,String},Vector{Float64}}()
    for sample in _metric_samples(source)
        start <= ustrip(ns, sample.timestamp) <= stop || continue
        values = get!(Vector{Float64}, groups, (sample.gpu_id, sample.metric))
        push!(values, sample.value)
    end
    result = GpuMetricSummary[]
    for key in sort!(collect(keys(groups)))
        gpu_id, metric = key
        stats = _sample_stats!(groups[key])
        push!(result, GpuMetricSummary(; gpu_id, metric, stats...))
    end
    return result
end
