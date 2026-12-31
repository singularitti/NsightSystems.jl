"""
    cpuutilizationplot(source; bins=100, window=nothing, kwargs...)
    cpuutilizationplot(result; kwargs...)

Plot confirmed CPU busy time as a percentage of each bin, one lane per
logical CPU and machine. Pass a report or rows from [`cpu_utilization`](@ref).
Unobserved bins are blank. Partial coverage gives a lower bound.
"""
@userplot CpuUtilizationPlot

"""
    gpuutilizationplot(source; bins=100, window=nothing, kwargs...)
    gpuutilizationplot(result; kwargs...)

Show sampled hardware percentages by GPU and counter. Pass a report or
rows from [`gpu_utilization`](@ref). Counters with no samples are omitted.
For kernel activity without GPU hardware counters, see [`gputimeutilizationplot`](@ref).
"""
@userplot GpuUtilizationPlot

"""
    gputimeutilizationplot(source; bins=100, window=nothing, kwargs...)
    gputimeutilizationplot(result; kwargs...)

Plot CUDA kernel busy time by process and device. Accept a report, GPU
trace or rows from [`gpu_time_utilization`](@ref). Concurrent kernels in
one process on one device count once by default.
"""
@userplot GpuTimeUtilizationPlot

const UTILIZATION_LABELS = (
    gpu_active="GPU active",
    sm_active="SM active",
    sm_issue="SM issue",
    tensor_active="Tensor active",
    dram_read="DRAM read",
    dram_write="DRAM write",
)

_utilization_analysis(::CpuUtilizationPlot) =
    cpu_utilization, CpuUtilization, "CPU busy time"
_utilization_analysis(::GpuUtilizationPlot) =
    gpu_utilization, GpuMetricUtilization, "GPU hardware counters"
_utilization_analysis(::GpuTimeUtilizationPlot) =
    gpu_time_utilization, GpuUtilization, "CUDA kernel busy time"

function _utilization_rows(plot, attributes)
    source = only(plot.args)
    analyze, row_type, title = _utilization_analysis(plot)
    if source isa AbstractVector{row_type}
        if haskey(attributes, :bins) || haskey(attributes, :window)
            throw(
                ArgumentError("specify bins and window when computing the utilization rows")
            )
        end
        return source, title
    end
    bins = pop!(attributes, :bins, 100)
    window = pop!(attributes, :window, nothing)
    return analyze(source; bins, window), title
end

function _utilization_lane(row::CpuUtilization)
    prefix = iszero(row.machine_id) ? "" : "Host $(row.machine_id) · "
    return string(prefix, "CPU ", row.cpu)
end

function _utilization_lane(row::GpuUtilization)
    ismissing(row.global_pid) && return row.device
    host = row.global_pid >>> 48
    pid = (row.global_pid >> 24) & ID_MASK
    prefix = iszero(host) ? "" : "Host $host · "
    return string(prefix, row.device, " · PID ", pid)
end

function _utilization_values!(lanes, row::GpuMetricUtilization, i, n)
    for (metric, label) in pairs(UTILIZATION_LABELS)
        value = getproperty(row, metric)
        ismissing(value) && continue
        samples = get!(lanes, "GPU $(row.gpu_id) · $label") do
            return fill(NaN, n)
        end
        samples[i] = value
    end
end

function _utilization_values!(lanes, row, i, n)
    samples = get!(lanes, _utilization_lane(row)) do
        return fill(NaN, n)
    end
    return samples[i] = 100 * coalesce(row.utilization, NaN)
end

function _utilization_data(data)
    isempty(data) &&
        throw(ArgumentError("no utilization data for this capture and time range"))
    starts = sort!(unique([ustrip(ns, row.start_time) for row in data]))
    n = length(starts)
    lo = first(starts)
    span = maximum(row -> ustrip(ns, row.start_time) - lo + ustrip(ns, row.duration), data)
    scale, unit = _timeline_unit(span)
    edges = Float64.((starts .- lo) ./ scale)
    push!(edges, Float64(span / scale))
    lanes = Dict{String,Vector{Float64}}()
    labels = String[]
    for row in data
        i = searchsortedfirst(starts, ustrip(ns, row.start_time))
        _utilization_values!(lanes, row, i, n)
    end
    if eltype(data) <: GpuMetricUtilization
        for gpu in sort!(unique([row.gpu_id for row in data])), label in UTILIZATION_LABELS
            key = "GPU $gpu · $label"
            haskey(lanes, key) && push!(labels, key)
        end
    else
        labels = unique(_utilization_lane.(data))
    end
    isempty(labels) &&
        throw(ArgumentError("no GPU hardware samples in the selected time range"))
    origin = Float64(lo / scale)
    axis = iszero(lo) ? "Time ($unit)" : "Elapsed time ($unit) from t = $origin $unit"
    return edges, labels, lanes, axis
end

@recipe function f(
    plot::Union{CpuUtilizationPlot,GpuUtilizationPlot,GpuTimeUtilizationPlot}
)
    data, heading = _utilization_rows(plot, plotattributes)
    edges, labels, lanes, axis = _utilization_data(data)
    n = length(labels)
    title --> (n == 1 ? "$heading · $(only(labels))" : heading)
    xlabel --> axis
    legend --> false
    xlims --> (0, last(edges))
    framestyle --> :box
    titlefontsize --> 12
    foreground_color --> "#24364B"
    ceiling = maximum(value -> isnan(value) ? 0.0 : value, Iterators.flatten(values(lanes)))
    upper = max(100.0, ceil(ceiling))
    if n == 1
        size --> (950, 275)
        ylabel --> (plot isa GpuUtilizationPlot ? "Utilization (%)" : "Busy time (%)")
        ylims --> (0, upper)
        seriestype := :path
        seriescolor --> (plot isa CpuUtilizationPlot ? "#0E7490" : "#7254AB")
        linewidth --> 1.4
        fillrange --> 0
        fillalpha --> 0.22
        samples = lanes[only(labels)]
        x = [edge for i in eachindex(samples) for edge in (edges[i], edges[i + 1])]
        x, repeat(samples; inner=2)
    else
        size --> (1000, max(255, 108 + 30n))
        seriestype := :heatmap
        colorbar --> :right
        colorbar_title --> "%"
        clims --> (0, upper)
        seriescolor --> :viridis
        yticks --> (1:n, labels)
        yflip --> true
        ylims --> (0.5, n + 0.5)
        grid --> false
        z = permutedims(reduce(hcat, [lanes[label] for label in labels]))
        edges, collect(0.5:1:(n + 0.5)), z
    end
end
