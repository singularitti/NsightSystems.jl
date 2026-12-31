using RecipesBase: RecipesBase, @recipe, @series, @userplot

export gpu_timeline

struct TimelineLane
    global_pid::Union{Missing,Int64}
    device::String
    context::Union{Missing,Int64}
    stream::Union{Missing,Int64}
end

struct TimelineInterval
    start::Float64
    stop::Float64
    category::Category
    operation::String
end

function _lane_label(lane)
    pid = ismissing(lane.global_pid) ? "—" : (lane.global_pid >> 24) & ID_MASK
    device = isempty(lane.device) ? "GPU" : lane.device
    context = coalesce(lane.context, "—")
    stream = coalesce(lane.stream, "—")
    # The upper bits distinguish processes with the same PID across hosts.
    host = coalesce(lane.global_pid, Int64(0)) >>> 48
    prefix = iszero(host) ? device : "$device · Host $host"
    return "$prefix · PID $pid · Ctx $context · Stream $stream"
end

function _timeline_lanes(trace, window)
    if isnothing(window)
        lo, hi = Inf, -Inf
    else
        window isa Tuple && length(window) == 2 ||
            throw(ArgumentError("window must be a pair of Unitful times"))
        lo, hi = ustrip.(ns, window)
        isfinite(hi - lo) && hi > lo ||
            throw(ArgumentError("window must be finite and strictly increasing"))
    end

    lanes = Dict{TimelineLane,Vector{TimelineInterval}}()
    for event in _report_rows(trace)
        start = ustrip(ns, event.start_time)
        stop = start + ustrip(ns, event.duration)
        isfinite(start) && isfinite(stop) && stop >= start ||
            throw(ArgumentError("GPU event has an invalid time interval"))
        start == stop && continue
        if isnothing(window)
            lo, hi = min(lo, start), max(hi, stop)
        elseif stop <= lo || start >= hi
            continue
        end
        lane = TimelineLane(
            event.global_pid, event.device, event.context_id, event.stream_id
        )
        interval = TimelineInterval(start, stop, _category(event), event.operation)
        push!(get!(Vector{TimelineInterval}, lanes, lane), interval)
    end
    return lanes, lo, hi
end

function _timeline_unit(span)
    span >= 1e9 && return (1e9, "s")
    span >= 1e6 && return (1e6, "ms")
    span >= 1e3 && return (1e3, "μs")
    return (1.0, "ns")
end

# Share a shape series across all operations in a category. NaNs separate bars.
struct TimelineSeries
    x::Vector{Float64}
    y::Vector{Float64}
    hover::Vector{String}
end

TimelineSeries() = TimelineSeries(Float64[], Float64[], String[])

function _add_bar!(series, left, right, row, interval, show_hover)
    bottom, top = row - 0.34, row + 0.34
    if !isempty(series.x)
        push!(series.x, NaN)
        push!(series.y, NaN)
    end
    append!(series.x, (left, right, right, left, left))
    append!(series.y, (bottom, bottom, top, top, bottom))
    if show_hover
        duration = interval.stop - interval.start
        text = "$(interval.operation) · start $(interval.start) ns · duration $duration ns"
        # The plotting backend uses one hover label per polygon.
        push!(series.hover, text)
    end
    return series
end

function _timeline_data(trace, window, width, show_hover)
    lanes, lo, hi = _timeline_lanes(trace, window)
    bars = (kernel=TimelineSeries(), memory=TimelineSeries())
    ticks = String[]
    labels = Tuple{Float64,Int,Tuple{String,Int,Symbol}}[]
    isempty(lanes) && return bars, ticks, labels, 1.0, "Time (ns)"

    span = hi - lo
    isfinite(span) || throw(ArgumentError("trace span must be finite"))
    scale, unit = _timeline_unit(span)
    ordered = sort!(
        collect(keys(lanes));
        by=lane -> (lane.global_pid, lane.device, lane.context, lane.stream),
    )
    for lane in ordered
        # Sort only our private interval vectors. Concurrent operations within
        # the same stream get distinct rows until a previous operation ends.
        intervals = sort!(lanes[lane]; by=event -> (event.start, event.stop))
        ends = Float64[]
        offset = length(ticks)
        for interval in intervals
            layer = findfirst(<=(interval.start), ends)
            if isnothing(layer)
                push!(ends, interval.stop)
                layer = length(ends)
                push!(ticks, layer == 1 ? _lane_label(lane) : "")
            else
                ends[layer] = interval.stop
            end
            left = (max(lo, interval.start) - lo) / scale
            right = (min(hi, interval.stop) - lo) / scale
            row = offset + layer
            series = interval.category == CUDA_KERNEL ? bars.kernel : bars.memory
            _add_bar!(series, left, right, row, interval, show_hover)
            # Short bars remain legible through hover on interactive backends.
            pixels = (right - left) / (span / scale) * max(width - 300, 0)
            if pixels >= 8 * textwidth(interval.operation) + 10
                push!(labels, ((left + right) / 2, row, (interval.operation, 8, :white)))
            end
        end
    end
    axis = iszero(lo) ? "Time ($unit)" : "Elapsed time ($unit) from t = $(lo / scale) $unit"
    return bars, ticks, labels, span / scale, axis
end

"""
    gputimeline(report; window=nothing, kwargs...)
    gputimeline(trace; window=nothing, kwargs...)
    gputimeline!(plot, trace; window=nothing, kwargs...)

Plot GPU operations by process, device, context and stream with a RecipesBase
backend such as Plots.jl. Overlapping operations are stacked. A Unitful pair
`window=(start, stop)` clips the displayed time range. Zero-length operations
are excluded. Pass standard plot attributes such as `size` and `title` as keywords.
"""
@userplot GpuTimeline

@recipe function f(plot::GpuTimeline)
    source = only(plot.args)
    trace = source isa Report ? gpu_trace(source) : source
    window = pop!(plotattributes, :window, nothing)
    width = pop!(plotattributes, :timeline_width, 1000)
    show_hover =
        applicable(RecipesBase.is_key_supported, :hover) &&
        RecipesBase.is_key_supported(:hover)
    bars, ticks, labels, span, axis = _timeline_data(
        trace, window, first(get(plotattributes, :size, (width, 0))), show_hover
    )

    title --> "CUDA GPU timeline"
    xlabel --> axis
    size --> (width, max(220, 42 * length(ticks) + 140))
    xlims --> (0, span)
    ylims --> (0.5, max(1, length(ticks)) + 0.5)
    yflip --> true
    yticks --> (1:length(ticks), ticks)
    ygrid --> false
    if isempty(ticks)
        @series begin
            label := ""
            legend --> false
            annotations --> [(0.5, 1, "No CUDA GPU activity in the time range")]
            Float64[], Float64[]
        end
    else
        legend --> :outertop
        legend_columns --> (isempty(bars.kernel.x) || isempty(bars.memory.x) ? 1 : 2)
        annotations --> labels
        for (data, name, color) in
            ((bars.kernel, "Kernel", :royalblue), (bars.memory, "Memory", :teal))
            isempty(data.x) && continue
            @series begin
                seriestype := :shape
                label --> name
                seriescolor --> color
                linewidth --> 0
                if show_hover
                    hover --> data.hover
                end
                data.x, data.y
            end
        end
    end
    nothing
end

"""
    gpu_timeline(trace; window=nothing, width=1000, kwargs...)

Plot a GPU trace using [`gputimeline`](@ref). The `width` keyword sets the
default width in pixels. A backend's explicit `size` overrides this default.
"""
function gpu_timeline(trace; width=1000, kwargs...)
    width isa Integer && width >= 420 ||
        throw(ArgumentError("timeline width must be an integer of at least 420 pixels"))
    applicable(RecipesBase.plot, GpuTimeline((trace,))) || throw(
        ArgumentError(
            "load a RecipesBase plotting backend, for example with `using Plots`"
        ),
    )
    return gputimeline(trace; timeline_width=width, kwargs...)
end
