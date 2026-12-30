export gpu_timeline

struct GPUTimeline
    svg::String
end

Base.show(io::IO, ::MIME"image/svg+xml", plot::GPUTimeline) = print(io, plot.svg)
Base.show(io::IO, ::MIME"text/plain", ::GPUTimeline) = print(io, "CUDA GPU timeline (SVG)")

const TimelineLane = Tuple{
    Union{Missing,Int64},String,Union{Missing,Int64},Union{Missing,Int64}
}
const TimelineInterval = Tuple{Float64,Float64,Category,String}
const KERNEL_COLOR = "#1d4ed8"
const MEMORY_COLOR = "#0f766e"

function _timeline_escape(text)
    # XML 1.0 also excludes most control characters.
    valid = filter(text) do c
        return c in ('\t', '\n', '\r') ||
               ' ' <= c <= '\ud7ff' ||
               '\ue000' <= c <= '\ufffd' ||
               '\U10000' <= c <= '\U10ffff'
    end
    return replace(valid, r"[&<>\"']" => c -> (
        if c == "&"
            "&amp;"
        elseif c == "<"
            "&lt;"
        elseif c == ">"
            "&gt;"
        elseif c == "\""
            "&quot;"
        else
            "&apos;"
        end
    ))
end

function _timeline_label(label, columns)
    textwidth(label) <= columns && return label
    columns <= 1 && return "…"
    used = 0
    for i in eachindex(label)
        used += textwidth(label[i])
        if used >= columns
            return string(SubString(label, firstindex(label), prevind(label, i)), '…')
        end
    end
    return label
end

function _timeline_text(
    io, x, y, text; size=12, color="#243447", weight=400, anchor="start"
)
    return println(
        io,
        """<text x="$x" y="$y" fill="$color" font-size="$size" font-weight="$weight" text-anchor="$anchor">$(_timeline_escape(text))</text>""",
    )
end

function _timeline_rect(io, x, y, width, height, color; radius=0)
    return println(
        io,
        """<rect x="$x" y="$y" width="$width" height="$height" rx="$radius" fill="$color"/>""",
    )
end

function _timeline_stack(intervals)
    sort!(intervals; by=interval -> (interval[1], interval[2]))
    ends = Float64[]
    layers = Int[]
    for (start, stop, _, _) in intervals
        layer = findfirst(end_time -> end_time <= start, ends)
        if layer === nothing
            push!(ends, stop)
            layer = length(ends)
        else
            ends[layer] = stop
        end
        push!(layers, layer)
    end
    return layers, length(ends)
end

_timeline_ns(time) = Float64(ustrip(ns, time))

function _timeline_units(span)
    span >= 1e9 && return (1e9, "s")
    span >= 1e6 && return (1e6, "ms")
    span >= 1e3 && return (1e3, "μs")
    return (1.0, "ns")
end

"""
    gpu_timeline(trace; window=nothing, width=1000)

Render a CUDA GPU trace as an SVG timeline. Each lane identifies a process, GPU,
context, and stream. Concurrent events in the same lane are stacked vertically.
The optional `window=(start, stop)` takes Unitful times and clips events to that
range. By default the plot spans the recorded GPU activity. Zero-duration events
are omitted.

Display the result in a Julia notebook or write it with
`show(io, MIME"image/svg+xml"(), plot)`.
"""
function gpu_timeline(trace; window=nothing, width=1000)
    width isa Integer && width >= 420 ||
        throw(ArgumentError("timeline width must be an integer of at least 420 pixels"))

    if window === nothing
        lo, hi = Inf, -Inf
    else
        window isa Tuple && length(window) == 2 ||
            throw(ArgumentError("timeline window must be a pair (start, stop) of times"))
        lo, hi = map(_timeline_ns, window)
        isfinite(hi - lo) && hi > lo ||
            throw(ArgumentError("timeline window must be finite and strictly increasing"))
    end

    lanes = Dict{TimelineLane,Vector{TimelineInterval}}()
    for event in _events(trace)
        start = _timeline_ns(event.start_time)
        duration = _timeline_ns(event.duration)
        stop = start + duration
        isfinite(start) && isfinite(stop) && duration >= 0 ||
            throw(ArgumentError("GPU event has an invalid time interval"))
        start == stop && continue
        if window === nothing
            lo, hi = min(lo, start), max(hi, stop)
        elseif stop <= lo || start >= hi
            continue
        end
        key = (event.global_pid, event.device, event.context_id, event.stream_id)
        intervals = get!(() -> TimelineInterval[], lanes, key)
        push!(intervals, (start, stop, _category(event), event.operation))
    end

    isempty(lanes) ||
        isfinite(hi - lo) ||
        throw(ArgumentError("GPU trace span is too large"))
    return _render_timeline(lanes, lo, hi, width)
end

function _render_timeline(lanes, lo, hi, width)
    ordered = sort!(
        collect(keys(lanes));
        by=lane -> (
            coalesce(lane[1], typemax(Int64)),
            lane[2],
            coalesce(lane[3], typemax(Int64)),
            coalesce(lane[4], typemax(Int64)),
        ),
    )
    stacked = map(lane -> _timeline_stack(lanes[lane]), ordered)
    heights = [max(43, 14 + 21 * count) for (_, count) in stacked]
    top, left, right = 72, 184, width - 24
    bottom = top + sum(heights)
    height = isempty(lanes) ? 112 : bottom + 52
    span = hi - lo

    io = IOBuffer()
    println(
        io,
        """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height" role="img" aria-label="CUDA GPU timeline">""",
    )
    println(io, """<g font-family="system-ui, sans-serif">""")
    _timeline_rect(io, 0, 0, width, height, "#ffffff")
    _timeline_text(io, 18, 32, "CUDA GPU timeline"; size=20, weight=650)
    if isempty(lanes)
        _timeline_text(io, 18, 72, "No CUDA GPU activity in the time range.")
    else
        scale, units = _timeline_units(span)
        origin_scale, origin_units = _timeline_units(abs(lo))
        origin = round(lo / origin_scale; sigdigits=8)
        _timeline_text(
            io, 18, 54, "Window starts at $origin $origin_units"; color="#475569"
        )
        _timeline_rect(io, right - 130, 20, 10, 10, KERNEL_COLOR; radius=2)
        _timeline_text(io, right - 115, 30, "Kernel"; size=11)
        _timeline_rect(io, right - 67, 20, 10, 10, MEMORY_COLOR; radius=2)
        _timeline_text(io, right - 52, 30, "Memory"; size=11)

        y = top
        for (i, lane_height) in enumerate(heights)
            shade = isodd(i) ? "#f1f5f9" : "#f8fafc"
            _timeline_rect(io, 12, y, right - 12, lane_height, shade)
            y += lane_height
        end
        ticks = min(6, max(3, (right - left) ÷ 85))
        for i in 0:ticks
            x = round(left + (right - left) * (i / ticks); digits=2)
            label = string(round(span / scale * (i / ticks); sigdigits=3))
            anchor = if i == 0
                "start"
            elseif i == ticks
                "end"
            else
                "middle"
            end
            println(
                io,
                """<path d="M $x $top V $bottom" fill="none" stroke="#cbd5e1" stroke-width="1"/>""",
            )
            _timeline_text(io, x, bottom + 17, label; size=11, anchor)
        end
        _timeline_text(
            io,
            (left + right) / 2,
            bottom + 39,
            "Time from window start ($units)";
            anchor="middle",
        )

        y = top
        for (lane, lane_height, (layers, _)) in zip(ordered, heights, stacked)
            _render_timeline_lane(io, lane, lanes[lane], layers, y, left, right, lo, hi)
            y += lane_height
        end
    end
    println(io, "</g></svg>")
    return GPUTimeline(String(take!(io)))
end

function _render_timeline_lane(io, lane, intervals, layers, y, left, right, lo, hi)
    global_pid, device, context, stream = lane
    pid = ismissing(global_pid) ? "—" : string((global_pid >> 24) & Int64(0xffffff))
    label = "PID $pid · Ctx $(coalesce(context, "—")) · Stream $(coalesce(stream, "—"))"
    lane_details = ismissing(global_pid) ? label : "$label · Process key $global_pid"
    device = isempty(device) ? "Unknown GPU" : device
    println(
        io,
        "<g><title>$(_timeline_escape(device)) — $(_timeline_escape(lane_details))</title>",
    )
    _timeline_text(io, 20, y + 17, _timeline_label(device, 22); weight=600)
    _timeline_text(io, 20, y + 33, _timeline_label(label, 25); size=10, color="#475569")
    println(io, "</g>")

    span = hi - lo
    for ((start, stop, category, operation), layer) in zip(intervals, layers)
        x = left + (right - left) * ((max(lo, start) - lo) / span)
        stop_x = left + (right - left) * ((min(hi, stop) - lo) / span)
        bar_width = max(0.0, stop_x - x)
        bar_y = y + 7 + (layer - 1) * 21
        color = category == CUDA_KERNEL ? KERNEL_COLOR : MEMORY_COLOR
        title = "$operation — start $(start) ns, duration $(stop - start) ns — $device — $lane_details"
        println(io, "<g><title>$(_timeline_escape(title))</title>")
        visible_width = min(right - x, max(1.0, bar_width))
        _timeline_rect(io, x, bar_y, max(0.0, visible_width), 17, color; radius=2)
        if bar_width >= 42
            text = _timeline_label(operation, floor(Int, (bar_width - 10) / 7))
            _timeline_text(io, x + 5, bar_y + 12, text; size=11, color="#ffffff")
        end
        println(io, "</g>")
    end
end
