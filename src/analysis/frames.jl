export cpu_frames, gfx_api_analysis, gfx_frame_analysis, gfx_hotspot

"CPU frame between adjacent presentation markers for one packed process."
struct CpuFrame <: ReportRow
    global_pid::Int64
    pid::Int64
    frame_id::Int
    start_time::IntegerNanosecond
    end_time::IntegerNanosecond
    duration::IntegerNanosecond
    source::Symbol
    slowest_rank::Union{Missing,Int}
end

const PRESENT_APIS = (
    vulkan=(:VULKAN_API, r"^vkQueuePresent(KHR)?$"),
    dxgi=(:DXGI_API, r"^IDXGISwapChain([1-4]::Present1?|::Present)$"),
    opengl=(:OPENGL_API, r"^(SwapBuffers|glXSwapBuffers(MscOML)?|eglSwapBuffers)$"),
)

_frame_process(row) = _int_field(row, :globalTid) & ~ID_MASK
const FrameMarkers = Dict{Tuple{Int64,Symbol,Int64},Vector{Int64}}

function _nvtx_markers!(markers, source, strings)
    domains = Set{Tuple{Int64,Int64}}()
    events = Tuple{Int64,Int64,Bool,Int64,Union{Missing,Int64}}[]
    for row in _table(source, :NVTX_EVENTS; optional=true)
        process = _frame_process(row)
        domain = _int_field(row, :domainId)
        start = _int_field(row, :start)
        any(ismissing, (process, domain, start)) && continue
        label = _field(row, :text, get(strings, _int_field(row, :textId), ""))
        if label == "Application Present Request"
            push!(domains, (process, domain))
        else
            reflex = label == "[Reflex marker 5] Present" || startswith(label, "Present -")
            push!(events, (process, domain, reflex, start, _int_field(row, :end)))
        end
    end
    for (process, domain, reflex, start, stop) in events
        if (process, domain) in domains
            push!(
                get!(Vector{Int64}, markers, (process, :application, domain)),
                coalesce(stop, start),
            )
        end
        if reflex
            push!(
                get!(Vector{Int64}, markers, (process, :reflex, domain)),
                coalesce(stop, start),
            )
        end
    end
end

function _etw_markers!(markers, source, strings)
    providers = Dict{Int64,Symbol}()
    for row in _table(source, :GENERIC_EVENT_TYPES; optional=true)
        get(strings, _int_field(row, :etwTaskNameId), "") == "Present" || continue
        provider = get(strings, _int_field(row, :etwProviderNameId), "")
        id = _int_field(row, :typeId)
        ismissing(id) && continue
        if provider == "Microsoft-Windows-DxgKrnl"
            providers[id] = :dxgkrnl
        elseif provider == "Microsoft-Windows-DXGI" && _int_field(row, :etwEventId) === 43
            providers[id] = :dxgi_stop
        end
    end
    isempty(providers) && return nothing
    for row in _table(source, :ETW_EVENTS; optional=true)
        kind = get(providers, _int_field(row, :typeId), missing)
        process = _frame_process(row)
        time = _int_field(row, :timestamp)
        any(ismissing, (kind, process, time)) && continue
        push!(get!(Vector{Int64}, markers, (process, kind, 0)), time)
    end
end

const FrameSpan = Tuple{Int64,Int64,Symbol}

function _frame_spans(markers, dx12)
    spans = Dict{Int64,Dict{Symbol,Vector{FrameSpan}}}()
    for ((process, kind, _), times) in markers
        sort!(times)
        kind in (:dxgkrnl, :dxgi_stop) && unique!(times)
        length(times) >= 2 || continue
        groups = get!(Dict{Symbol,Vector{FrameSpan}}, spans, process)
        intervals = get!(Vector{FrameSpan}, groups, kind)
        offset = kind in (:application, :reflex) ? 0 : 1
        for i in 2:length(times)
            push!(intervals, (times[i - 1] + offset, times[i] + offset - 1, kind))
        end
    end
    result = CpuFrame[]
    for process in sort!(collect(keys(spans)))
        groups = spans[process]
        preferred = process in dx12 ? (:dxgi, :vulkan) : (:vulkan, :dxgi)
        priority = (:application, :reflex, preferred..., :opengl, :dxgkrnl, :dxgi_stop)
        chosen = first(kind for kind in priority if haskey(groups, kind))
        intervals = groups[chosen]
        if chosen == :application && haskey(groups, :reflex)
            lo, hi = minimum(first, intervals), maximum(t -> t[2], intervals)
            for (a, b, kind) in groups[:reflex]
                a < lo && push!(intervals, (a, min(b, lo - 1), kind))
                b > hi && push!(intervals, (max(a, hi + 1), b, kind))
            end
        end
        sort!(intervals)
        ranks = invperm(sortperm(intervals; by=t -> t[1] - t[2]))
        for (id, (a, b, kind)) in enumerate(intervals)
            rank = b > a ? ranks[id] : missing
            pid = (process >> 24) & ID_MASK
            push!(
                result, CpuFrame(process, pid, id, a * ns, b * ns, (b - a) * ns, kind, rank)
            )
        end
    end
    return result
end

"""
    cpu_frames(source)

Build one-based CPU frame IDs per packed process in an exported report. NVTX
application domains take priority, with Reflex markers extending coverage.
Otherwise use Vulkan, DXGI or OpenGL Present calls resolved through StringIds
(DXGI first for processes with DX12_WORKLOAD), then ETW DxgKrnl or DXGI Stop.
NVTX markers start frames. API and ETW markers end frames. Bounds are inclusive,
duration is end minus start, and nonpositive durations have no slowest rank.
"""
function cpu_frames(source)
    strings = _strings(source)
    markers = FrameMarkers()
    _nvtx_markers!(markers, source, strings)
    _etw_markers!(markers, source, strings)
    for (kind, (table, pattern)) in pairs(PRESENT_APIS)
        for row in _table(source, table; optional=true)
            occursin(pattern, get(strings, _int_field(row, :nameId), "")) || continue
            process, time = _frame_process(row), _int_field(row, :end)
            (ismissing(process) || ismissing(time)) && continue
            push!(get!(Vector{Int64}, markers, (process, kind, 0)), time)
        end
    end
    dx12 = Set(
        skipmissing(
            _frame_process(row) for row in _table(source, :DX12_WORKLOAD; optional=true)
        ),
    )
    return _frame_spans(markers, dx12)
end

function _select_frame(frames, pid, id)
    matches = filter(f -> f.frame_id == id && (isnothing(pid) || f.pid == pid), frames)
    length(matches) == 1 ||
        throw(ArgumentError("expected one matching frame, check pid and frame"))
    return only(matches)
end

"Duration statistics for one API function or GPU workload."
struct GraphicsCallSummary <: ReportRow
    api::Symbol
    global_pid::Union{Missing,Int64}
    pid::Union{Missing,Int64}
    operation::String
    instances::Int
    total_time::IntegerNanosecond
    average_time::Nanosecond
    min_time::IntegerNanosecond
    median_time::Nanosecond
    p95_time::Nanosecond
    p99_time::Nanosecond
    max_time::IntegerNanosecond
    frame_id::Union{Missing,Int}
    in_frame_time::Union{Missing,IntegerNanosecond}
    frame_fraction::Union{Missing,Float64}
end

"One graphics call and its gap from the preceding call to this function on the same thread."
struct GraphicsCall <: ReportRow
    api::Symbol
    global_tid::Int64
    operation::String
    start_time::IntegerNanosecond
    end_time::IntegerNanosecond
    gap::Union{Missing,IntegerNanosecond}
    chain_id::Int
end

"Session occupancy and longest chain of calls to one function on one thread."
struct GraphicsTimeline <: ReportRow
    api::Symbol
    global_tid::Int64
    operation::String
    instances::Int
    start_time::IntegerNanosecond
    end_time::IntegerNanosecond
    covered_time::IntegerNanosecond
    occupancy::Union{Missing,Float64}
    min_gap::Union{Missing,IntegerNanosecond}
    median_gap::Union{Missing,Nanosecond}
    back_to_back::Int
    longest_run::Int
    run_start::IntegerNanosecond
    run_end::IntegerNanosecond
end

const GraphicsKey = Tuple{Symbol,Union{Missing,Int64},String}
const GraphicsGroups = Dict{GraphicsKey,Vector{Tuple{Int64,Int64}}}
const GRAPHICS_FAMILIES = (
    dx12=(:DX12_API, :DX12_WORKLOAD, (41,)),
    vulkan=(:VULKAN_API, :VULKAN_WORKLOAD, (53, 66)),
    opengl=(:OPENGL_API, :OPENGL_WORKLOAD, ()),
)

function _graphics_calls(source, api, pid, frame, strings, workload)
    groups = GraphicsGroups()
    for (kind, (cpu, gpu, classes)) in pairs(GRAPHICS_FAMILIES)
        api in (:all, kind) || continue
        for row in _table(source, workload ? gpu : cpu; optional=true)
            if !workload && !isempty(classes)
                coalesce(_int_field(row, :eventClass) in classes, false) || continue
            end
            tid = _int_field(row, :globalTid)
            isnothing(pid) || (!ismissing(tid) && (tid >> 24) & ID_MASK == pid) || continue
            isnothing(frame) || isequal(tid & ~ID_MASK, frame.global_pid) || continue
            start, stop = _int_field(row, :start), _int_field(row, :end)
            id = _int_field(row, :nameId)
            any(ismissing, (start, stop, id)) && continue
            stop < start && continue
            key = (kind, tid, get(strings, id, "nameId=$id"))
            push!(get!(Vector{Tuple{Int64,Int64}}, groups, key), (start, stop))
        end
    end
    return groups
end

function _call_stats(groups, frame=nothing)
    processes = GraphicsGroups()
    for ((api, tid, name), events) in groups
        key = (api, tid & ~ID_MASK, name)
        append!(get!(Vector{Tuple{Int64,Int64}}, processes, key), events)
    end
    result = GraphicsCallSummary[]
    for ((api, process, name), events) in processes
        clipped = fraction = id = missing
        if !isnothing(frame)
            a, b = ustrip(frame.start_time), ustrip(frame.end_time)
            filter!(e -> e[1] <= b && e[2] >= a, events)
            isempty(events) && continue
            clipped = sum(e -> max(0, min(e[2], b) - max(e[1], a)), events)
            fraction = b > a ? clipped / (b - a) : missing
            id = frame.frame_id
        end
        times = [stop - start for (start, stop) in events]
        mid, p95, p99 = quantile!(times, [0.5, 0.95, 0.99])
        push!(
            result,
            GraphicsCallSummary(
                api,
                process,
                ismissing(process) ? missing : (process >> 24) & ID_MASK,
                name,
                length(times),
                sum(times) * ns,
                mean(times) * ns,
                minimum(times) * ns,
                mid * ns,
                p95 * ns,
                p99 * ns,
                maximum(times) * ns,
                id,
                clipped * ns,
                fraction,
            ),
        )
    end
    return sort!(result; by=r -> (-r.total_time, r.api, r.global_pid, r.operation))
end

function _call_chains(groups, threshold)
    calls, timeline = GraphicsCall[], GraphicsTimeline[]
    for ((api, tid, name), events) in groups
        ismissing(tid) && continue
        sort!(events)
        start = reach = events[1][1]
        gaps = Int64[]
        covered = 0
        chain = first_call = longest = 1
        run_start, run_end = first(events)
        for (i, (a, b)) in enumerate(events)
            gap = missing
            if i > 1
                gap = a - events[i - 1][2]
                push!(gaps, gap)
                if !(0 <= gap <= threshold)
                    chain += 1
                    first_call = i
                end
            end
            push!(calls, GraphicsCall(api, tid, name, a * ns, b * ns, gap * ns, chain))
            covered += max(0, b - max(a, reach))
            reach = max(reach, b)
            if i - first_call + 1 > longest
                longest = i - first_call + 1
                run_start, run_end = events[first_call][1], b
            end
        end
        push!(
            timeline,
            GraphicsTimeline(
                api,
                tid,
                name,
                length(events),
                start * ns,
                reach * ns,
                covered * ns,
                reach > start ? covered / (reach - start) : missing,
                isempty(gaps) ? missing : minimum(gaps) * ns,
                isempty(gaps) ? missing : median(gaps) * ns,
                length(events) - chain,
                longest,
                run_start * ns,
                run_end * ns,
            ),
        )
    end
    sort!(timeline; by=r -> (r.api, r.global_tid, r.operation))
    return sort!(calls; by=r -> (r.start_time, r.global_tid, r.api)), timeline
end

"""
    gfx_api_analysis(source; api=:all, pid=nothing, frame=nothing,
                     operation=nothing, gap_threshold=1000ns)

Analyze CPU API calls and GPU workloads in DX12, Vulkan and OpenGL export tables
with start, end, nameId and optional globalTid. Choose :dx12, :vulkan or :opengl.
CPU DX12 and Vulkan events require eventClass 41 and 53 or 66 respectively.
Frame summaries retain full durations of intersecting calls and sum clipped
durations separately, so concurrent calls can exceed a frame fraction of one.
Distributions always span the session. An exact or unique partial operation name
(case insensitive) selects CPU calls and adds session timelines for known threads.
Chains allow nonnegative gaps up to the supplied Unitful time.
"""
function gfx_api_analysis(
    source; api=:all, pid=nothing, frame=nothing, operation=nothing, gap_threshold=1000ns
)
    api == :all || haskey(GRAPHICS_FAMILIES, api) || throw(ArgumentError("unknown API"))
    gap_threshold isa Quantity && gap_threshold >= 0ns ||
        throw(ArgumentError("expected a nonnegative gap time"))
    selected = isnothing(frame) ? nothing : _select_frame(cpu_frames(source), pid, frame)
    strings = _strings(source)
    cpu = _graphics_calls(source, api, pid, selected, strings, false)
    gpu = _graphics_calls(source, api, pid, selected, strings, true)
    calls, timeline = GraphicsCall[], GraphicsTimeline[]
    if !isnothing(operation)
        query = lowercase(strip(operation))
        isempty(query) && throw(ArgumentError("empty operation name"))
        names = unique(last(k) for k in keys(cpu))
        matches = filter(n -> lowercase(n) == query, names)
        isempty(matches) && (matches = filter(n -> occursin(query, lowercase(n)), names))
        length(matches) == 1 || throw(ArgumentError("expected one matching API function"))
        filter!(p -> last(first(p)) == only(matches), cpu)
        calls, timeline = _call_chains(cpu, ustrip(ns, gap_threshold))
    end
    api_summary = _call_stats(cpu, selected)
    workload_summary = _call_stats(gpu, selected)
    api_distribution = isnothing(frame) ? copy(api_summary) : _call_stats(cpu)
    workload_distribution = isnothing(frame) ? copy(workload_summary) : _call_stats(gpu)
    for table in (api_distribution, workload_distribution)
        sort!(table; by=r -> r.p99_time, rev=true)
    end
    return (;
        api_summary,
        workload_summary,
        api_distribution,
        workload_distribution,
        calls,
        timeline,
        selected_frame=isnothing(selected) ? CpuFrame[] : [selected],
    )
end

"Per-process distribution of positive CPU frame durations."
struct FrameSummary <: ReportRow
    global_pid::Int64
    pid::Int64
    frame_count::Int
    valid_count::Int
    min_time::Union{Missing,IntegerNanosecond}
    median_time::Union{Missing,Nanosecond}
    p95_time::Union{Missing,Nanosecond}
    p99_time::Union{Missing,Nanosecond}
    max_time::Union{Missing,IntegerNanosecond}
    short_count::Int
    oscillation_fraction::Union{Missing,Float64}
    oscillating::Bool
    even_odd_difference::Bool
    slow_episodes::Int
end

"Contiguous group of at least three frames with sustained slow presentation."
struct SlowEpisode <: ReportRow
    global_pid::Int64
    first_frame::Int
    last_frame::Int
    slow_count::Int
    total_time::IntegerNanosecond
    baseline::Nanosecond
end

function _episodes!(episodes, process, times, middle)
    history = Int64[]
    baselines = zeros(length(times))
    slow = falses(length(times))
    for (i, t) in pairs(times)
        t > 0 || continue
        baselines[i] = isempty(history) ? middle : max(middle, median(history))
        slow[i] = t >= 1.8 * baselines[i]
        if !slow[i]
            length(history) == 240 && popfirst!(history)
            push!(history, t)
        end
    end
    first = 1
    for i in 1:(length(times) + 1)
        window = first:(i - 1)
        if i <= length(times)
            if slow[i]
                length(window) < 3 && continue
                times[i] <= 3 * median(view(times, window)) && continue
            elseif first < i && i < length(times) && slow[i + 1] && times[i] > 0
                # A short catch-up frame between slow presentations belongs to the run.
                times[i] < 0.5 * median(view(times, window)) && continue
            end
        end
        if length(window) >= 3
            push!(
                episodes,
                SlowEpisode(
                    process,
                    first,
                    i - 1,
                    count(view(slow, window)),
                    sum(view(times, window)) * ns,
                    median(view(baselines, window)) * ns,
                ),
            )
        end
        first = i <= length(times) && slow[i] ? i : i + 1
    end
end

_frame_difference(a, b) = abs(a - b) > max(5_000_000, min(a, b))

function _frame_summary(frames, episodes)
    process, pid = first(frames).global_pid, first(frames).pid
    times = [ustrip(f.duration) for f in frames]
    valid = filter(>(0), times)
    stats = (missing, missing, missing, missing, missing)
    fraction = missing
    short = 0
    before = length(episodes)
    if !isempty(valid)
        mid, p95, p99 = quantile!(valid, [0.5, 0.95, 0.99])
        stats = (minimum(valid) * ns, mid * ns, p95 * ns, p99 * ns, maximum(valid) * ns)
        short = count(<(mid / 2), valid)
        _episodes!(episodes, process, times, mid)
    end
    if length(valid) >= 4
        alternating = falses(length(times))
        for i in 2:(length(times) - 1)
            a, b, c = times[i - 1], times[i], times[i + 1]
            min(a, b, c) > 0 || continue
            if (a < b) != (b < c) && _frame_difference(a, b) && _frame_difference(b, c)
                alternating[(i - 1):(i + 1)] .= true
            end
        end
        fraction = count(alternating) / length(valid)
    end
    even = filter(>(0), times[2:2:end])
    odd = filter(>(0), times[1:2:end])
    parity =
        min(length(even), length(odd)) >= 2 && _frame_difference(median(even), median(odd))
    return FrameSummary(
        process,
        pid,
        length(times),
        length(valid),
        stats...,
        short,
        fraction,
        coalesce(fraction > 0.25, false),
        parity,
        length(episodes) - before,
    )
end

function _baseline_frame(frames, selected, strategy)
    id = selected.frame_id
    candidates = filter(f -> f.duration > 0ns, frames)
    if strategy in (:next, :previous)
        target = strategy == :next ? id + 1 : id - 1
        return filter(f -> f.frame_id == target, candidates)
    elseif strategy == :neighborhood_median
        filter!(f -> 0 < abs(f.frame_id - id) <= 5, candidates)
    elseif strategy != :session_median
        throw(ArgumentError("unknown baseline strategy"))
    end
    isempty(candidates) && return candidates
    mid = sort!([f.duration for f in candidates])[length(candidates) ÷ 2 + 1]
    filter!(f -> f.frame_id != id, candidates)
    isempty(candidates) && return candidates
    return [candidates[argmin([abs(f.duration - mid) for f in candidates])]]
end

"Confirmed scheduler time and CPU sample counts for a thread in a frame."
struct FrameThread <: ReportRow
    global_pid::Int64
    frame_id::Int
    global_tid::Int64
    on_cpu::Union{Missing,IntegerNanosecond}
    samples::Union{Missing,Int}
end

"Periodic CPU samples at a leaf function in one frame."
struct FrameSymbol <: ReportRow
    global_pid::Int64
    frame_id::Int
    global_tid::Int64
    library::Union{Missing,String}
    operation::Union{Missing,String}
    samples::Int
end

"Contiguous GPU counter samples matching a hotspot selection."
struct HotspotRegion <: ReportRow
    gpu_id::Int64
    frame_id::Int
    source::Symbol
    start_time::Nanosecond
    end_time::Nanosecond
    duration::Nanosecond
    total_value::Float64
end

function _frame_windows(frames::Vector{HotspotRegion}, pid)
    ordered = sort(frames; by=f -> f.start_time)
    return tid -> (isnothing(pid) || ((tid >> 24) & ID_MASK) == pid) ? ordered : ()
end

function _frame_windows(frames::Vector{CpuFrame}, pid)
    by_process = Dict{Int64,Vector{CpuFrame}}()
    for f in frames
        push!(get!(Vector{CpuFrame}, by_process, f.global_pid), f)
    end
    for windows in values(by_process)
        sort!(windows; by=f -> f.start_time)
    end
    return tid -> get(by_process, tid & ~ID_MASK, ())
end

function _frame_activity(source, frames; pid=nothing)
    threads, symbols = FrameThread[], FrameSymbol[]
    isempty(frames) && return (; threads, symbols)
    windows = _frame_windows(frames, pid)
    times = Dict{Tuple{Int64,Int},Int64}()
    samples = Dict{Tuple{Int64,Int},Int}()
    tables = _table_names(source)
    scheduled = :SCHED_EVENTS in tables
    if scheduled
        active = Dict{Tuple{Int64,Int64},Int}()
        last_switch = Dict{Int64,Int}()
        events = cpu_trace(source)
        for (i, e) in pairs(events)
            if ismissing(e.global_tid)
                filter!(p -> last(first(p)) != e.cpu, active)
                continue
            end
            key = (e.machine_id, e.cpu)
            if e.idle
                delete!(active, key)
                continue
            end
            previous = get(last_switch, e.global_tid, 0)
            last_switch[e.global_tid] = i
            if e.is_sched_in
                active[key] = i
                continue
            end
            entry = pop!(active, key, 0)
            entry > 0 && entry == previous || continue
            a, b = events[entry].start_time, e.start_time
            for f in windows(e.global_tid)
                f.start_time >= b && break
                duration = min(b, f.end_time) - max(a, f.start_time)
                duration > 0ns || continue
                k = (e.global_tid, f.frame_id)
                times[k] = get(times, k, 0) + ustrip(duration)
            end
        end
    end
    stacks = Dict{Int64,Tuple{Int64,Int}}()
    sampled = :COMPOSITE_EVENTS in tables
    for row in _table(source, :COMPOSITE_EVENTS; optional=true)
        _int_field(row, :cpuCycles) === 1 || continue
        tid = _int_field(row, :globalTid)
        id = _int_field(row, :id)
        t = _int_field(row, :start)
        any(ismissing, (tid, id, t)) && continue
        for f in windows(tid)
            f.start_time <= t * ns <= f.end_time || continue
            k = (tid, f.frame_id)
            samples[k] = get(samples, k, 0) + 1
            stacks[id] = k
            break
        end
    end
    for k in sort!(collect(union(keys(times), keys(samples))))
        tid, id = k
        push!(
            threads,
            FrameThread(
                tid & ~ID_MASK,
                id,
                tid,
                scheduled ? get(times, k, 0) * ns : missing,
                sampled ? get(samples, k, 0) : missing,
            ),
        )
    end
    counts = Dict{Tuple{Int64,Int,Union{Missing,Int64},Union{Missing,Int64}},Int}()
    if !isempty(stacks)
        strings = _strings(source)
        for row in _table(source, :SAMPLING_CALLCHAINS; optional=true)
            _int_field(row, :stackDepth) === 0 || continue
            pair = get(stacks, _int_field(row, :id), nothing)
            isnothing(pair) && continue
            k = (pair..., _int_field(row, :module), _int_field(row, :symbol))
            counts[k] = get(counts, k, 0) + 1
        end
        for ((tid, id, lib, sym), n) in counts
            push!(
                symbols,
                FrameSymbol(
                    tid & ~ID_MASK,
                    id,
                    tid,
                    get(strings, lib, missing),
                    get(strings, sym, missing),
                    n,
                ),
            )
        end
        sort!(
            symbols;
            by=r -> (
                r.global_pid,
                r.frame_id,
                -r.samples,
                r.global_tid,
                r.operation,
                r.library,
            ),
        )
    end
    return (; threads, symbols)
end

function _process_frames(source, pid)
    groups = Dict{Int64,Vector{CpuFrame}}()
    for f in cpu_frames(source)
        isnothing(pid) || f.pid == pid || continue
        push!(get!(Vector{CpuFrame}, groups, f.global_pid), f)
    end
    return groups
end

"""
    gfx_frame_analysis(source; pid=nothing, frame=nothing, baseline=:neighborhood_median)

Return CPU frames, process timing distributions, alternating frame patterns and
slow episodes. Slow frames take at least 1.8 times the larger of the session
median and the median of up to 240 recent normal frames. With a frame ID,
compare one process with a baseline from the nearest five frames on either side,
or use :session_median, :previous or :next. Thread times count matching
SCHED_EVENTS pairs. Leaf samples join COMPOSITE_EVENTS with cpuCycles = 1 to
SAMPLING_CALLCHAINS by id, resolving module and symbol via StringIds.
"""
function gfx_frame_analysis(
    source; pid=nothing, frame=nothing, baseline=:neighborhood_median
)
    groups = _process_frames(source, pid)
    frames, summary, episodes = CpuFrame[], FrameSummary[], SlowEpisode[]
    for process in sort!(collect(keys(groups)))
        append!(frames, groups[process])
        push!(summary, _frame_summary(groups[process], episodes))
    end
    sort!(episodes; by=r -> (r.global_pid, r.first_frame - r.last_frame, -r.total_time))
    selected_frame, baseline_frame, neighbors = CpuFrame[], CpuFrame[], CpuFrame[]
    if !isnothing(frame)
        f = _select_frame(frames, pid, frame)
        push!(selected_frame, f)
        process_frames = groups[f.global_pid]
        neighbors = filter(r -> abs(r.frame_id - frame) <= 5, process_frames)
        baseline_frame = _baseline_frame(process_frames, f, baseline)
    end
    activity = _frame_activity(source, vcat(selected_frame, baseline_frame))
    return (;
        frames, summary, episodes, selected_frame, baseline_frame, neighbors, activity...
    )
end

const HOTSPOT_COUNTERS = (
    gr_idle=("GR Active", "GR Active [Throughput %]"),
    bar1_reads=("PCIe Read Requests to BAR1", "PCIe Read Requests to BAR1 [Requests]"),
    bar1_writes=("PCIe Write Requests to BAR1", "PCIe Write Requests to BAR1 [Requests]"),
)

function _counter_regions(source, selection, gpu_id)
    names = HOTSPOT_COUNTERS[selection]
    regions = HotspotRegion[]
    idle = selection == :gr_idle
    selected_gpu = gpu_id
    active = false
    start = stop = 0.0ns
    total = 0.0
    for sample in gpu_metrics(source)
        sample.metric in names || continue
        isnothing(gpu_id) || sample.gpu_id == gpu_id || continue
        isnothing(selected_gpu) && (selected_gpu = sample.gpu_id)
        selected_gpu == sample.gpu_id ||
            throw(ArgumentError("specify gpu_id for multiple GPUs"))
        if idle ? iszero(sample.value) : sample.value >= 1
            active || (start = sample.timestamp)
            stop = sample.timestamp
            total += sample.value
            active = true
        elseif active
            id = length(regions) + 1
            push!(
                regions,
                HotspotRegion(
                    selected_gpu, id, selection, start, stop, stop - start, total
                ),
            )
            total = 0.0
            active = false
        end
    end
    if active
        id = length(regions) + 1
        push!(
            regions,
            HotspotRegion(selected_gpu, id, selection, start, stop, stop - start, total),
        )
    end
    return sort!(regions; by=r -> idle ? r.duration : r.total_value, rev=true)
end

"""
    gfx_hotspot(source; pid=nothing, limit=10, selection=:slowest, gpu_id=nothing)

Compare the longest positive-duration CPU frames per process (:slowest) or
evenly spaced frames by index (:periodic) with the median-duration frame.
Alternatively, use gpu_metrics to rank contiguous runs of zero GR Active
(:gr_idle) by elapsed time or runs of at least one BAR1 request (:bar1_reads,
:bar1_writes) by total requests. Specify gpu_id for multi-GPU counter traces.
Each GPU region spans its first and last matching sample. Its frame_id is
the chronological region number. These counters apply to the device, so pid
only filters the CPU activity associated with a region.

Return frames, baseline_frames and the thread and leaf sample tables described
in gfx_frame_analysis. A window selected twice contributes its activity once.
"""
function gfx_hotspot(source; pid=nothing, limit=10, selection=:slowest, gpu_id=nothing)
    limit isa Integer && limit > 0 ||
        throw(ArgumentError("expected a positive frame limit"))
    if haskey(HOTSPOT_COUNTERS, selection)
        regions = _counter_regions(source, selection, gpu_id)
        frames = regions[1:min(limit, end)]
        baseline_frames =
            isempty(regions) ? HotspotRegion[] : [regions[length(regions) ÷ 2 + 1]]
        activity = _frame_activity(
            source, unique(f -> f.frame_id, vcat(frames, baseline_frames)); pid
        )
        return (; frames, baseline_frames, activity...)
    end
    selection in (:slowest, :periodic) || throw(ArgumentError("unknown hotspot selection"))
    groups = _process_frames(source, pid)
    frames, baseline_frames = CpuFrame[], CpuFrame[]
    for process in sort!(collect(keys(groups)))
        valid = filter(f -> f.duration > 0ns, groups[process])
        isempty(valid) && continue
        n = length(valid)
        if selection == :periodic
            count = min(n, limit)
            for i in 0:(count - 1)
                push!(frames, valid[1 + n ÷ (2 * count) + (i * n) ÷ count])
            end
        end
        sort!(valid; by=f -> f.slowest_rank)
        selection == :slowest && append!(frames, valid[1:min(limit, end)])
        push!(baseline_frames, valid[n ÷ 2 + 1])
    end
    activity = _frame_activity(
        source, unique(f -> (f.global_pid, f.frame_id), vcat(frames, baseline_frames))
    )
    return (; frames, baseline_frames, activity...)
end
