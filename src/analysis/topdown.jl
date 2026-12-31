export nvtx_cpu_topdown, NvtxCpuTopdown

const ARM_SLOT_WIDTHS = (;
    Symbol("Neoverse-V2") => 8, Symbol("Cortex-A725") => 5, Symbol("Cortex-X925") => 10
)

"One Arm CPU performance metric for a representative NVTX push/pop range."
Base.@kwdef struct NvtxCpuTopdown <: ReportRow
    "Domain and label of the range"
    operation::String
    "Domain-qualified names from the root range through this range"
    callstack::Vector{String}
    "Packed thread identifier"
    global_tid::Int64
    "One-based NVTX_EVENTS row selected for this metric"
    range_id::Int
    "Number of ranges on this thread with the same call stack"
    instances::Int
    "Wall time of the selected range"
    duration::IntegerNanosecond
    "Time scheduled on CPUs of the indicated model within this range"
    cpu_time::IntegerNanosecond
    "Arm core model"
    core::String
    "Minimum effective sample count across counters, taking each counter's best CPU"
    samples::Float64
    "Arm metric identifier, e.g. IPC, RETIRING or L1D_CACHE_MPKI"
    metric::String
    "Metric value in the indicated unit"
    value::Float64
    "Unit of the metric, with percentages scaled by 100"
    unit::String
end

function _arm_cores(source)
    cores = Dict{Int64,String}()
    for row in _table(source, :TARGET_INFO_SYSTEM_ENV)
        isequal(_field(row, :name), "ArmCores") || continue
        text = _required(_field(row, :value), "ArmCores value")
        # Accept single-quoted keys and values without evaluating report text.
        data = try
            JSON.parse(occursin('"', text) ? text : replace(text, '\'' => '"'))
        catch err
            err isa InterruptException && rethrow()
            throw(ArgumentError("invalid ArmCores metadata"))
        end
        data isa AbstractDict && get(data, "ArmCores", nothing) isa AbstractVector ||
            throw(ArgumentError("expected an ArmCores array"))
        for item in data["ArmCores"]
            item isa AbstractDict || throw(ArgumentError("invalid ArmCores entry"))
            id = get(item, "Id", nothing)
            series = get(item, "Series", nothing)
            model = get(item, "Model", nothing)
            id isa Union{Integer,AbstractString} &&
            series isa AbstractString &&
            model isa Union{Integer,AbstractString} ||
                throw(ArgumentError("expected ArmCores Id, Series and Model"))
            cpu = _int(id)
            name = if startswith(series, "Cortex")
                "Cortex-$(series[7:end])$model"
            else
                "$series-$model"
            end
            get(cores, cpu, name) == name ||
                throw(ArgumentError("conflicting Arm core models for CPU $cpu"))
            cores[cpu] = name
        end
    end
    supported = string.(keys(ARM_SLOT_WIDTHS))
    filter!(pair -> last(pair) in supported, cores)
    isempty(cores) &&
        throw(ArgumentError("no supported ArmCores in TARGET_INFO_SYSTEM_ENV"))
    return cores
end

function _pmu_components(source)
    instances = Dict{Int64,Int64}()
    parents = Dict{Int64,Int64}()
    for row in _table(source, :TARGET_INFO_COMPONENT)
        id = _required(_int_field(row, :componentId), "componentId")
        cpu = _int_field(row, :instance)
        parent = _int_field(row, :parentId)
        ismissing(cpu) || (instances[id] = cpu)
        ismissing(parent) || (parents[id] = parent)
    end
    cpus = copy(instances)
    for (id, parent) in parents
        haskey(instances, parent) && get!(cpus, id, instances[parent])
    end
    return cpus
end

# Each counter on a logical CPU has its own series of (start, end, count) windows.
function _pmu_series(source, cores, vm)
    labels = _export_labels(source, :TARGET_INFO_PERF_METRIC, :name)
    components = _pmu_components(source)
    series = Dict{Int64,Dict{String,Vector{NTuple{3,Int64}}}}()
    for row in _table(source, :PERF_EVENT_SOC_OR_CPU_RAW_EVENT)
        _int_field(row, :vmId, vm) == vm || continue
        cpu = get(components, _int_field(row, :componentId), nothing)
        haskey(cores, cpu) || continue
        name = get(labels, _int_field(row, :eventId), nothing)
        count = _int_field(row, :count)
        (isnothing(name) || ismissing(count)) && continue
        start, duration = _export_timing(row)
        iszero(duration) && continue
        counters = get!(Dict{String,Vector{NTuple{3,Int64}}}, series, cpu)
        windows = get!(Vector{NTuple{3,Int64}}, counters, name)
        push!(windows, (ustrip(ns, start), ustrip(ns, start + duration), count))
    end
    for counters in values(series), (name, windows) in counters
        sort!(windows)
        for i in 2:length(windows)
            windows[i - 1][2] <= windows[i][1] ||
                throw(ArgumentError("overlapping PMU windows for $name on one CPU"))
        end
    end
    return series
end

function _topdown_ranges(source, thread_name)
    ranges = nvtx_push_pop_trace(source)
    thread(r) = r.global_pid | r.tid
    if !isnothing(thread_name)
        strings = _strings(source)
        tids = Set{Int64}()
        for row in _table(source, :ThreadNames)
            name = _resolve_label(_field(row, :nameId), strings)
            isequal(name, thread_name) && push!(tids, _int_field(row, :globalTid))
        end
        filter!(r -> thread(r) in tids, ranges)
    elseif length(unique(thread, ranges)) > 1
        filter!(r -> r.pid == r.tid, ranges)
    end
    labels = Dict(r.range_id => r.operation for r in ranges)
    groups = Dict{Tuple{Int64,Vector{String}},Vector{NvtxPushPop}}()
    for r in ranges
        stack = [labels[id] for id in r.range_stack]
        push!(get!(Vector{NvtxPushPop}, groups, (thread(r), stack)), r)
    end
    return groups
end

function _topdown_runs(events, cores)
    runs = Dict{Tuple{Int64,String},Vector{NTuple{3,Int64}}}()
    _foreach_cpu_run(events) do entry, event
        (entry.idle || !haskey(cores, entry.cpu)) && return nothing
        key = (entry.global_tid, cores[entry.cpu])
        run = (ustrip(ns, entry.start_time), ustrip(ns, event.start_time), entry.cpu)
        push!(get!(Vector{NTuple{3,Int64}}, runs, key), run)
        return nothing
    end
    return runs
end

# Both scheduling runs and per-counter windows are sorted and disjoint.
function _topdown_overlaps(f, windows, lo, hi)
    first_index = max(1, searchsortedlast(windows, (lo,); by=first))
    for i in first_index:length(windows)
        start, stop, value = windows[i]
        start >= hi && break
        left, right = max(lo, start), min(hi, stop)
        left < right && f(left, right, value, stop - start)
    end
    return nothing
end

function _topdown_cpu_time(r, runs)
    elapsed = Ref(Int64(0))
    _topdown_overlaps(
        runs, ustrip(ns, r.start_time), ustrip(ns, r.end_time)
    ) do lo, hi, _, _
        elapsed[] += hi - lo
        return nothing
    end
    return elapsed[]
end

function _topdown_counts(r, runs, series, names)
    counts = Dict{String,Float64}()
    samples = Dict{Tuple{Int64,String},Float64}()
    _topdown_overlaps(
        runs, ustrip(ns, r.start_time), ustrip(ns, r.end_time)
    ) do lo, hi, cpu, _
        haskey(series, cpu) || return nothing
        for (name, windows) in series[cpu]
            _topdown_overlaps(windows, lo, hi) do left, right, count, duration
                weight = (right - left) / duration
                counts[name] = get(counts, name, 0.0) + round(weight * count)
                key = (cpu, name)
                samples[key] = get(samples, key, 0.0) + weight
                return nothing
            end
        end
    end
    best = Dict(name => 0.0 for name in names)
    for ((_, name), n) in samples
        best[name] = max(best[name], n)
    end
    return counts, minimum(values(best))
end

function _arm_metrics(counts, core, cpu_time)
    counter(name) = get(counts, name, missing)
    cycles = counter("CPU_CYCLES")
    retired = counter("INST_RETIRED")
    spec = counter("INST_SPEC")
    slots = cycles * ARM_SLOT_WIDTHS[Symbol(core)]
    issued = 1 - counter("STALL_SLOT") / slots
    retire_rate = counter("OP_RETIRED") / counter("OP_SPEC")
    # On V2 the branch penalty is split over front and back ends. Cortex
    # accounts for the flush in the front end only.
    v2 = core == "Neoverse-V2"
    front = counter(v2 ? "BR_MIS_PRED" : "STALL_FRONTEND_FLUSH") / cycles
    back = v2 ? 3 * front : 0.0
    a725 = core == "Cortex-A725"
    branches = if a725
        counter("PC_WRITE_SPEC")
    else
        counter("BR_IMMED_SPEC") + counter("BR_INDIRECT_SPEC")
    end
    integer = counter("DP_SPEC") - (a725 ? counter("DSB_SPEC") : 0.0)
    sync = counter("ISB_SPEC") + counter("DSB_SPEC") + counter("DMB_SPEC")
    sve = counter("FP_SCALE_OPS_SPEC")
    fixed = counter("FP_FIXED_OPS_SPEC")
    metrics = Tuple{String,Float64,String}[]
    function emit(name, value, unit)
        if !ismissing(value) && isfinite(value)
            push!(metrics, (name, value, unit))
        end
        return nothing
    end

    percent(name, fraction) = emit(name, 100 * fraction, "%")
    emit("IPC", retired / cycles, "instructions/cycle")
    percent("RETIRING", issued * retire_rate)
    percent("BAD_SPECULATION", issued * (1 - retire_rate) + front + back)
    percent("BACKEND_BOUND", counter("STALL_SLOT_BACKEND") / slots - back)
    percent("FRONTEND_BOUND", counter("STALL_SLOT_FRONTEND") / slots - front)
    percent("BACKEND_STALLED_CYCLES", counter("STALL_BACKEND") / cycles)
    percent("FRONTEND_STALLED_CYCLES", counter("STALL_FRONTEND") / cycles)
    emit("SVE_GFLOPS", sve / cpu_time, "GFLOP/s")
    emit("NON_SVE_GFLOPS", fixed / cpu_time, "GFLOP/s")
    emit("GFLOPS", (sve + fixed) / cpu_time, "GFLOP/s")
    percent("LOAD_OP_PERCENT", counter("LD_SPEC") / spec)
    percent("STORE_OP_PERCENT", counter("ST_SPEC") / spec)
    percent("BRANCH_OP_PERCENT", branches / spec)
    percent("INT_OP_PERCENT", integer / spec)
    percent("SCALAR_FLOP_PERCENT", counter("VFP_SPEC") / spec)
    percent("SYNC_INST_PERCENT", sync / spec)
    percent("CRYPTO_OP_PERCENT", counter("CRYPTO_SPEC") / spec)
    percent("SVE_OP_PERCENT", counter("SVE_INST_SPEC") / spec)
    percent("ASE_OP_PERCENT", counter("ASE_SPEC") / spec)
    percent("SIMD_PERCENT", (counter("SVE_INST_SPEC") + counter("ASE_INST_SPEC")) / spec)
    percent("FP16_PERCENT", counter("FP_HP_SPEC") / spec)
    percent("FP32_PERCENT", counter("FP_SP_SPEC") / spec)
    percent("FP64_PERCENT", counter("FP_DP_SPEC") / spec)
    for mask in ("FULL", "PARTIAL", "EMPTY")
        emit("$(mask)_SVE_INST", counter("SVE_PRED_$(mask)_SPEC") / spec, "fraction")
    end
    for (prefix, misses, accesses, kind) in (
        ("L1D_CACHE", "L1D_CACHE_REFILL", "L1D_CACHE", "MISS"),
        ("L1I_CACHE", "L1I_CACHE_REFILL", "L1I_CACHE", "MISS"),
        ("L2_CACHE", "L2D_CACHE_REFILL", "L2D_CACHE", "MISS"),
        ("LL_CACHE_RD", "LL_CACHE_MISS_RD", "LL_CACHE_RD", "MISS"),
        ("L1D_TLB", "L1D_TLB_REFILL", "L1D_TLB", "MISS"),
        ("L1I_TLB", "L1I_TLB_REFILL", "L1I_TLB", "MISS"),
        ("L2_UNIFIED_TLB", "L2D_TLB_REFILL", "L2D_TLB", "MISS"),
        ("BR_MISPRED", "BR_MIS_PRED_RETIRED", "BR_RETIRED", ""),
        ("DTLB", "DTLB_WALK", "L1D_TLB", "WALK"),
        ("ITLB", "ITLB_WALK", "L1I_TLB", "WALK"),
    )
        ratio = counter(misses) / counter(accesses)
        suffix = isempty(kind) ? "RATIO" : "$(kind)_RATIO"
        emit("$(prefix)_$suffix", ratio, "ratio")
        emit("$(prefix)_MPKI", 1000 * counter(misses) / retired, "events/1000 instructions")
    end
    emit(
        "LL_CACHE_RD_HIT_RATIO",
        1 - counter("LL_CACHE_MISS_RD") / counter("LL_CACHE_RD"),
        "ratio",
    )
    return metrics
end

"""
    nvtx_cpu_topdown(source; min_pmu_samples_per_nvtx=3, select_nvtx_by=:auto,
                     thread_name=nothing)

Compute available Arm CPU metrics for NVTX push/pop ranges in one export.
Return one [`NvtxCpuTopdown`](@ref) per metric, call stack, thread and core
model. Supported cores are Neoverse-V2, Cortex-A725 and Cortex-X925. Neoverse-V2
front-end and back-end bound estimates are subject to erratum SDEN-2332927.

Supply `NVTX_EVENTS`, `SCHED_EVENTS`, the `ArmCores` entry of
`TARGET_INFO_SYSTEM_ENV`, `TARGET_INFO_COMPONENT`, `TARGET_INFO_PERF_METRIC`
and `PERF_EVENT_SOC_OR_CPU_RAW_EVENT` for a single machine and VM. With multiple
annotated threads the default selects main threads (TID equals PID). To select
a named thread supply `thread_name`, `ThreadNames` and `StringIds`.

For each call stack select the upper middle instance sorted by wall duration
(`:median_duration`) or scheduled time on this model (`:median_cpu_time`).
The default `:auto` uses scheduled time on heterogeneous CPUs and wall duration
otherwise. For a single export `:index` is equivalent to `:median_duration`.

Prorate each performance monitoring unit (PMU) counter by its overlap with
the range and each matched CPU run of the same thread. Round each contribution
to the nearest count. Each counter collected on this model must cover at least
`min_pmu_samples_per_nvtx` equivalent samples on one logical CPU. Omit metrics
with unavailable operands or zero denominators. A counter with a recorded
value of zero still contributes to sample coverage.
"""
function nvtx_cpu_topdown(
    source; min_pmu_samples_per_nvtx=3, select_nvtx_by=:auto, thread_name=nothing
)
    min_pmu_samples_per_nvtx isa Integer && min_pmu_samples_per_nvtx > 0 ||
        throw(ArgumentError("min_pmu_samples_per_nvtx must be a positive integer"))
    select_nvtx_by in (:auto, :index, :median_duration, :median_cpu_time) ||
        throw(ArgumentError("unknown NVTX selection strategy"))
    result = NvtxCpuTopdown[]
    cores = _arm_cores(source)
    groups = _topdown_ranges(source, thread_name)
    isempty(groups) && return result
    events = cpu_trace(source)
    machines = Set(tid >>> 48 for (tid, _) in keys(groups))
    for event in events
        ismissing(event.machine_id) || push!(machines, event.machine_id)
    end
    length(machines) == 1 ||
        throw(ArgumentError("CPU topdown requires a single machine and VM"))
    series = _pmu_series(source, cores, only(machines) & 0xff)
    runs = _topdown_runs(events, cores)
    models = unique(values(cores))
    by_cpu =
        select_nvtx_by == :median_cpu_time ||
        (select_nvtx_by == :auto && length(models) > 1)
    for core in models
        names = Set(
            name for (cpu, counters) in series if cores[cpu] == core for
            name in keys(counters)
        )
        isempty(names) && continue
        for ((global_tid, callstack), ranges) in groups
            key = (global_tid, core)
            haskey(runs, key) || continue
            intervals = runs[key]
            times = [_topdown_cpu_time(r, intervals) for r in ranges]
            order = sortperm(by_cpu ? times : getproperty.(ranges, :duration))
            i = order[length(order) ÷ 2 + 1]
            iszero(times[i]) && continue
            r = ranges[i]
            counts, samples = _topdown_counts(r, intervals, series, names)
            samples >= min_pmu_samples_per_nvtx || continue
            for (metric, value, unit) in _arm_metrics(counts, core, times[i])
                push!(
                    result,
                    NvtxCpuTopdown(;
                        operation=r.operation,
                        callstack,
                        global_tid,
                        range_id=r.range_id,
                        instances=length(ranges),
                        duration=r.duration,
                        cpu_time=times[i] * ns,
                        core,
                        samples,
                        metric,
                        value,
                        unit,
                    ),
                )
            end
        end
    end
    return sort!(result; by=row -> (row.range_id, row.core, row.metric))
end
