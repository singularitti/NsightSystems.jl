export network_congestion, network_summary, network_traffic_map, network_map_aws
export nvlink_summary, storage_utilization_map

"An InfiniBand send-wait interval and its rate in device ticks per millisecond."
struct NetworkCongestion <: ReportRow
    start_time::Nanosecond
    end_time::Nanosecond
    duration::Nanosecond
    send_wait_rate::Float64
    guid::String
    device::Union{Missing,String}
end

"Sample statistics for a network or NVLink metric, optionally grouped by device."
Base.@kwdef struct LinkSummary <: ReportRow
    metric::String
    device::Union{Missing,String}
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

"One time-weighted rate in B/ms or ticks/ms for a network device."
struct NetworkTraffic <: ReportRow
    start_time::Nanosecond
    duration::Nanosecond
    guid::String
    device::String
    metric::String
    value::Float64
end

# Preserve the bit pattern of unsigned GUIDs stored as signed SQLite integers.
_network_guid(id) = string(id % UInt64; base=16)

function _network_interfaces(source, congestion)
    labels = Dict{Int64,String}()
    if congestion
        for row in _table(source, :ENUM_NET_DEVICE_ID)
            labels[_int_field(row, :id)] = _field(row, :label)
        end
    end
    interfaces = Dict{Int64,Tuple{String,String}}()
    for row in _table(source, :TARGET_INFO_NIC_INFO)
        name = if congestion
            get(labels, _int_field(row, :deviceId), missing)
        else
            _field(row, :name)
        end
        guid = _field(row, :GUID)
        (ismissing(name) || ismissing(guid)) && continue
        interfaces[_int_field(row, :nicId)] = (_network_guid(guid), name)
    end
    mapped = Dict{Int64,Tuple{String,String}}()
    for row in _table(source, :NIC_ID_MAP)
        nic = get(interfaces, _int_field(row, :nicId), nothing)
        isnothing(nic) || (mapped[_int_field(row, :globalId)] = nic)
    end
    return mapped
end

_network_metric_key(row) = (_int_field(row, :metricsListId), _int_field(row, :metricsIdx))

function _foreach_network_sample(f, source; congestion=false, hide_inactive=false)
    names = Dict{Tuple{Int64,Int64},String}()
    for row in _table(source, :TARGET_INFO_NETWORK_METRICS)
        name = _field(row, :name, "")
        if name == "IB: Send waits" || (
            !congestion &&
            occursin(r"^(IB|Eth|RoCE): (Bytes|Packets) (sent|received)$", name)
        )
            names[_network_metric_key(row)] = name
        end
    end

    found = false
    for key in (:NET_NIC_METRIC, :NET_IB_SWITCH_METRIC)
        table = _source_table(source, key)
        isnothing(table) && continue
        found = true
        nics = key == :NET_NIC_METRIC ? _network_interfaces(source, congestion) : nothing
        for row in rows(table)
            metric = get(names, _network_metric_key(row), nothing)
            isnothing(metric) && continue
            value = _field(row, :value)
            (ismissing(value) || !isfinite(value) || (hide_inactive && value <= 0)) &&
                continue
            id = _field(row, :globalId)
            ismissing(id) && continue
            if isnothing(nics)
                guid, device = _network_guid(id), missing
            else
                nic = get(nics, id, nothing)
                isnothing(nic) && continue
                guid, device = nic
            end
            start, duration = _export_timing(row)
            f(guid, device, metric, Float64(value), ustrip(start), ustrip(duration))
        end
    end
    found || throw(ArgumentError("report has no NIC or IB switch metrics"))
    return nothing
end

"""
    network_congestion(source; ticks_threshold=10_000)

List InfiniBand send-wait intervals strictly above `ticks_threshold` in ticks/ms
from `NET_NIC_METRIC` and `NET_IB_SWITCH_METRIC`. Return hexadecimal GUIDs,
NIC model labels from `ENUM_NET_DEVICE_ID` (missing for switches), and Unitful
times in chronological order. The duration of a tick depends on the device.
"""
function network_congestion(source; ticks_threshold=10_000)
    result = NetworkCongestion[]
    _foreach_network_sample(
        source; congestion=true
    ) do guid, label, _, value, start, duration
        if value > ticks_threshold
            push!(
                result,
                NetworkCongestion(
                    start * ns, (start + duration) * ns, duration * ns, value, guid, label
                ),
            )
        end
    end
    return sort!(result; by=row -> row.start_time)
end

const LinkGroup = Tuple{String,Union{Missing,String}}

function _link_summary(groups)
    result = LinkSummary[]
    for ((metric, device), values) in groups
        push!(result, LinkSummary(; metric, device, _sample_stats!(values)...))
    end
    return sort!(result; by=row -> (row.metric, row.device))
end

"""
    network_summary(source; per_device=false, hide_inactive=false)

Summarize InfiniBand, Ethernet and RoCE byte and packet metrics and InfiniBand
send waits. For each byte metric, report both the sampled rate in B/ms (suffix
`" rate"`) and estimated bytes per interval (rate times duration in ms).
Statistics give equal weight to each sample. Set `per_device=true` to split
by NIC name and GUID or by switch GUID. `hide_inactive=true` drops individual
nonpositive samples.
"""
function network_summary(source; per_device=false, hide_inactive=false)
    groups = Dict{LinkGroup,Vector{Float64}}()
    _foreach_network_sample(source; hide_inactive) do guid, name, metric, value, _, duration
        device = if per_device
            ismissing(name) ? "0x$guid" : "$name (0x$guid)"
        else
            missing
        end
        if occursin(": Bytes ", metric)
            push!(get!(Vector{Float64}, groups, (metric * " rate", device)), value)
            value *= duration / 1e6
        end
        return push!(get!(Vector{Float64}, groups, (metric, device)), value)
    end
    return _link_summary(groups)
end

"""
    nvlink_summary(source; per_gpu=false)

Summarize positive NVLink TX and RX request and response samples for user and
protocol data from [`gpu_metrics`](@ref). Combine names with and without the
`[Throughput %]` suffix. Set `per_gpu=true` to group by PCI bus location and
model name, keeping only GPUs identifiable in `TARGET_INFO_GPU`.
"""
function nvlink_summary(source; per_gpu=false)
    labels = Dict{Int64,String}()
    if per_gpu
        for row in _table(source, :TARGET_INFO_GPU)
            bus, name = _field(row, :busLocation), _field(row, :name)
            (ismissing(bus) || ismissing(name)) && continue
            labels[_int_field(row, :id)] = "$bus - $name"
        end
    end
    groups = Dict{LinkGroup,Vector{Float64}}()
    for sample in gpu_metrics(source)
        sample.value > 0 && startswith(sample.metric, "NVLink ") || continue
        metric = replace(sample.metric, r" \[Throughput %\]$" => "")
        occursin(r"^NVLink (TX|RX) (Requests|Responses) (User|Protocol) Data$", metric) ||
            continue
        device = get(labels, sample.gpu_id, missing)
        per_gpu && ismissing(device) && continue
        push!(get!(Vector{Float64}, groups, (metric, device)), sample.value)
    end
    return _link_summary(groups)
end

function _network_edges(bins, window, start, stop)
    bins isa Integer && bins > 0 || throw(ArgumentError("bins must be a positive integer"))
    if window !== nothing
        start, stop = _metric_window(window)
    elseif start >= stop
        return Float64[]
    end
    return range(Float64(start), Float64(stop); length=bins + 1)
end

"""
    network_traffic_map(source; bins=100, window=nothing, bytes_threshold=0,
                        hide_inactive=false)

Compute time-weighted byte rates (B/ms) and InfiniBand send waits (ticks/ms)
per device, metric and equal-width bin. Weight samples by overlap divided by
the full bin width. Gaps contribute zero. Use the observed traffic interval
or supply Unitful times `window=(start, stop)`. `bytes_threshold` excludes byte
samples below a rate in B/s. `hide_inactive=true` drops nonpositive samples.
"""
function network_traffic_map(
    source; bins=100, window=nothing, bytes_threshold=0, hide_inactive=false
)
    bytes_threshold >= 0 || throw(ArgumentError("bytes_threshold must be nonnegative"))
    groups = Dict{Tuple{String,String,String},Vector{Tuple{Int64,Int64,Float64}}}()
    first_start, last_stop = Inf, -Inf
    _foreach_network_sample(
        source; hide_inactive
    ) do guid, name, metric, value, start, duration
        occursin(": Packets ", metric) && return nothing
        stop = start + duration
        first_start = min(first_start, start)
        last_stop = max(last_stop, stop)
        occursin(": Bytes ", metric) && value < bytes_threshold / 1000 && return nothing
        key = (guid, coalesce(name, "IB Switch"), metric)
        return push!(
            get!(Vector{Tuple{Int64,Int64,Float64}}, groups, key), (start, stop, value)
        )
    end
    edges = _network_edges(bins, window, first_start, last_stop)
    result = NetworkTraffic[]
    isempty(edges) && return result
    totals = zeros(bins)
    for key in sort!(collect(keys(groups)))
        fill!(totals, 0.0)
        active = false
        for (start, stop, value) in groups[key]
            lo, hi = max(first(edges), start), min(last(edges), stop)
            lo < hi || continue
            active = true
            for i in searchsortedlast(edges, lo):(searchsortedfirst(edges, hi) - 1)
                totals[i] += value * (min(edges[i + 1], hi) - max(edges[i], lo))
            end
        end
        active || continue
        for i in eachindex(totals)
            width = edges[i + 1] - edges[i]
            width > 0 || throw(ArgumentError("bins are too narrow for the selected window"))
            push!(
                result, NetworkTraffic(edges[i] * ns, width * ns, key..., totals[i] / width)
            )
        end
    end
    return result
end

const AWS_RDMA_METRICS = (
    "rdma_read_bytes per second",
    "rdma_read_resp_bytes per second",
    "rdma_write_bytes per second",
    "rdma_write_recv_bytes per second",
)

"AWS RDMA sample means in B/s for one generic event type and time bin."
struct AwsNetworkTraffic <: ReportRow
    start_time::Nanosecond
    duration::Nanosecond
    type_id::Int64
    device_id::Int64
    read::Union{Missing,Float64}
    read_response::Union{Missing,Float64}
    write::Union{Missing,Float64}
    write_received::Union{Missing,Float64}
end

function _aws_network_samples(source)
    strings = _strings(source)
    types = Set(_int_field(row, :typeId) for row in _table(source, :GENERIC_EVENT_TYPES))
    fields = Dict{Tuple{Int64,Int64},Int}()
    for row in _table(source, :GENERIC_EVENT_TYPE_FIELDS)
        type_id = _int_field(row, :typeId)
        type_id in types || continue
        name = get(strings, _int_field(row, :fieldNameId), "")
        column = findfirst(==(name), AWS_RDMA_METRICS)
        isnothing(column) || (fields[(type_id, _int_field(row, :fieldIdx))] = column)
    end
    events = Dict{Int64,Tuple{Int64,Int64}}()
    selected = Set(first(key) for key in keys(fields))
    for row in _table(source, :GENERIC_EVENTS)
        type_id = _int_field(row, :typeId)
        type_id in selected || continue
        events[_int_field(row, :genericEventId)] = (type_id, _int_field(row, :timestamp))
    end
    samples = Dict{Tuple{Int64,Int64,Int},Float64}()
    for row in _table(source, :GENERIC_EVENT_DATA)
        event = get(events, _int_field(row, :genericEventId), nothing)
        isnothing(event) && continue
        column = get(fields, (first(event), _int_field(row, :fieldIdx)), nothing)
        isnothing(column) && continue
        for field in (:intVal, :uintVal, :floatVal, :doubleVal)
            value = _field(row, field)
            (ismissing(value) || !isfinite(value)) && continue
            key = (event..., column)
            samples[key] = max(get(samples, key, -Inf), value)
            break
        end
    end
    return samples
end

"""
    network_map_aws(source; bins=100, window=nothing)

Average AWS RDMA read, read response, write and write receive rates (B/s)
from numeric generic event fields. For each event type and metric, keep the
maximum at duplicate timestamps before averaging. The low byte of `type_id`
gives `device_id`. Return observed bins only. A counter absent across the
window is zero. A counter missing only in a particular bin is `missing`.

The default window spans the first through last sample. Supply Unitful
`window=(start, stop)` for a different extent or a single timestamp. Bins
include their right edge and the first bin includes the window start.
"""
function network_map_aws(source; bins=100, window=nothing)
    samples = _aws_network_samples(source)
    start, stop = isempty(samples) ? (Inf, -Inf) : extrema(key -> key[2], keys(samples))
    edges = _network_edges(bins, window, start, stop)
    result = AwsNetworkTraffic[]
    isempty(edges) && return result
    groups = Dict{Tuple{Int64,Int},Tuple{Vector{Float64},Vector{Int}}}()
    present = falses(length(AWS_RDMA_METRICS))
    for ((type_id, time, column), value) in samples
        first(edges) <= time <= last(edges) || continue
        bin = max(1, searchsortedfirst(edges, time) - 1)
        totals, counts = get!(groups, (type_id, bin)) do
            return zeros(length(present)), zeros(Int, length(present))
        end
        totals[column] += value
        counts[column] += 1
        present[column] = true
    end
    for (type_id, i) in sort!(collect(keys(groups)))
        totals, counts = groups[(type_id, i)]
        rates = ntuple(length(present)) do j
            present[j] || return 0.0
            return iszero(counts[j]) ? missing : totals[j] / counts[j]
        end
        width = edges[i + 1] - edges[i]
        push!(
            result,
            AwsNetworkTraffic(edges[i] * ns, width * ns, type_id, type_id & 0xff, rates...),
        )
    end
    return result
end

"Paired storage counters for a volume or S3 at a sample timestamp."
struct StorageSample <: ReportRow
    timestamp::Nanosecond
    scope::String
    metric::Symbol
    unit::String
    read::Float64
    write::Float64
end

function _storage_columns(scope, schema)
    if occursin("(GPFS)", scope)
        schema == "GPFS Volume Counters Group Schema" || return ()
        return (
            (:throughput, "B/s", "Read Throughput", "Write Throughput"),
            (:latency, "s", "Average Read Latency", "Average Write Latency"),
        )
    elseif occursin("(Lustre)", scope)
        if schema == "Traffic Quantity Counter Group Schema"
            return ((:traffic, "B", "Read Requests", "Write Requests"),)
        elseif schema == "Latency Counter Group Schema"
            return ((:latency, "s", "Read Latency", "Write Latency"),)
        end
    elseif schema == "Throughput Counter Group Schema"
        return ((:throughput, "B/s", "Read", "Write"),)
    elseif occursin("(NFS)", scope) && schema == "Latency Counter Group Schema"
        return ((:latency, "s", "Read RPC exe", "Write RPC exe"),)
    end
    return ()
end

const S3_COUNTERS = (
    (:throughput, "B/s", "Download Throughput", "Upload Throughput"),
    (:average_size, "B", "Avg Download Size", "Avg Upload Size"),
)

function _storage_metadata(source, table, id, label)
    names = Dict{Tuple{Int64,Int64},String}()
    for row in _table(source, table; optional=true)
        isequal(_int_field(row, :domainId), 0) || continue
        pid = _int_field(row, :globalPid)
        index = _int_field(row, id)
        name = _field(row, label)
        any(ismissing, (pid, index, name)) && continue
        names[(pid, index)] = name
    end
    return names
end

# Sample tables in merged exports can be shared between processes. Unresolved
# mappings also count when deciding whether a physical table is ambiguous.
function _storage_tables(source)
    scopes = _storage_metadata(source, :NVTX_SCOPES, :scopeId, :path)
    schemas = _storage_metadata(source, :NVTX_PAYLOAD_SCHEMAS, :schemaId, :name)
    mappings = Dict{Symbol,Tuple{String,String}}()
    s3 = Set{Tuple{Symbol,String}}()
    for row in _table(source, :NVTX_COUNTER_GROUPS)
        table = _field(row, :samplesTable)
        ismissing(table) && continue
        key = Symbol(table)
        scope_id = _int_field(row, :scopeId)
        if isequal(scope_id, 0)
            name = _field(row, :name, "")
            if any(pair -> name == pair[3] || name == pair[4], S3_COUNTERS)
                push!(s3, (key, name))
            end
        end
        isequal(_int_field(row, :domainId), 0) || continue
        pid = _int_field(row, :globalPid)
        scope = get(scopes, (pid, scope_id), "")
        schema = get(schemas, (pid, _int_field(row, :schemaId)), "")
        mapping = (scope, schema)
        mappings[key] = get(mappings, key, mapping) == mapping ? mapping : ("", "")
    end
    return mappings, s3
end

"""
    storage_utilization_map(source)

Read positive read/write activity from NVTX counter groups. Return timestamped
samples of local disk and NFS throughput, NFS and Lustre latency, Lustre traffic,
GPFS throughput and latency, and S3 throughput and average transfer size.
The `unit` field gives B/s, s or B for each metric. S3 downloads appear as
reads and uploads as writes, retaining separate samples.

Resolve default-domain `Mounts/` scopes and schemas within each process.
Read each physical table once per counter and omit missing or ambiguously
mapped mount tables. The result covers one report and omits hostname metadata.
"""
function storage_utilization_map(source)
    mappings, s3 = _storage_tables(source)
    result = StorageSample[]
    for (table, (path, schema)) in mappings
        startswith(path, "Mounts/") || continue
        columns = _storage_columns(path, schema)
        isempty(columns) && continue
        scope = last(split(path, '/'))
        for row in _table(source, table; optional=true)
            for (metric, unit, read_name, write_name) in columns
                read = _field(row, Symbol(read_name))
                write = _field(row, Symbol(write_name))
                (ismissing(read) || ismissing(write)) && continue
                (read > 0 || write > 0) || continue
                time = _int_field(row, :timestamp) * ns
                push!(result, StorageSample(time, scope, metric, unit, read, write))
            end
        end
    end
    for (table, name) in s3
        for (metric, unit, download, upload) in S3_COUNTERS
            name in (download, upload) || continue
            for row in _table(source, table; optional=true)
                value = _field(row, Symbol(name), 0)
                value > 0 || continue
                read, write = name == download ? (value, 0) : (0, value)
                time = _int_field(row, :timestamp) * ns
                push!(result, StorageSample(time, "S3", metric, unit, read, write))
            end
        end
    end
    return sort!(
        result; by=row -> (row.timestamp, row.scope, row.metric, row.read, row.write)
    )
end
