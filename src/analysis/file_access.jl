export file_access_summary, s3_access_summary

"Read and write counters for one OS runtime file access descriptor."
Base.@kwdef struct FileAccessSummary <: ReportRow
    file_access_id::Int64
    file_path::Union{Missing,String}
    opened_at::Union{Missing,IntegerNanosecond}
    closed_at::Union{Missing,IntegerNanosecond}
    pid::Union{Missing,Int64}
    process_name::Union{Missing,String}
    thread_ids::Vector{Int64}
    mpi_rank::Union{Missing,Int64}
    machine_name::Union{Missing,String}
    total_read_ops::Int
    total_read_bytes::Int64
    total_write_ops::Int
    total_write_bytes::Int64
end

"Access and transfer counters for one S3 object across all processes."
Base.@kwdef struct S3AccessSummary <: ReportRow
    bucket::String
    key::String
    pid::Int64
    process_name::Union{Missing,String}
    thread_ids::Vector{Int64}
    mpi_rank::Union{Missing,Int64}
    machine_name::Union{Missing,String}
    total_access_count::Int
    total_download_ops::Int
    total_download_bytes::Int64
    total_upload_ops::Int
    total_upload_bytes::Int64
end

function _access_metadata(source)
    names = Dict{Int64,String}()
    ranks = Dict{Int64,Int64}()
    machine_name = missing
    for row in _table(source, :PROCESSES; optional=true)
        pid, name = _int_field(row, :pid), _field(row, :name)
        ismissing(pid) || ismissing(name) || (names[pid] = name)
    end
    for row in _table(source, :MPI_RANKS; optional=true)
        thread, rank = _int_field(row, :globalTid), _int_field(row, :rank)
        ismissing(thread) || ismissing(rank) || (ranks[(thread >> 24) & ID_MASK] = rank)
    end
    for row in _table(source, :TARGET_INFO_SYSTEM_ENV; optional=true)
        if _field(row, :name, "") == "Hostname"
            machine_name = _field(row, :value)
            break
        end
    end
    return (; names, ranks, machine_name)
end

Base.@kwdef mutable struct AccessCounts
    threads::Set{Int64} = Set{Int64}()
    accesses::Int = 0
    reads::Int = 0
    read_bytes::Int64 = 0
    writes::Int = 0
    write_bytes::Int64 = 0
end

function _count_access!(counts, tid, kind, bytes)
    ismissing(tid) || push!(counts.threads, tid)
    counts.accesses += 1
    if kind === :read
        counts.reads += 1
        counts.read_bytes += bytes
    elseif kind === :write
        counts.writes += 1
        counts.write_bytes += bytes
    end
    return nothing
end

"""
    file_access_summary(source)

Summarize OS runtime file I/O by `fileAccessId` using `OSRT_FILE_ACCESS_DESCRIPTORS`
and `OSRT_FILE_ACCESS_EVENTS`. Numeric event types require
`ENUM_OSRT_FILE_ACCESS_EVENT_TYPE`. Only descriptors with events appear.
All events contribute thread IDs. Only Read and Write events contribute to
the counters, with zero for absent directions and missing byte counts.
Opening and closing times carry nanosecond units. This summary omits
per-event NVTX correlations and diagnostic messages.
"""
function file_access_summary(source)
    labels = _export_labels(source, :ENUM_OSRT_FILE_ACCESS_EVENT_TYPE, :name)
    groups = Dict{Int64,AccessCounts}()
    for row in _table(source, :OSRT_FILE_ACCESS_EVENTS)
        id = _required(_int_field(row, :fileAccessId), "fileAccessId")
        name = _resolve_label(_field(row, :eventType), labels)
        _required(name, "eventType from ENUM_OSRT_FILE_ACCESS_EVENT_TYPE")
        kind = if name == "Read"
            :read
        elseif name == "Write"
            :write
        else
            :other
        end
        counts = get!(AccessCounts, groups, id)
        _count_access!(
            counts, _int_field(row, :threadId), kind, _int_field(row, :bytesProcessed, 0)
        )
    end

    metadata = _access_metadata(source)
    result = FileAccessSummary[]
    for row in _table(source, :OSRT_FILE_ACCESS_DESCRIPTORS)
        id = _required(_int_field(row, :fileAccessId), "fileAccessId")
        haskey(groups, id) || continue
        counts = groups[id]
        pid = _int_field(row, :processId)
        push!(
            result,
            FileAccessSummary(;
                file_access_id=id,
                file_path=_text(_field(row, :filePath)),
                opened_at=_int_field(row, :openedAt) * ns,
                closed_at=_int_field(row, :closedAt) * ns,
                pid,
                process_name=get(metadata.names, pid, missing),
                thread_ids=sort!(collect(counts.threads)),
                mpi_rank=get(metadata.ranks, pid, missing),
                machine_name=metadata.machine_name,
                total_read_ops=counts.reads,
                total_read_bytes=counts.read_bytes,
                total_write_ops=counts.writes,
                total_write_bytes=counts.write_bytes,
            ),
        )
    end
    return sort!(result; by=r -> r.file_access_id)
end

# Count leaf transfers only when the client traces multiple levels of one call.
function _s3_access_kind(client, operation)
    method = last(split(operation, '.'))
    if client == "Boto3"
        operation == "client.get_object" && return :read
        operation in ("client.put_object", "client.upload_part") && return :write
        return if operation in (
            "client.head_object",
            "client.create_multipart_upload",
            "client.abort_multipart_upload",
            "client.generate_presigned_url",
            "client.generate_presigned_post",
        )
            :other
        else
            nothing
        end
    elseif client == "AWS SDK C++"
        startswith(operation, "S3Crt.") && return nothing
        method in ("GetObject", "GetObjectRequest") && return :read
        method in ("PutObject", "PutObjectRequest", "UploadPart", "UploadPartRequest") &&
            return :write
    elseif occursin("AWS CRT", client)
        method == "GetObject" && return :read
        method == "PutObject" && return :write
    elseif client == "S3TorchConnector" || occursin("Tensorflow", client)
        method == "read" && return :read
        method == "write" && return :write
        if occursin("Tensorflow", client)
            method in ("readline", "readlines") && return :read
            method in ("copy", "copy_v2") && return :other
        end
        return nothing
    end
    return :other
end

function _s3_payload(text)
    text isa AbstractString || return nothing
    parsed = try
        JSON.parse(text)
    catch err
        err isa Union{ArgumentError,ErrorException} || rethrow()
        return nothing
    end
    parsed isa AbstractDict || return nothing
    payload = get(parsed, "S3 Operation", nothing)
    return payload isa AbstractDict ? payload : nothing
end

"""
    s3_access_summary(source)

Group S3 operations by bucket and key across processes. Read `NVTX_EVENTS`
twice to identify process-local S3 domains and decode `S3 Operation` JSON
payloads with `StringIds`. Skip malformed JSON, unresolved objects and
nested wrapper calls. Unrecognized clients contribute accesses only.
Missing byte counts contribute zero. Process metadata describes the first
counted event per object. Thread IDs include all counted events.
This summary omits individual events and their enclosing NVTX ranges.
"""
function s3_access_summary(source)
    strings = _strings(source)
    domains = Set{Tuple{Int64,Int64}}()
    for row in _table(source, :NVTX_EVENTS)
        _int_field(row, :eventType, 0) == 75 || continue
        name = get(strings, _int_field(row, :textId), _field(row, :text, ""))
        domain = _nvtx_domain(row)
        name == "S3" && !isnothing(domain) && push!(domains, domain)
    end
    isempty(domains) && return S3AccessSummary[]

    groups = Dict{Tuple{String,String},Tuple{Int64,AccessCounts}}()
    for row in _table(source, :NVTX_EVENTS)
        _int_field(row, :eventType, 0) in (59, 60, 70, 71) || continue
        _nvtx_domain(row) in domains || continue
        payload = _s3_payload(_field(row, :jsonText))
        isnothing(payload) && continue
        lookup(field) = get(strings, get(payload, field, nothing), missing)
        bucket, key = lookup("Bucket"), lookup("Key")
        (ismissing(bucket) || isempty(bucket) || ismissing(key)) && continue
        client = coalesce(lookup("Source Type"), "")
        operation = coalesce(lookup("Operation"), "")
        kind = _s3_access_kind(client, operation)
        isnothing(kind) && continue
        thread = _int_field(row, :globalTid)
        _, counts = get!(groups, (bucket, key)) do
            return ((thread >> 24) & ID_MASK, AccessCounts())
        end
        bytes = get(payload, "Bytes Transferred", 0)
        bytes = bytes isa AbstractString ? tryparse(Int64, bytes) : bytes
        _count_access!(counts, thread & ID_MASK, kind, bytes isa Integer ? bytes : 0)
    end

    metadata = _access_metadata(source)
    result = S3AccessSummary[]
    for ((bucket, key), (pid, counts)) in groups
        push!(
            result,
            S3AccessSummary(;
                bucket,
                key,
                pid,
                process_name=get(metadata.names, pid, missing),
                thread_ids=sort!(collect(counts.threads)),
                mpi_rank=get(metadata.ranks, pid, missing),
                machine_name=metadata.machine_name,
                total_access_count=counts.accesses,
                total_download_ops=counts.reads,
                total_download_bytes=counts.read_bytes,
                total_upload_ops=counts.writes,
                total_upload_bytes=counts.write_bytes,
            ),
        )
    end
    return sort!(result; by=r -> (r.bucket, r.key))
end
