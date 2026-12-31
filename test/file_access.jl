@testset "File access by descriptor" begin
    source = (;
        PROCESSES=[(pid=3, name="worker")],
        MPI_RANKS=[(globalTid=(3 << 24) | 8, rank=4)],
        TARGET_INFO_SYSTEM_ENV=[(name="Hostname", value="node")],
        OSRT_FILE_ACCESS_DESCRIPTORS=(;
            fileAccessId=[2, 1, 3],
            filePath=fill("example", 3),
            processId=fill(3, 3),
            openedAt=[10, 1, 12],
            closedAt=[missing, 9, 15],
        ),
        OSRT_FILE_ACCESS_EVENTS=(;
            fileAccessId=[1, 2, 1, 1, 1],
            threadId=[8, 8, 9, 9, 7],
            eventType=[2, 1, 2, 3, 1],
            bytesProcessed=[20, 0, 3, 16, 0],
        ),
        ENUM_OSRT_FILE_ACCESS_EVENT_TYPE=(; id=[1, 2, 3], name=["Open", "Read", "Write"]),
    )
    result = file_access_summary(Report(source))
    @test getproperty.(result, :file_access_id) == [1, 2]
    first_open, second_open = result
    @test first_open.file_path == second_open.file_path == "example"
    @test (first_open.opened_at, first_open.closed_at) == (1ns, 9ns)
    @test first_open.thread_ids == [7, 8, 9]
    @test (first_open.pid, first_open.mpi_rank) == (3, 4)
    @test (first_open.process_name, first_open.machine_name) == ("worker", "node")
    @test (first_open.total_read_ops, first_open.total_read_bytes) == (2, 23)
    @test (first_open.total_write_ops, first_open.total_write_bytes) == (1, 16)
    @test ismissing(second_open.closed_at)
    @test second_open.total_write_ops == second_open.total_read_ops == 0
    @test_throws ArgumentError file_access_summary((;))
end

@testset "S3 access by bucket and key" begin
    thread = (2 << 24) | 4
    labels = [
        "bucket",
        "key",
        "Boto3",
        "client.get_object",
        "client.upload_part",
        "client.head_object",
        "client.download_file",
        "AWS SDK C++",
        "S3Crt.PutObject",
        "S3.PutObjectRequest",
        "other",
    ]
    function payload(operation, bytes; client=3, key=2)
        return """{"S3 Operation":{"Bucket":1,"Key":$key,"Source Type":$client,
            "Operation":$operation,"Bytes Transferred":$bytes}}"""
    end

    event(data; tid=thread, kind=59, text=missing) =
        (; domainId=7, globalTid=tid, eventType=kind, jsonText=data, text)
    source = (;
        StringIds=(; id=collect(eachindex(labels)), value=labels),
        NVTX_EVENTS=[
            event(payload(4, 17)),
            event(missing; kind=75, text="S3"),
            event(payload(5, 4); tid=thread + 1, kind=60),
            event(payload(6, 0)),
            event(payload(7, 17)),
            event(payload(9, 10; client=8)),
            event(payload(10, 10; client=8)),
            event(payload(4, 20; key=11)),
            event(payload(4, 50; key=99)),
            event(payload(4, 50); tid=thread + (1 << 24)),
            event("{"),
            event("""{"HTTP Transaction":{}}"""),
        ],
    )
    result = s3_access_summary(source)
    @test length(result) == 2
    obj, other = result
    @test (obj.bucket, obj.key, obj.pid) == ("bucket", "key", 2)
    @test obj.thread_ids == [4, 5]
    @test ismissing(obj.mpi_rank)
    @test obj.total_access_count == 4
    @test (obj.total_download_ops, obj.total_download_bytes) == (1, 17)
    @test (obj.total_upload_ops, obj.total_upload_bytes) == (2, 14)
    @test (other.key, other.total_download_bytes) == ("other", 20)
    @test other.total_upload_ops == 0
    empty_result = s3_access_summary((; NVTX_EVENTS=[event(payload(4, 20))]))
    @test isempty(empty_result)
    @test Tables.schema(empty_result) == Tables.schema(result)
end
