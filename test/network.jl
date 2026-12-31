@testset "NIC and switch metrics" begin
    sample(id, list, index, start, stop, value) =
        (; globalId=id, metricsListId=list, metricsIdx=index, start, var"end"=stop, value)
    report = Report((;
        TARGET_INFO_NETWORK_METRICS=[
            (metricsListId=1, metricsIdx=1, name="IB: Send waits"),
            (metricsListId=1, metricsIdx=2, name="IB: Bytes sent"),
            (metricsListId=2, metricsIdx=1, name="RoCE: Packets received"),
            (metricsListId=2, metricsIdx=2, name="Eth: Bytes received"),
        ],
        ENUM_NET_DEVICE_ID=[(id=7, label="NIC model")],
        NIC_ID_MAP=[(globalId=3, nicId=5)],
        TARGET_INFO_NIC_INFO=[(nicId=5, GUID=42, name="link", deviceId=7)],
        NET_NIC_METRIC=[
            sample(3, 1, 1, 500000, 1000000, 11000),
            sample(3, 1, 1, 0, 500000, 10000),
            sample(3, 1, 2, 0, 1500000, 20),
            sample(3, 1, 2, 1500000, 2000000, 10),
            sample(3, 2, 1, 0, 2000000, 2),
            sample(3, 2, 2, 0, 2000000, 0),
            sample(4, 1, 1, 0, 2000000, 30000),
        ],
        NET_IB_SWITCH_METRIC=[
            sample(-1, 1, 1, 0, 1000000, 12000), sample(-1, 1, 2, 0, 1000000, 30)
        ],
    ))
    waits = network_congestion(report)
    @test length(waits) == 2
    @test waits[1].guid == "ffffffffffffffff"
    @test ismissing(waits[1].device)
    @test waits[2].guid == "2a"
    @test waits[2].device == "NIC model"
    @test waits[2].duration == 500μs
    @test isempty(network_congestion(report; ticks_threshold=12000))
    switches = (;
        TARGET_INFO_NETWORK_METRICS=report.tables.TARGET_INFO_NETWORK_METRICS,
        NET_IB_SWITCH_METRIC=report.tables.NET_IB_SWITCH_METRIC,
    )
    @test only(network_congestion(switches)).send_wait_rate == 12000
    stats = network_summary(report)
    bytes = only(filter(row -> row.metric == "IB: Bytes sent", stats))
    @test ismissing(bytes.device)
    @test bytes.sum == 65
    @test bytes.count == 3
    @test bytes.median == 30
    @test bytes.q1 == 17.5
    @test any(row -> row.metric == "Eth: Bytes received rate", stats)
    by_device = network_summary(report; per_device=true, hide_inactive=true)
    @test all(row -> row.minimum > 0, by_device)
    @test only(filter(row -> row.metric == "RoCE: Packets received", by_device)).device ==
        "link (0x2a)"
    traffic = network_traffic_map(report; bins=2)
    sent = filter(row -> row.metric == "IB: Bytes sent" && row.device == "link", traffic)
    @test getproperty.(sent, :value) == [20, 15]
    @test getproperty.(sent, :start_time) == [0ms, 1ms]
    filtered = network_traffic_map(report; bins=1, window=(1ms, 2ms), bytes_threshold=20000)
    @test only(filtered).value == 10
    @test isempty(network_traffic_map(report; window=(3ms, 4ms)))
    @test_throws ArgumentError network_traffic_map(report; bytes_threshold=-1)
    @test_throws ArgumentError network_traffic_map(report; bins=0)
    @test_throws ArgumentError network_traffic_map(report; window=(1ms, 0ms))
end

@testset "NVLink" begin
    metric = "NVLink TX Requests User Data"
    source = (;
        TARGET_INFO_GPU=[(id=2, busLocation="bus", name="model")],
        TARGET_INFO_GPU_METRICS=[
            (typeId=258, metricId=1, metricName=metric),
            (typeId=258, metricId=2, metricName="$metric [Throughput %]"),
            (typeId=258, metricId=3, metricName="NVLink unrelated"),
        ],
        GPU_METRICS=[
            (timestamp=1, typeId=258, metricId=1, value=30),
            (timestamp=2, typeId=258, metricId=1, value=0),
            (timestamp=3, typeId=258, metricId=2, value=50),
            (timestamp=4, typeId=258, metricId=3, value=99),
        ],
    )
    summary = only(nvlink_summary(source))
    @test summary.metric == metric
    @test summary.count == 2
    @test summary.mean == 40
    @test only(nvlink_summary(source; per_gpu=true)).device == "bus - model"
end

@testset "AWS RDMA counters" begin
    source = (;
        StringIds=[
            (id=1, value="rdma_read_bytes per second"),
            (id=2, value="rdma_write_recv_bytes per second"),
        ],
        GENERIC_EVENT_TYPES=[(typeId=257, nameId=10), (typeId=513, nameId=11)],
        GENERIC_EVENT_TYPE_FIELDS=[
            (typeId=257, fieldIdx=0, fieldNameId=1), (typeId=513, fieldIdx=0, fieldNameId=2)
        ],
        GENERIC_EVENTS=[
            (genericEventId=1, typeId=257, timestamp=1),
            (genericEventId=2, typeId=257, timestamp=2),
            (genericEventId=3, typeId=513, timestamp=3),
        ],
        GENERIC_EVENT_DATA=[
            (genericEventId=1, fieldIdx=0, intVal=1, doubleVal=missing),
            (genericEventId=1, fieldIdx=0, intVal=4, doubleVal=missing),
            (genericEventId=2, fieldIdx=0, intVal=missing, doubleVal=6.0),
            (genericEventId=3, fieldIdx=0, intVal=8, doubleVal=missing),
        ],
    )
    traffic = network_map_aws(source; bins=2, window=(0ns, 4ns))
    @test length(traffic) == 2
    @test traffic[1].read == 5
    @test traffic[1].read_response == 0
    @test ismissing(traffic[1].write_received)
    @test traffic[2].write_received == 8
    @test traffic[2].start_time == 2ns
    @test traffic[1].device_id == traffic[2].device_id == 1
    @test traffic[1].type_id != traffic[2].type_id
    @test only(network_map_aws(source; bins=1, window=(1ns, 2ns))).read == 5
    @test isempty(network_map_aws(source; bins=2, window=(4ns, 5ns)))
end

@testset "Storage counter tables" begin
    group(pid, table; domain=0, scope=1, name="") = (;
        globalPid=pid,
        domainId=domain,
        scopeId=scope,
        schemaId=1,
        samplesTable=table,
        name,
    )
    source = (;
        NVTX_SCOPES=[
            (globalPid=1, domainId=0, scopeId=1, path="Mounts/a (NFS)"),
            (globalPid=2, domainId=0, scopeId=1, path="Mounts/b (GPFS)"),
            (globalPid=3, domainId=0, scopeId=1, path="Mounts/c (Lustre)"),
        ],
        NVTX_PAYLOAD_SCHEMAS=[
            (globalPid=1, domainId=0, schemaId=1, name="Throughput Counter Group Schema"),
            (globalPid=2, domainId=0, schemaId=1, name="GPFS Volume Counters Group Schema"),
            (
                globalPid=3,
                domainId=0,
                schemaId=1,
                name="Traffic Quantity Counter Group Schema",
            ),
        ],
        NVTX_COUNTER_GROUPS=[
            group(1, "nfs"),
            group(1, "nfs"),
            group(2, "gpfs"),
            group(3, "lustre"),
            group(1, "ambiguous"),
            group(4, "ambiguous"),
            group(1, "s3"; domain=missing, scope=0, name="Avg Upload Size"),
            group(2, "s3"; domain=missing, scope=0, name="Avg Upload Size"),
        ],
        nfs=[(timestamp=1, Read=20, Write=0), (timestamp=2, Read=0, Write=0)],
        ambiguous=[(timestamp=0, Read=200, Write=0)],
        gpfs=[(;
            timestamp=2,
            var"Read Throughput"=10,
            var"Write Throughput"=20,
            var"Average Read Latency"=0.5,
            var"Average Write Latency"=0.3,
        )],
        lustre=[(; timestamp=3, var"Read Requests"=5, var"Write Requests"=6)],
        s3=[(; timestamp=4, var"Avg Upload Size"=25)],
    )
    samples = storage_utilization_map(source)
    @test length(samples) == 5
    @test first(samples).scope == "a (NFS)"
    @test only(filter(row -> row.metric == :latency, samples)).read == 0.5
    @test only(filter(row -> row.metric == :traffic, samples)).write == 6
    @test last(samples).scope == "S3"
    @test last(samples).write == 25
    @test last(samples).unit == "B"
    @test Tables.schema(storage_utilization_map((; NVTX_COUNTER_GROUPS=[]))) ==
        Tables.schema(samples)

    other = merge(
        source,
        (;
            NVTX_PAYLOAD_SCHEMAS=[
                (globalPid=1, domainId=0, schemaId=1, name="Latency Counter Group Schema"),
                (globalPid=3, domainId=0, schemaId=1, name="Latency Counter Group Schema"),
            ],
            NVTX_COUNTER_GROUPS=[
                group(1, "nfs"),
                group(3, "lustre"),
                group(3, "missing_samples"),
                group(1, "s3"; domain=4, scope=0, name="Download Throughput"),
            ],
            nfs=[(; timestamp=1, var"Read RPC exe"=1.2, var"Write RPC exe"=1.1)],
            lustre=[(; timestamp=2, var"Read Latency"=0.2, var"Write Latency"=0.3)],
            s3=[(; timestamp=3, var"Download Throughput"=500)],
        ),
    )
    counters = storage_utilization_map(other)
    @test getproperty.(counters, :read) == [1.2, 0.2, 500]
    @test getproperty.(counters, :unit) == ["s", "s", "B/s"]
end
