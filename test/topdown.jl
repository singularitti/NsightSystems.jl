if isdefined(Base, :get_extension)
    using SQLite: SQLite, DBInterface
end

@testset "NVTX CPU topdown" begin
    origin = Int64(1) << 54
    main = (Int64(5) << 48) | (Int64(2) << 24) | 2
    worker = main + 1
    nvtx(start, stop, text, globalTid=main) =
        (; start=origin + start, :end => origin + stop, eventType=59, text, globalTid)

    switch(t, cpu, isSchedIn, globalTid=main) =
        (; start=origin + t, cpu, isSchedIn, globalTid)

    sample(t, componentId, eventId, count, vmId=5) =
        (; start=origin + t, :end => origin + t + 10, componentId, eventId, count, vmId)
    counters = [
        sample(t, component, event, event == 1 ? 10 : (t == 0 ? 9 : 20)) for
        component in (10, 11) for t in 0:10:60 for event in 1:2
    ]
    push!(counters, sample(0, 10, 2, 1000, 6), sample(0, 999, 2, 1000))
    metadata = """{"ArmCores":[{"Id":0,"Series":"Neoverse","Model":"V2"},
        {"Id":1,"Series":"Neoverse","Model":"V2"}]}"""
    source = (;
        NVTX_EVENTS=[
            nvtx(2, 39, "outer"),
            nvtx(10, 30, "inner"),
            nvtx(50, 70, "outer"),
            nvtx(50, 70, "worker", worker),
        ],
        ThreadNames=[(; globalTid=worker, nameId=1)],
        StringIds=[(; id=1, value="worker")],
        SCHED_EVENTS=[
            switch(0, 0, 1),
            switch(7, 0, 0),
            switch(10, 0, 1),
            switch(30, 0, 0),
            switch(32, 0, 1),
            switch(40, 0, 0),
            switch(50, 1, 1),
            switch(70, 1, 0),
            switch(50, 0, 1, worker),
            switch(70, 0, 0, worker),
        ],
        TARGET_INFO_SYSTEM_ENV=[(; name="ArmCores", value=metadata)],
        TARGET_INFO_COMPONENT=(;
            componentId=[9, 10, 11],
            instance=Union{Int,Missing}[0, missing, 1],
            parentId=Union{Int,Missing}[missing, 9, 9],
        ),
        TARGET_INFO_PERF_METRIC=[(id=1, name="CPU_CYCLES"), (id=2, name="INST_RETIRED")],
        PERF_EVENT_SOC_OR_CPU_RAW_EVENT=reverse(counters),
    )
    result = nvtx_cpu_topdown(Report(source))
    @test result isa Vector{NvtxCpuTopdown}
    row = only(result)
    @test (row.core, row.metric, row.unit) == ("Neoverse-V2", "IPC", "instructions/cycle")
    @test row.global_tid == main
    @test (row.range_id, row.instances) == (1, 2)
    @test (row.duration, row.cpu_time) == (37ns, 32ns)
    @test row.samples ≈ 3.2
    # The first 5 ns of overlap retire round(9 / 2) instructions.
    @test row.value == (4 + 20 + 20 + 14) / 32
    rows = nvtx_cpu_topdown(source; min_pmu_samples_per_nvtx=2, select_nvtx_by=:index)
    @test [r.callstack for r in rows] == [[":outer"], [":outer", ":inner"]]
    named = only(nvtx_cpu_topdown(source; thread_name="worker", min_pmu_samples_per_nvtx=2))
    @test (named.range_id, named.global_tid, named.value) == (4, worker, 2)
    short = nvtx_cpu_topdown(source; min_pmu_samples_per_nvtx=4)
    @test isempty(short)
    @test Tables.schema(short).names == fieldnames(NvtxCpuTopdown)
    @test_throws ArgumentError nvtx_cpu_topdown(source; min_pmu_samples_per_nvtx=0)
    @test_throws ArgumentError nvtx_cpu_topdown(source; select_nvtx_by=:unknown)
    @test_throws ArgumentError nvtx_cpu_topdown(
        merge(source, (; TARGET_INFO_SYSTEM_ENV=[(; name="ArmCores", value="{}")]))
    )
    unsupported = replace(metadata, "V2" => "unknown")
    @test_throws ArgumentError nvtx_cpu_topdown(
        merge(source, (; TARGET_INFO_SYSTEM_ENV=[(; name="ArmCores", value=unsupported)]))
    )
    @test_throws ArgumentError nvtx_cpu_topdown(
        merge(
            source,
            (;
                SCHED_EVENTS=[
                    source.SCHED_EVENTS;
                    switch(20, 0, 1, main | (Int64(1) << 56))
                ]
            ),
        ),
    )
    # Missing, unpaired and interrupted switch events do not establish CPU time.
    interrupted = [
        switch(0, 0, 1), switch(5, 0, 0, missing), switch(40, 0, 0), switch(50, 1, 1)
    ]
    @test isempty(nvtx_cpu_topdown(merge(source, (; SCHED_EVENTS=interrupted))))
    @test isempty(nvtx_cpu_topdown(merge(source, (; TARGET_INFO_COMPONENT=NamedTuple[]))))
    sparse = filter(row -> row.eventId != 2 || row.start >= origin + 30, counters)
    @test isempty(
        nvtx_cpu_topdown(merge(source, (; PERF_EVENT_SOC_OR_CPU_RAW_EVENT=sparse)))
    )
    @test_throws ArgumentError nvtx_cpu_topdown(
        merge(source, (; PERF_EVENT_SOC_OR_CPU_RAW_EVENT=[counters; first(counters)]))
    )
    if isdefined(Base, :get_extension)
        db = SQLite.DB()
        try
            for (key, table) in pairs(source)
                SQLite.load!(table, db, string(key))
            end
            @test Tables.columntable(nvtx_cpu_topdown(db)) == Tables.columntable(result)
        finally
            DBInterface.close!(db)
        end
    end

    @testset "Heterogeneous cores and CPU migration" begin
        hybrid = "{'ArmCores':[{'Id':0,'Series':'CortexA','Model':'725'},{'Id':1,'Series':'CortexX','Model':'925'}]}"
        data = merge(source, (; TARGET_INFO_SYSTEM_ENV=[(; name="ArmCores", value=hybrid)]))
        metrics = nvtx_cpu_topdown(data; min_pmu_samples_per_nvtx=2)
        @test [(r.range_id, r.core) for r in metrics] == [(1, "Cortex-A725"), (2, "Cortex-A725"), (3, "Cortex-X925")]
        wall = nvtx_cpu_topdown(
            data; min_pmu_samples_per_nvtx=2, select_nvtx_by=:median_duration
        )
        @test all(r -> r.core == "Cortex-A725", wall)
        # Two equivalent samples on each of two CPUs cannot satisfy the
        # default requirement for three samples on at least one CPU.
        moved = merge(
            source,
            (;
                NVTX_EVENTS=[nvtx(10, 50, "migrated")],
                SCHED_EVENTS=[
                    switch(10, 0, 1), switch(30, 0, 0), switch(30, 1, 1), switch(50, 1, 0)
                ],
            ),
        )
        @test isempty(nvtx_cpu_topdown(moved))
        migration = only(nvtx_cpu_topdown(moved; min_pmu_samples_per_nvtx=2))
        @test (migration.samples, migration.cpu_time, migration.value) == (2, 40ns, 2)
    end
end

@testset "Arm counter equations" begin
    counts = Dict(
        "CPU_CYCLES" => 100.0,
        "INST_RETIRED" => 400,
        "OP_RETIRED" => 300,
        "OP_SPEC" => 400,
        "STALL_SLOT" => 200,
        "STALL_SLOT_BACKEND" => 120,
        "STALL_SLOT_FRONTEND" => 80,
        "BR_MIS_PRED" => 2,
        "STALL_FRONTEND_FLUSH" => 3,
        "PC_WRITE_SPEC" => 20,
        "DP_SPEC" => 50,
        "DSB_SPEC" => 10,
        "INST_SPEC" => 200,
        "BR_IMMED_SPEC" => 20,
        "BR_INDIRECT_SPEC" => 10,
        "L1D_CACHE_REFILL" => 2,
        "L1D_CACHE" => 100,
        "FP_SCALE_OPS_SPEC" => 200,
        "FP_FIXED_OPS_SPEC" => 500,
        "LL_CACHE_RD" => 0,
        "LL_CACHE_MISS_RD" => 0,
    )
    metrics(name) =
        Dict(id => value for (id, value, _) in NsightSystems._arm_metrics(counts, name, 20))
    v2, a725, x925 = metrics.(("Neoverse-V2", "Cortex-A725", "Cortex-X925"))
    for (data, expected) in
        ((v2, [56.25, 26.75, 9, 8]), (a725, [45, 18, 24, 13]), (x925, [60, 23, 12, 5]))
        @test [
            data[key] for
            key in ("RETIRING", "BAD_SPECULATION", "BACKEND_BOUND", "FRONTEND_BOUND")
        ] ≈ expected
        @test data["L1D_CACHE_MPKI"] == 5
        @test data["L1D_CACHE_MISS_RATIO"] == 0.02
        @test data["GFLOPS"] == 35
        @test !haskey(data, "LL_CACHE_RD_HIT_RATIO")
        @test data["LL_CACHE_RD_MPKI"] == 0
    end
    @test a725["INT_OP_PERCENT"] == 20
    @test x925["INT_OP_PERCENT"] == 25
    @test a725["BRANCH_OP_PERCENT"] == 10
    @test x925["BRANCH_OP_PERCENT"] == 15
end
