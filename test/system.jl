if isdefined(Base, :get_extension)
    using SQLite: SQLite, DBInterface
end

@testset "Unified memory and system reports" begin
    source = (;
        StringIds=(;
            id=[1, 2, 3, 4, 5], value=["read", "copy", "main.c", "copy", "parallel"]
        ),
        CUDA_UM_CPU_PAGE_FAULT_EVENTS=(;
            address=[40, 40, 20],
            CpuInstruction=[1, 1, 2],
            SourceFile=[3, 3, missing],
            SourceLine=[9, 9, missing],
        ),
        CUDA_UM_GPU_PAGE_FAULT_EVENTS=(;
            address=[40, 40, 70], numberOfPageFaults=[2, 7, 3]
        ),
        CUPTI_ACTIVITY_KIND_MEMCPY=(;
            start=[0, 20, 25, 30, 40],
            :end => [10, 24, 35, 30, 50],
            copyKind=[11, 12, 12, 11, 1],
            virtualAddress=[40, 40, 10, 60, 90],
            bytes=[200, 100, 50, 20, 1024],
        ),
        SYSCALL=(;
            start=[5, 0, 100, 0, 1],
            :end => [10, 10, 110, 1000, missing],
            nameId=[1, 1, 99, 1, 1],
            eventClass=[107, 107, 107, 27, 107],
        ),
        OPENMP_EVENT_KIND_PARALLEL=(; start=[1, 5], :end => [3, 9], nameId=[5, 5]),
        OPENMP_EVENT_KIND_TASK=(; start=[12], :end => [14], nameId=[5]),
        CUPTI_ACTIVITY_KIND_OPENACC_DATA=(;
            start=[1, 5], :end => [4, 6], nameId=[2, 2], srcFile=[3, missing], lineNo=[9, 0]
        ),
        CUPTI_ACTIVITY_KIND_OPENACC_OTHER=(;
            start=[10, 20], :end => [14, 22], nameId=[4, 4], srcFile=[3, 3], lineNo=[9, 10]
        ),
        TARGET_INFO_CUDA_CONTEXT_INFO=(;
            isGreenContext=[1, 1, 1, 0],
            deviceId=[1, 0, 0, 0],
            contextId=[1, 3, 2, 0],
            parentContextId=[0, 1, 1, 0],
            numMultiprocessors=[0, 2, 12, 24],
            numTpcs=[0, 1, 6, 12],
            tpcMask=["0", "invalid", "0x80000005,11", "0xfff"],
            workqueueResourceId=[11, 12, 13, 14],
            workqueueConcurrencyLimit=[1, 2, 3, 4],
            workqueueSharingScope=[9, 0, 1, 0],
            workqueueChannelCount=[1, 1, 2, 2],
            workqueueChannelIds=["1", "2", "3,4", "5,6"],
        ),
    )
    report = Report(source)

    @testset "Unified memory" begin
        locations = unified_memory_cpu_page_fault_summary(report)
        @test [r.cpu_page_faults for r in locations] == [2, 1]
        @test first(locations).cpu_instruction == "read"
        @test first(locations).source_file == "main.c"
        @test first(locations).source_line == 9
        @test ismissing(last(locations).source_file)
        @test ismissing(last(locations).source_line)

        pages = unified_memory_summary(report)
        @test [r.virtual_address for r in pages] == [40, 10, 20, 60, 70]
        @test pages[1].host_to_device_bytes == 200
        @test pages[1].device_to_host_bytes == 100
        @test pages[1].cpu_page_faults == 2
        @test pages[1].gpu_page_faults == 9
        @test pages[1].migration_bytes_per_second ≈ 300e9 / 14
        @test ismissing(pages[2].cpu_page_faults)
        @test ismissing(pages[3].device_to_host_bytes)
        @test ismissing(pages[4].migration_bytes_per_second)
        @test pages[5].gpu_page_faults == 3
        @test only(unified_memory_summary(report; rows=1)).virtual_address == 40
        @test isempty(unified_memory_summary(report; rows=0))

        totals = only(unified_memory_total_summary(report))
        @test (totals.host_to_device_bytes, totals.device_to_host_bytes) == (220, 150)
        @test (totals.cpu_page_faults, totals.gpu_page_faults) == (3, 12)
        @test (totals.minimum_virtual_address, totals.maximum_virtual_address) == (10, 70)

        partial = (; CUDA_UM_CPU_PAGE_FAULT_EVENTS=(; address=collect(1:12)))
        @test length(unified_memory_summary(partial)) == 10
        @test length(unified_memory_summary(partial; rows=-1)) == 12
        @test only(unified_memory_total_summary(partial)).maximum_virtual_address == 12
        @test ismissing(only(unified_memory_total_summary(partial)).gpu_page_faults)
    end

    @testset "System call, OpenMP and OpenACC timings" begin
        calls = syscall_summary(report)
        @test [r.total_time for r in calls] == [15ns, 10ns]
        @test calls[1].operation == "read"
        @test calls[1].instances == 2
        @test calls[1].median_time == 7.5ns
        @test calls[1].time_fraction == 0.6
        @test calls[2].name_id == 99
        @test ismissing(calls[2].operation)

        # An OpenMP name occurring in two tables produces two distinct groups.
        parallel = openmp_summary(report)
        @test [r.source for r in parallel] == ["OPENMP_EVENT_KIND_PARALLEL", "OPENMP_EVENT_KIND_TASK"]
        @test [r.instances for r in parallel] == [2, 1]
        @test [r.time_fraction for r in parallel] == [0.75, 0.25]
        @test all(r -> r.operation == "parallel", parallel)
        @test isempty(openmp_summary((;)))
        @test Tables.schema(openmp_summary((;))) == Tables.schema(parallel)

        # OpenACC merges equal labels across name IDs and tables.
        events = openacc_summary(report)
        @test [r.operation for r in events] == ["copy@main.c:9", "copy@main.c:10", "copy"]
        @test [r.total_time for r in events] == [7ns, 2ns, 1ns]
        @test events[1].time_fraction == 0.7
        @test events[1].instances == 2
        @test isequal(
            events, openacc_summary(Dict(string(k) => v for (k, v) in pairs(source)))
        )
        invalid = (; OPENMP_EVENT_KIND_TASK=(; start=[12], :end => [11], nameId=[5]))
        @test_throws ArgumentError openmp_summary(invalid)
    end

    @testset "CUDA green contexts" begin
        contexts = green_context_summary(report)
        @test [r.context_id for r in contexts] == [2, 3, 1]
        @test [r.tpcs for r in contexts] == ["0,2,31-33,35", "invalid", "none"]
        @test [r.workqueue_sharing_scope for r in contexts] == ["1 (GREEN_CTX_BALANCED)", "0 (DEVICE_CTX)", "9 (UNKNOWN)"]
        @test contexts[1].workqueue_channel_count == 2
        @test contexts[1].workqueue_channel_ids == "3,4"
        old = (;
            TARGET_INFO_CUDA_CONTEXT_INFO=[(isGreenContext=1, deviceId=2, contextId=4)]
        )
        context = only(green_context_summary(old))
        @test ismissing(context.workqueue_channel_count)
        @test ismissing(context.workqueue_channel_ids)
        @test ismissing(context.tpcs)
    end

    if isdefined(Base, :get_extension)
        db = SQLite.DB()
        try
            for (key, table) in pairs(source)
                SQLite.load!(table, db, string(key))
            end
            for analyze in (
                unified_memory_cpu_page_fault_summary,
                unified_memory_summary,
                unified_memory_total_summary,
                syscall_summary,
                openmp_summary,
                openacc_summary,
                green_context_summary,
            )
                @test isequal(analyze(db), analyze(report))
            end
        finally
            DBInterface.close!(db)
        end
    end
end
