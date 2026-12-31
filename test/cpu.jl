@testset "CPU scheduling and utilization" begin
    switch(start, cpu, isSchedIn, globalTid) = (; start, cpu, isSchedIn, globalTid)
    machine = Int64(1) << 48
    thread = machine | (Int64(2) << 24) | 3
    other = (Int64(2) << 48) | (Int64(2) << 24) | 3
    # A switch in may be recorded before its simultaneous switch out.
    source = (;
        SCHED_EVENTS=[
            switch(8, 0, 1, machine),
            switch(0, 0, 2, thread),
            switch(8, 0, 0, thread),
            switch(20, 0, 0, machine),
            switch(5, 1, 1, machine),
            switch(12, 1, 0, machine),
            switch(12, 1, 1, thread),
            switch(15, 1, 0, thread),
            switch(10, 0, 1, other),
            switch(20, 0, 0, other),
        ],
    )
    report = Report(source)
    trace = cpu_trace(report)
    @test trace isa Vector{CpuEvent}
    @test isequal(trace, cpu_trace(Dict("SCHED_EVENTS" => source.SCHED_EVENTS)))
    @test getproperty.(trace, :start_time) ==
        [0ns, 5ns, 8ns, 8ns, 10ns, 12ns, 12ns, 15ns, 20ns, 20ns]
    @test trace[1].is_sched_in
    @test !trace[3].is_sched_in
    @test trace[4].idle
    @test trace[1].global_tid == thread
    @test (trace[1].machine_id, trace[1].pid, trace[1].tid) == (1, 2, 3)
    @test ismissing(trace[1].thread_state)
    @test ismissing(trace[1].thread_block)

    usage = cpu_utilization(report; bins=2)
    @test usage isa Vector{CpuUtilization}
    @test isequal(cpu_utilization(reverse(trace); bins=2), usage)
    @test getproperty.(usage, :machine_id) == [1, 1, 1, 1, 2, 2]
    @test getproperty.(usage, :cpu) == [0, 0, 1, 1, 0, 0]
    @test getproperty.(usage, :start_time) == repeat([0ns, 10ns], 3)
    @test getproperty.(usage, :duration) == fill(10ns, 6)
    @test getproperty.(usage, :busy_time) == [8ns, 0ns, 0ns, 3ns, 0ns, 10ns]
    @test getproperty.(usage, :observed_time) == [10ns, 10ns, 5ns, 5ns, 0ns, 10ns]
    @test isequal(getproperty.(usage, :utilization), [0.8, 0.0, 0.0, 0.3, missing, 1.0])
    clipped = cpu_utilization(report; bins=1, window=(6ns, 0.014μs))
    @test getproperty.(clipped, :busy_time) ≈ [2ns, 2ns, 4ns]
    @test getproperty.(clipped, :observed_time) ≈ [8ns, 8ns, 4ns]
    @test all(r -> ismissing(r.utilization), cpu_utilization(trace; window=(30ns, 40ns)))

    @testset "Incomplete switches" begin
        partial = (;
            SCHED_EVENTS=[
                switch(0, 0, 0, thread),
                switch(1, 0, 1, thread),
                switch(2, 0, 0, missing),
                switch(3, 0, 0, thread),
                switch(4, 0, 1, thread),
                switch(5, 0, 0, thread + 1),
                switch(6, 0, 1, thread),
                switch(7, 1, 1, thread),
                switch(8, 1, 0, thread),
                switch(9, 0, 0, thread),
                switch(10, 1, 1, thread),
            ],
        )
        unknown = cpu_trace(partial)[3]
        @test ismissing(unknown.machine_id)
        @test ismissing(unknown.idle)
        counts = cpu_utilization(partial; bins=1)
        @test getproperty.(counts, :observed_time) == [0ns, 1ns]
        @test ismissing(counts[1].utilization)
        @test counts[2].utilization == 0.1
    end

    @testset "Integer timestamps and fractional bins" begin
        t = Int64(1) << 54
        events = (; SCHED_EVENTS=[switch(t, 0, 1, thread), switch(t + 1, 0, 0, thread)])
        rows = cpu_utilization(events; bins=4)
        @test length(unique(getproperty.(rows, :start_time))) == 4
        @test last(first(NsightSystems.Recipes._utilization_data(rows))) == 1.0
        @test getproperty.(rows, :busy_time) == fill(0.25ns, 4)
        @test getproperty.(rows, :utilization) == ones(4)
    end

    empty_source = (; SCHED_EVENTS=source.SCHED_EVENTS[1:0])
    @test isempty(cpu_utilization(empty_source))
    @test Tables.schema(cpu_trace(empty_source)).names == fieldnames(CpuEvent)
    @test Tables.schema(cpu_utilization(empty_source)).names == fieldnames(CpuUtilization)
    @test isempty(cpu_utilization(trace[1:1]))
    @test_throws ArgumentError cpu_utilization((;))
    @test_throws ArgumentError cpu_trace((; SCHED_EVENTS=[(; start=0, cpu=0, isSchedIn=1)]))
    @test_throws ArgumentError cpu_trace((; SCHED_EVENTS=[switch(0, missing, 1, thread)]))
    @test_throws ArgumentError cpu_utilization(report; bins=0)
    @test_throws ArgumentError cpu_utilization(report; bins=1.5)
    @test_throws ArgumentError cpu_utilization(report; window=(2ns, 1ns))
    @test_throws ArgumentError cpu_utilization(report; window=(0, 1))
    @test_throws ArgumentError cpu_utilization(report; window=(0ns, Inf * ns))
end

if isdefined(Base, :get_extension)
    using SQLite: SQLite, DBInterface

    @testset "SQLite scheduling data" begin
        mktempdir() do dir
            path = joinpath(dir, "scheduling.sqlite")
            db = SQLite.DB(path)
            try
                DBInterface.execute(
                    db,
                    "CREATE TABLE SCHED_EVENTS(start INTEGER NOT NULL, cpu INTEGER NOT NULL,
                     isSchedIn INTEGER NOT NULL, globalTid INTEGER, threadState INTEGER,
                     threadBlock INTEGER)",
                )
                DBInterface.execute(
                    db,
                    "INSERT INTO SCHED_EVENTS VALUES (0, 2, 1, 42, NULL, NULL),
                     (5, 2, 0, 42, 1, 3), (10, 2, 1, NULL, NULL, NULL)",
                )
            finally
                DBInterface.close!(db)
            end
            report = Report(path)
            trace = cpu_trace(report)
            @test isequal(trace, open_report(cpu_trace, path))
            @test (trace[2].thread_state, trace[2].thread_block) == (1, 3)
            @test only(cpu_utilization(report; bins=1)).utilization == 0.5
            @test ismissing(last(cpu_utilization(report; bins=2)).utilization)
        end
    end
end
