using Statistics: mean, median, std

const IntegerNanosecond = typeof(Int64(1) * ns)

_stddev(values) = length(values) == 1 ? 0.0 : std(values)

# Preserve integer nanoseconds from export tables until computing statistics.
function _time_stats(durations, overall)
    total = sum(durations)
    return (;
        time_fraction=iszero(overall) ? 0.0 : total / overall,
        total_time=total * ns,
        instances=length(durations),
        average_time=mean(durations) * ns,
        median_time=median(durations) * ns,
        min_time=minimum(durations) * ns,
        max_time=maximum(durations) * ns,
        std_dev=_stddev(durations) * ns,
    )
end

function _size_stats(sizes)
    return (;
        total_bytes=sum(sizes),
        instances=length(sizes),
        average_bytes=mean(sizes),
        median_bytes=median(sizes),
        min_bytes=minimum(sizes),
        max_bytes=maximum(sizes),
        std_dev_bytes=_stddev(sizes),
    )
end
