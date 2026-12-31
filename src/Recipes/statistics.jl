using Statistics: mean, median, quantile!, std

const IntegerNanosecond = typeof(Int64(1) * ns)

_stddev(values) = length(values) == 1 ? 0.0 : std(values)

# The caller owns the sample buffer. Quantiles may reorder its contents.
function _sample_stats!(values)
    q1, middle, q3 = quantile!(values, [0.25, 0.5, 0.75])
    return (;
        count=length(values),
        mean=mean(values),
        std_dev=_stddev(values),
        minimum=minimum(values),
        q1,
        median=middle,
        q3,
        maximum=maximum(values),
        sum=sum(values),
    )
end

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
