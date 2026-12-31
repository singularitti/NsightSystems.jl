function Base.show(io::IO, report::Report)
    n = length(report.tables)
    return print(io, "Report with ", n, n == 1 ? " table" : " tables")
end

function Base.show(io::IO, ::MIME"text/plain", obj::TraceEvent)
    summary(io, obj)
    println(io, '(')
    for name in propertynames(obj)
        println(io, "  ", name, " = ", getfield(obj, name), ',')
    end
    println(io, ')')
    return nothing
end
