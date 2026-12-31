# Julia normalizes the micro sign (µ) to Greek mu (μ) in identifiers only.
const TIME_UNITS = (; s, ms, us=μs, μs, Symbol("µs") => μs, ns)

# Nsight can put units in the column names or in individual cells. Recognize
# the original CSV labels as well as CSV.jl's normalized Julia identifiers.
function _columns(row)
    columns = Dict{String,Tuple{Symbol,String}}()
    for key in Tables.columnnames(row)
        label = strip(string(key))
        m = match(r"^(.+?)(?:\s*\(([^)]+)\)|_([a-zA-Zμµ%]+)_+)$", label)
        name = isnothing(m) ? label : m[1]
        unit = isnothing(m) ? "" : something(m[2], m[3])
        columns[lowercase(replace(name, r"[^\p{L}0-9]" => ""))] = (Symbol(key), unit)
    end
    return columns
end

function _field(row, key, default=missing)
    key in Tables.columnnames(row) || return default
    value = Tables.getcolumn(row, key)
    return ismissing(value) || isnothing(value) ? default : value
end

function _cell(row, columns, name, default=missing)
    haskey(columns, name) || return default
    value = Tables.getcolumn(row, columns[name][1])
    if ismissing(value) ||
        isnothing(value) ||
        (value isa AbstractString && strip(value) in ("", "-"))
        return default
    end
    return value
end

function _required(value, name)
    ismissing(value) && throw(ArgumentError("missing required report value '$name'"))
    return value
end

_int(x::AbstractString) = parse(Int64, strip(x))
_int(x::Number) = Int64(x)
_int(::Missing) = missing

_text(x) = string(x)
_text(::Missing) = missing

_int_cell(row, columns, name) = _int(_cell(row, columns, name))

_int_field(row, key, default=missing) = _int(_field(row, key, default))

function _measurement(value, unit)
    value isa Real && return (Float64(value), unit)
    m = match(
        r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)\s*([a-zA-Zμµ]*)$", strip(value)
    )
    isnothing(m) && throw(ArgumentError("invalid measurement '$value'"))
    return parse(Float64, m[1]), isempty(m[2]) ? unit : m[2]
end

function _time(row, columns, name; default=missing)
    value = _required(_cell(row, columns, name, default), name)
    if value isa Quantity
        time = uconvert(ns, value)
    else
        unit = haskey(columns, name) ? columns[name][2] : ""
        number, unit = _measurement(value, unit)
        isempty(unit) && (unit = "ns")
        time_unit = get(TIME_UNITS, Symbol(unit), nothing)
        isnothing(time_unit) && throw(ArgumentError("unknown time unit '$unit'"))
        time = uconvert(ns, number * time_unit)
    end
    isfinite(time) || throw(ArgumentError("nonfinite time for '$name'"))
    return time
end

function _with_unit(row, columns, name)
    value = _cell(row, columns, name)
    ismissing(value) && return missing
    unit = columns[name][2]
    return isempty(unit) ? string(value) : string(value, " ", unit)
end

function _load_rows(parse_row, ::Type{T}, table) where {T}
    result = T[]
    columns = nothing
    for row in rows(table)
        isnothing(columns) && (columns = _columns(row))
        push!(result, parse_row(row, columns))
    end
    return result
end

# Tables.Row supplies property access even for dictionary-backed rows.
_report_rows(table) = (Tables.Row(row) for row in rows(table))
