module SQLiteExt

using SQLite: SQLite, DBInterface
using Tables: Tables
using NsightSystems.Recipes: open_report
import NsightSystems.Recipes: _source_table, _open_sqlite, _report_tables, _table_names

function _open_sqlite(f, path::AbstractString)
    db = SQLite.DB(path)
    try
        DBInterface.execute(db, "PRAGMA query_only = ON")
        return f(db)
    finally
        DBInterface.close!(db)
    end
end

function _table_names(db::SQLite.DB)
    query = DBInterface.execute(db, "SELECT name FROM sqlite_master WHERE type='table'")
    return [Symbol(row.name) for row in query]
end

function _source_table(db::SQLite.DB, key::Symbol)
    # Only the named export tables are needed. All joins and statistics run in Julia.
    name = string(key)
    query = DBInterface.execute(
        db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    )
    isempty(query) && return nothing
    identifier = replace(name, "\"" => "\"\"")
    return DBInterface.execute(db, "SELECT * FROM \"$identifier\"")
end

# Keep the raw column names available for tab completion without loading
# event rows. Tables.AbstractColumns provides dot access to those columns.
struct ExportTable <: Tables.AbstractColumns
    path::String
    name::Symbol
    names::Tuple
    cache::Base.RefValue{Union{Nothing,NamedTuple}}
    lock::ReentrantLock
end

function _report_tables(db::SQLite.DB, path)
    tables = SQLite.tables(db)
    names = Tuple(Symbol(table.name) for table in tables)
    sources = map(tables) do table
        cache = Ref{Union{Nothing,NamedTuple}}(nothing)
        return ExportTable(
            path, Symbol(table.name), Tuple(table.schema.names), cache, ReentrantLock()
        )
    end
    return NamedTuple{names}(Tuple(sources))
end

function _raw_columns(table::ExportTable)
    # Field names can also occur in the export, so access internal fields
    # with getfield and reserve dot syntax for the raw data.
    cache = getfield(table, :cache)
    return lock(getfield(table, :lock)) do
        if isnothing(cache[])
            cache[] = open_report(getfield(table, :path)) do db
                name = getfield(table, :name)
                query = _source_table(db, name)
                isnothing(query) && throw(ArgumentError("report has no $name table"))
                return Tables.columntable(query)
            end
        end
        return cache[]
    end
end

Tables.columnnames(table::ExportTable) = getfield(table, :names)
Tables.getcolumn(table::ExportTable, key::Symbol) =
    Tables.getcolumn(_raw_columns(table), key)
Tables.getcolumn(table::ExportTable, i::Int) = Tables.getcolumn(_raw_columns(table), i)
Tables.schema(table::ExportTable) = Tables.schema(_raw_columns(table))
Tables.rows(table::ExportTable) = Tables.rows(_raw_columns(table))

function Base.show(io::IO, table::ExportTable)
    return print(io, getfield(table, :name), " with ", length(table), " columns")
end

end
