module SQLiteExt

using SQLite: SQLite, DBInterface
import NsightSystems.Recipes: _source_table, _open_sqlite

function _open_sqlite(f, path::AbstractString)
    db = SQLite.DB(path)
    try
        DBInterface.execute(db, "PRAGMA query_only = ON")
        return f(db)
    finally
        DBInterface.close!(db)
    end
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

end
