module DataFramesExt

using DataFrames: DataFrame
using Tables: rows

import NsightSystems.Recipes: load_trace, load_summary

load_trace(data::DataFrame; kwargs...) = DataFrame(load_trace(rows(data); kwargs...))
load_summary(data::DataFrame; kwargs...) = DataFrame(load_summary(rows(data); kwargs...))

end
