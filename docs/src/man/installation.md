# Installation Guide

```@contents
Pages = ["installation.md"]
Depth = 2:3
```

Here are the installation instructions for the package
[NsightSystems](https://github.com/singularitti/NsightSystems.jl).
If you have trouble installing it, please refer to our [Troubleshooting](@ref) page
for more information.

## Install Julia

First, you should install [Julia](https://julialang.org/). We recommend downloading it from
[its official website](https://julialang.org/downloads/).
The recommended way is to use the version manager
[Juliaup](https://github.com/JuliaLang/juliaup).

On Unix-like systems, install the latest Julia version by running this in your terminal:

```bash
curl -fsSL https://install.julialang.org | sh
```

On Windows, run

```bash
winget install julia -s msstore
```

Once installed, `julia` will be available via the command line interface. This will install
the Juliaup installation manager, which will automatically install Julia and help keep it up
to date. The command `juliaup` is also installed. To install different Julia versions, see
`juliaup --help`.
There is a [short video introduction to Juliaup](https://youtu.be/14zfdbzq5BM)
made by its authors.

Please follow the detailed instructions on its website if you have to
[build Julia from source](https://docs.julialang.org/en/v1/devdocs/build/build/).
Some computing centers may have Julia preinstalled. Please contact your administrator for
more information in that case.
Additional information can be found here:
[how to set up Julia on HPC systems](https://juliahpc.github.io/).

If you have [Homebrew](https://brew.sh) installed,
[open `Terminal.app`](https://support.apple.com/guide/terminal/open-or-quit-terminal-apd5265185d-f365-44cb-8b09-71a064a42125/mac)
and type

```bash
brew install julia
```

to install it as a [formula](https://docs.brew.sh/Formula-Cookbook).

If you are also using [macOS](https://en.wikipedia.org/wiki/MacOS) and want to install it as
a prebuilt binary app, use the [`julia-app` cask](https://formulae.brew.sh/cask/julia-app).
The following command uses its former name:

```bash
brew install --cask julia
```

### Which version should I pick?

Use Julia 1.9 or later to read SQLite files or to load formatted traces
as DataFrames. These features use Julia package extensions. With Julia
1.6.7 through 1.8 you can still analyze tables supplied directly to
NsightSystems.

## Install the package

Start Julia in your project directory with `julia --project=.`.
If you already have a local checkout of NsightSystems, start Julia in
the repository root and run

```julia
using Pkg
Pkg.instantiate()
using NsightSystems
```

To install the development version from GitHub, run the following in
the Julia REPL. This also works when NsightSystems is absent from your
registry.

```@repl
using Pkg
Pkg.update()
pkg"add https://github.com/singularitti/NsightSystems.jl"
```

## Optional packages

Press `]` in the Julia REPL to enter the package manager. For example,
to open SQLite exports, run

```julia-repl
pkg> add SQLite
```

Press Backspace to return to the Julia REPL and load the packages.

```julia
using NsightSystems, SQLite
```

| Package | When to use it |
| --- | --- |
| SQLite.jl | Read an existing SQLite export with [`Report`](@ref) or [`open_report`](@ref). |
| CSV.jl | Read a formatted CSV table with `CSV.File`. |
| DataFrames.jl | Convert an analysis result to a `DataFrame`. |
| Tables.jl | Access result columns and schemas with the Tables.jl interface. |
| Unitful.jl | Specify a time window or convert durations to another unit. |

To plot with Plots.jl, follow the
[NsightSystemsRecipes.jl installation guide](https://singularitti.github.io/NsightSystemsRecipes.jl/dev/man/installation/)
and load the packages together.

```julia
using NsightSystems, NsightSystemsRecipes, Plots
```

The [Examples](@ref) use data defined in Julia. To use a capture of
your own, see [Analyzing reports](@ref).

## Update the package

Please [watch](https://docs.github.com/en/account-and-profile/managing-subscriptions-and-notifications-on-github/setting-up-notifications/configuring-notifications#configuring-your-watch-settings-for-an-individual-repository)
our [GitHub repository](https://github.com/singularitti/NsightSystems.jl)
for new releases.
Once we release a new version, you can update NsightSystems by typing

```@repl
using Pkg
Pkg.update("NsightSystems")
Pkg.gc()
```

in the Julia REPL.

## Uninstall and then reinstall the package

Errors may occur if the package is improperly installed.
In this case, you may want to uninstall and reinstall the package. Here is how to do that:

1. To uninstall, in a Julia session, run

   ```julia-repl
   julia> using Pkg

   julia> Pkg.rm("NsightSystems")

   julia> Pkg.gc()
   ```

2. Press `Ctrl+D` to quit the current session. Start a new Julia session and
   reinstall NsightSystems.
