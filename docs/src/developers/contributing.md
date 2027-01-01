# Contributing

```@contents
Pages = ["contributing.md"]
Depth = 2:3
```

Welcome! This document explains some ways you can contribute to NsightSystems.

## Code of conduct

This project and everyone participating in it are governed by the
[Contributor Covenant Code of Conduct](https://github.com/MineralsCloud/.github/blob/main/CODE_OF_CONDUCT.md).
By participating, you are expected to uphold this code.

## Join the community forum

First up, join the [community forum](https://github.com/singularitti/NsightSystems.jl/discussions).

The forum is a good place to ask questions about how to use NsightSystems. You can also
use the forum to discuss possible feature requests and bugs before raising a
GitHub issue (more on this below).

Aside from asking questions, the easiest way you can contribute to NsightSystems is to
help answer questions on the forum!

## Improve the documentation

Chances are, if you asked (or answered) a question on the community forum, then
it is a sign that the [documentation](https://singularitti.github.io/NsightSystems.jl/dev/) could be
improved. Moreover, since it is your question, you are probably the best-placed
person to improve it!

The docs are written in Markdown and are built using
[`Documenter.jl`](https://github.com/JuliaDocs/Documenter.jl).
You can find the source of all the docs
[here](https://github.com/singularitti/NsightSystems.jl/tree/main/docs).

If your change is small (like fixing typos or correcting one or two sentences),
the easiest way to do this is via GitHub's online editor. (GitHub has
[help](https://help.github.com/articles/editing-files-in-another-user-s-repository/)
on how to do this.)

If your change is larger or touches multiple files, you will need to make the
change locally and then use Git to submit a
[pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests).
(See [Contribute code to NsightSystems](@ref) below for more on this.)

## File a bug report

Another way to contribute to NsightSystems is to file
[bug reports](https://github.com/singularitti/NsightSystems.jl/issues/new).

If an issue template is provided, make sure you read the instructions
before posting.

!!! tip
    If you're unsure whether you have a real bug, post on the
    [community forum](https://github.com/singularitti/NsightSystems.jl/discussions)
    first. Someone will either help you fix the problem or let you know the
    most appropriate place to open a bug report.

When reporting a problem with an export, include the Nsight Systems
version, the Julia version, and the relevant table and column names.
If possible, reproduce the problem with a named tuple of tables like the
one in [Analyzing reports](@ref). Check for sensitive paths, process names,
and application data before sharing any trace.

## Contribute code to NsightSystems

Finally, you can also contribute code to NsightSystems!

!!! warning
    If you do not have experience with Git, GitHub, and Julia development, the
    first steps can be a little daunting. However, there are lots of tutorials
    available online, including:
    - [GitHub](https://guides.github.com/activities/hello-world/)
    - [Git and GitHub](https://try.github.io/)
    - [Git](https://git-scm.com/book/en/v2)
    - [Julia package development](https://pkgdocs.julialang.org/v1/managing-packages/#developing)

Once you are familiar with Git and GitHub, the workflow for contributing code to
NsightSystems is similar to the following:

### Step 1: decide what to work on

The first step is to find an [open issue](https://github.com/singularitti/NsightSystems.jl/issues)
(or open a new one) for the problem you want to solve. Then, _before_ spending
too much time on it, discuss what you are planning to do in the issue to see if
other contributors are fine with your proposed changes. Getting feedback early can
improve code quality and avoid time spent writing code that does not get merged into
NsightSystems.

!!! tip
    At this point, remember to be patient and polite; you may get a _lot_ of
    comments on your issue! However, do not be afraid! Comments mean that people are
    willing to help you improve the code that you are contributing to NsightSystems.

### Step 2: fork NsightSystems

Go to [https://github.com/singularitti/NsightSystems.jl](https://github.com/singularitti/NsightSystems.jl)
and click the "Fork" button in the top-right corner. This will create a copy of
NsightSystems under your GitHub account.

### Step 3: install NsightSystems locally

As in the [Installation Guide](@ref), open the Julia REPL and run:

```@repl
using Pkg
Pkg.update()
Pkg.develop("NsightSystems")
```

Then the package will be cloned to your local machine. On *nix systems, the default path is
`~/.julia/dev/NsightSystems` unless you modify the
[`JULIA_DEPOT_PATH`](https://docs.julialang.org/en/v1/manual/environment-variables/#JULIA_DEPOT_PATH)
or [`JULIA_PKG_DEVDIR`](https://docs.julialang.org/en/v1/manual/environment-variables/#JULIA_PKG_DEVDIR)
environment variable. If you're on
Windows, this will be `C:\\Users\\<my_name>\\.julia\\dev\\NsightSystems`.
In the following text, we will call it `PKGROOT`.

Go to `PKGROOT`, start a new Julia session with the project activated, and run

```@repl
using Pkg
Pkg.instantiate()
```

to instantiate the project.

### Step 4: check out a new branch

!!! note
    In the following, replace any instance of `GITHUB_ACCOUNT` with your GitHub
    username.

The next step is to check out a development branch. In a terminal (or command
prompt on Windows), run:

```bash
$ cd ~/.julia/dev/NsightSystems

$ git remote add GITHUB_ACCOUNT https://github.com/GITHUB_ACCOUNT/NsightSystems.jl.git

$ git checkout main

$ git pull

$ git checkout -b my_new_branch
```

### Step 5: make changes

Now make any changes to the source code inside the `~/.julia/dev/NsightSystems`
directory.

Make sure you:

- Follow our [Style Guide](@ref) and [Run JuliaFormatter](@ref).
- Add tests and documentation for any changes or new features.

!!! tip
    When you change the source code, you will need to restart Julia for the
    changes to take effect. If this is a pain, install
    [`Revise.jl`](https://github.com/timholy/Revise.jl).

### Step 6a: test your code changes

To test that your changes work, run the NsightSystems test suite by opening Julia and
running:

```julia-repl
julia> cd(joinpath(DEPOT_PATH[1], "dev", "NsightSystems"))

julia> using Pkg

julia> Pkg.activate(".")
  Activating new project at `~/.julia/dev/NsightSystems`

julia> Pkg.test()
```

!!! warning
    Running the tests might take a long time.

!!! tip
    If you are using `Revise.jl`, you can also run the tests by calling `include`:

    ```julia-repl
    include("test/runtests.jl")
    ```

    This can be faster if you want to re-run the tests multiple times.

### Step 6b: test your documentation changes

Open Julia and run the following commands. In the last line, use
`include("make.jl")` because you are already in the `docs` directory.

```julia-repl
julia> cd(joinpath(DEPOT_PATH[1], "dev", "NsightSystems", "docs"))

julia> using Pkg

julia> Pkg.activate(".")
  Activating new project at `~/.julia/dev/NsightSystems/docs`

julia> Pkg.develop(path="..")

julia> Pkg.instantiate()

julia> include("make.jl")
```

After a while, a folder `PKGROOT/docs/build` will appear. Open
`PKGROOT/docs/build/index.html` with your favorite browser, and have fun!

!!! warning
    Building the documentation might take a long time.

!!! tip
    If there's a problem with the tests that you don't know how to fix, don't
    worry. Continue to step 7, and one of the NsightSystems contributors will comment
    on your pull request, telling you how to fix things.

### Step 7: make a pull request

Once you've made changes, you're ready to push the changes to GitHub. Run:

```bash
$ cd ~/.julia/dev/NsightSystems

$ git add .

$ git commit -m "A descriptive message of the changes"

$ git push -u GITHUB_ACCOUNT my_new_branch
```

Then go to [our pull request page](https://github.com/singularitti/NsightSystems.jl/pulls)
and follow the instructions that pop up to open a pull request.

### Step 8: respond to comments

At this point, remember to be patient and polite; you may get a _lot_ of
comments on your pull request! However, do not be afraid! A lot of comments
mean that people are willing to help you improve the code that you are
contributing to NsightSystems.

To respond to the comments, go back to step 5, make any changes, test the
changes in step 6, and then make a new commit in step 7. Your PR will
automatically update.

### Step 9: cleaning up

Once the PR is merged, clean up your Git repository for the
next contribution!

```bash
$ cd ~/.julia/dev/NsightSystems

$ git checkout main

$ git pull
```

!!! note
    If you have suggestions to improve this guide, please make a pull request!
    It's particularly helpful if you do this after your first pull request
    because you'll know all the parts that could be explained better.

Thanks for contributing to NsightSystems!
