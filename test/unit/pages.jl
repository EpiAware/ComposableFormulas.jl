# A page that says how to install the package also names the others its code
# loads. The docs environment has them all, so it can't show a missing name.
@testitem "Each page names the packages it loads" tags = [:quality] begin
    root = pkgdir(ComposableFormulas)
    docs = joinpath(root, "docs", "src")
    # The docs build writes these from the README and the `.jl` pages.
    is_built(path) = path == joinpath(docs, "index.md") ||
        (endswith(path, ".md") && isfile(first(splitext(path)) * ".jl"))
    pages = [joinpath(root, "README.md")]
    for (folder, _, files) in walkdir(docs), file in files
        path = joinpath(folder, file)
        endswith(file, r"\.(jl|md)") && !is_built(path) && push!(pages, path)
    end
    filter!(p -> contains(read(p, String), "Pkg.add("), pages)
    @test length(pages) > 5

    # The names before a `:`, over as many lines as end with a comma.
    loads = r"^(?:using|import) ((?:[^\n]*,\n)*[^\n]*)"m
    known = Set(["ComposableFormulas", "Pkg"])
    @testset "$(relpath(page, root))" for page in pages
        text = read(page, String)
        loaded = Set{String}()
        for found in eachmatch(loads, text)
            names = split(first(split(found[1], ':')), ',')
            union!(loaded, first.(split.(strip.(names), '.')))
        end
        sentence = match(r"^(?:# )?The .* also uses (.*)\.$"m, text)
        @test sentence !== nothing
        sentence === nothing && continue
        plain = replace(sentence[1], r"`[^`]*`" => "")
        named = Set(m.match for m in eachmatch(r"\b[A-Z]\w+", plain))
        @test isempty(setdiff(loaded, named, known))
        @test isempty(setdiff(named, loaded))
    end
end
