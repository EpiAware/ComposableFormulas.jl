@testitem "effects match a loop written by hand" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [
        (; age, place, week) for week in 1:4 for place in ("n", "s", "w")
            for age in (:child, :adult)
    ]
    R = effects(
        @formula(log(R) ~ 1 + age * week + (1 | place) + (week | place)), table
    )
    β = [0.2, -0.4, 0.1, 0.05]
    place = (σ = 0.3, z = [1.0, -0.5, 0.2])
    week_place = (σ = 0.1, z = [0.4, 0.0, -1.0])
    number = Dict("n" => 1, "s" => 2, "w" => 3)
    byhand = map(table) do row
        adult = row.age === :adult
        i = number[row.place]
        η = β[1] + β[2] * adult + β[3] * row.week + β[4] * adult * row.week
        η += place.σ * place.z[i] + week_place.σ * week_place.z[i] * row.week
        exp(η)
    end
    @test R((; fixed = β, place, week_place)) ≈ byhand rtol = 1.0e-12
    # The parameters are read by name, in any order.
    @test R((; week_place, place, fixed = β)) ≈ byhand rtol = 1.0e-12
end

@testitem "a vector of named tuples keeps the order of its rows" begin
    using ComposableFormulas: effects
    using StatsModels, Tables

    rows = [
        (place = :south, age = 30), (place = :north, age = 10),
        (place = :south, age = 20), (place = :north, age = 40),
    ]
    f = @formula(mu ~ 0 + age + (1 | place))
    θ = (fixed = [1.0], place = (σ = 100.0, z = [1.0, 2.0]))
    @test effects(f, rows)(θ) == [130.0, 210.0, 120.0, 240.0]
    columns = Tables.columntable(rows)
    @test effects(f, columns)(θ) == effects(f, rows)(θ)
    order = [3, 1, 4, 2]
    @test effects(effects(f, rows), rows[order])(θ) ==
        effects(f, rows)(θ)[order]
end

@testitem "a table without rows gives no numbers" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [(; age, x = 1.0) for age in (:child, :adult)]
    R = effects(@formula(log(R) ~ 1 + age * x + (1 | age) + (x | age)), table)
    group = (σ = 1.0, z = [1.0, 2.0])
    θ = (fixed = [0.1, 0.2, 0.3, 0.4], age = group, x_age = group)
    @test effects(R, table[1:0])(θ) == Float64[]
    none = effects(@formula(log(R) ~ 1 + age), table[1:0]; levels = table)
    @test none((; fixed = [0.1, 0.2])) == Float64[]
end

@testitem "the left side sets the link" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [(; x = 0.5), (; x = -2.0)]
    θ = (; fixed = [0.3, 0.7])
    η = [0.3 + 0.7 * 0.5, 0.3 - 0.7 * 2]
    @test effects(@formula(mu ~ x), table)(θ) ≈ η
    @test effects(@formula(log(R) ~ x), table)(θ) ≈ exp.(η)
    p = effects(@formula(logit(p) ~ x), table)
    @test p(θ) ≈ @. exp(η) / (1 + exp(η))
end

@testitem "groups are in the order they first appear in `levels`" begin
    using ComposableFormulas: effects
    using StatsModels

    people = [(; age, place) for place in (:n, :s) for age in (:old, :child)]
    f = @formula(mu ~ age + (1 | place))
    one = effects(f, people[4:4]; levels = people)
    @test coefnames(one) ==
        (fixed = ["(Intercept)", "age: child"], place = [:n, :s])
    θ = (fixed = [1.0, 2.0], place = (σ = 10.0, z = [1.0, 3.0]))
    @test one(θ) == [33.0]
    @test one(θ) == effects(f, people)(θ)[4:4]
    # A number after `|` is a group.
    @test coefnames(effects(@formula(mu ~ 0 + (1 | g)), (; g = [7, 2, 7]))) ==
        (; g = [7, 2])
end

@testitem "StatsModels terms work as they do there" begin
    using ComposableFormulas: effects
    using StatsModels

    table = (
        x = [1.0, 4.0, 9.0], holiday = [true, false, true], g = [:a, :b, :c],
    )
    θ = (; fixed = [2.0])
    @test effects(@formula(mu ~ 0 + sqrt(x)), table)(θ) == [2.0, 4.0, 6.0]
    @test effects(@formula(mu ~ 0 + holiday), table)(θ) == [2.0, 0.0, 2.0]
    @test effects(@formula(mu ~ 1), table)(θ) == [2.0, 2.0, 2.0]
    # Without an intercept, each value of a group has its own effect.
    @test effects(@formula(mu ~ 0 + g), table)((; fixed = [5.0, 6.0, 7.0])) ==
        [5.0, 6.0, 7.0]
    # A column without a missing value that could have one, and one of type Any.
    loose = (x = Union{Missing, Float64}[1, 2], y = Any[3, 4])
    @test effects(@formula(mu ~ 0 + x + y), loose)((; fixed = [1.0, 10.0])) ==
        [31.0, 42.0]
end

@testitem "the values are type stable and keep the parameters' type" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [(; g, x = 0.5) for g in (:a, :b)]
    R = effects(@formula(log(R) ~ 1 + g + (1 | g) + (x | g)), table)
    for T in (Float64, BigFloat)
        groups = (σ = T(0.1), z = T[1, 2])
        θ = (fixed = T[0.1, 0.2], g = groups, x_g = groups)
        @test (@inferred R(θ)) isa Vector{T}
    end
end

@testitem "errors say what to write" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [
        (; age, place, week = 1.0) for place in (:n, :s)
            for age in (:child, :adult)
    ]
    R = effects(@formula(log(R) ~ 1 + age + (1 | place)), table)
    fixed, z = [1.0, 2.0], [1.0, 2.0]
    @test_throws "place = (σ = 1 number, z = [2 numbers])" R((; fixed))
    @test_throws "place = (σ" R((; fixed, place = (; σ = 1.0, z), extra = 1))
    @test_throws "fixed = [2 numbers]" R(fixed)
    @test_throws "`fixed` has size 1" R(
        (fixed = [1.0], place = (; σ = 1.0, z))
    )
    @test_throws "`place.z` has size 1" R(
        (; fixed, place = (σ = 1.0, z = [1.0]))
    )
    @test_throws "`place` needs" R((; fixed, place = z))

    @test_throws "no column `aeg`" effects(@formula(mu ~ aeg), table)
    @test_throws "no known inverse" effects(@formula(round(mu) ~ age), table)
    @test_throws "has to be a name" effects(@formula(mu + sd ~ age), table)
    @test_throws "has no effects" effects(@formula(mu ~ 0), table)
    @test_throws "(1 | place) + (x | place)" effects(
        @formula(mu ~ (1 + week | place)), table
    )
    @test_throws "joined by `&`" effects(
        @formula(mu ~ (1 | place * age)), table
    )
    @test_throws "joined by `&`" effects(
        @formula(mu ~ (1 | place & log(week))), table
    )
    @test_throws "no column `day`" effects(
        @formula(mu ~ (1 | place & day)), table
    )
    @test_throws "a term of its own" effects(
        @formula(mu ~ week & (1 | place)), table
    )
    @test_throws "a column of numbers" effects(
        @formula(mu ~ (age | place)), table
    )
    @test_throws "called `fixed`" effects(
        @formula(mu ~ 1 + (1 | fixed)), (; fixed = [:a, :b])
    )
    @test_throws "not numbers" effects(
        @formula(mu ~ uppercase(g)), (; g = ["a", "b"])
    )
    @test_throws "missing in row 2" effects(
        @formula(mu ~ x), (; x = [1, missing])
    )
    @test_throws "`log(x)` is not finite in row 1" effects(
        @formula(mu ~ log(x)), (; x = [0.0, 1.0])
    )
    @test_throws "`x` is not finite in row 2" effects(
        @formula(mu ~ (x | g)), (x = [0.0, NaN], g = [:a, :b])
    )
    @test_throws "nothing to compare" effects(
        @formula(mu ~ g), (; g = [:a, :a])
    )
    @test_throws "`age` is `old` in row 1" effects(
        R, [(age = :old, place = :n)]
    )
    @test_throws "and 5 more" effects(
        @formula(mu ~ (1 | g)), (; g = [16]); levels = (; g = 1:15)
    )
end

@testitem "effects print as the call that builds them" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [(g = :a, x = 1.0), (g = :b, x = 2.0)]
    show_text(f, t = table) = sprint(show, effects(f, t))
    @test show_text(@formula(log(R) ~ 1 + g * x + sqrt(x) + (x | g))) ==
        "effects(@formula(log(R) ~ 1 + g + x + sqrt(x) + g & x + (x | g)), " *
        "2 rows)"
    @test show_text(@formula(mu ~ x), table[1:1]) ==
        "effects(@formula(mu ~ x), 1 row)"
end

@testitem "`by` gives an array whatever the order of the rows" begin
    using ComposableFormulas: effects
    using Dates, StatsModels

    start = Date(2026, 1, 1)
    table = [
        (; place, day = start + Day(d)) for d in 0:3 for place in (:s, :n, :w)
    ]
    f = @formula(mu ~ 0 + (1 | place) + (x | place))
    table = [(; row..., x = dayofyear(row.day)) for row in table]
    θ = (place = (σ = 10, z = [1, 2, 3]), x_place = (σ = 1, z = [1, 1, 1]))
    exact = [10 * i + d for i in 1:3, d in 1:4]
    M = effects(f, table; by = (:place, :day))
    @test (@inferred M(θ)) == exact
    order = [5, 12, 1, 3, 8, 2, 11, 4, 9, 6, 10, 7]
    # Places are in the order of `levels` in the parameters, and of the table
    # in the array.
    shuffled = effects(f, table[order]; levels = table, by = (:place, :day))
    @test (@inferred shuffled(θ)) == exact[[2, 3, 1], :]
    @test effects(M, table[order])(θ) == exact[[2, 3, 1], :]
    @test effects(f, table[order]; levels = table, by = (:day, :place))(θ) ==
        exact[[2, 3, 1], :]'
    @test effects(f, table[1:3]; by = :place)(θ) == exact[:, 1]
    @test size(effects(f, table; by = (:day, :x, :place)[[1, 3]])(θ)) == (4, 3)
    @test sprint(show, M) ==
        "effects(@formula(mu ~ 0 + (1 | place) + (x | place)), 12 rows; " *
        "by = (:place, :day))"

    @test_throws "no row for `place = w`, `day = 2026-01-04`" effects(
        f, table[1:11]; by = (:place, :day)
    )
    @test_throws "rows 1 and 13 are both for `place = s`" effects(
        f, table[[1:12; 1]]; by = (:place, :day)
    )
    @test_throws "no column `week`" effects(f, table; by = (:place, :week))
    @test_throws "a tuple of columns" effects(f, table; by = "place")
    @test_throws "different columns" effects(f, table; by = (:day, :day))
end

@testitem "one row gives one number" begin
    using ComposableFormulas: effects
    using StatsModels

    people = [(; age, place) for place in (:n, :s) for age in (:child, :adult)]
    R = effects(@formula(log(R) ~ 1 + age + (1 | place)), people)
    θ = (fixed = [0.1, 0.2], place = (σ = 0.5, z = [1.0, -1.0]))
    one = effects(R, (age = :adult, place = :s))
    @test (@inferred one(θ)) == R(θ)[4]
    @test effects(
        @formula(log(R) ~ 1 + age), (; age = :adult); levels = people
    )((; fixed = [0.1, 0.2])) ≈ exp(0.3)
    M = effects(R, people)
    @test M(θ) isa Vector
end

@testitem "terms with many groups match the columns of StatsModels" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [
        (; age, place, x = 0.1 * i, i) for (i, (age, place)) in
            enumerate(Iterators.product([:a, :b, :c], string.('a':'j')))
    ]
    table = vcat(table..., table[1:5]...)
    data = (
        age = [r.age for r in table], place = [r.place for r in table],
        x = [r.x for r in table],
    )
    formulas = (
        @formula(y ~ 0 + age & place), @formula(y ~ 1 + age * place),
        @formula(y ~ 1 + x + age & place), @formula(y ~ 0 + age & place & x),
        @formula(y ~ 1 + place * x * age),
        @formula(y ~ 1 + place & sqrt(x) & age),
    )
    for f in formulas
        # Sorted groups, so that StatsModels uses the same order.
        right = FormulaTerm(ConstantTerm(0), f.rhs)
        t = apply_schema(right, schema(f.rhs, data), StatisticalModel).rhs
        X = modelcols(t, data)
        β = [sin(j) for j in axes(X, 2)]
        R = effects(f, table)
        @test coefnames(R).fixed == coefnames(t)
        @test !isempty(R.parts.fixed.indexed)
        @test (@inferred R((; fixed = β))) ≈ X * β
        @test effects(R, table[7:7])((; fixed = β)) ≈ (X * β)[7:7]
        @test effects(R, table[1:0])((; fixed = β)) == Float64[]
    end
    @test_throws "not finite in row 2" effects(
        @formula(y ~ 0 + age & place & log(x)),
        vcat(table, [(; table[1]..., x = 0.0)])[[1; end; 2:(end - 1)]]
    )
end

@testitem "an offset is added and has no parameter" begin
    using ComposableFormulas: effects, offset
    using StatsModels

    table = [
        (; age, place, population) for (age, place, population) in
            zip([:a, :b, :a, :b], [:n, :n, :s, :s], [100, 250, 400, 1000])
    ]
    f = @formula(log(cases) ~ 1 + age + offset(log(population)) + (1 | place))
    E = effects(f, table)
    rate = effects(@formula(log(cases) ~ 1 + age + (1 | place)), table)
    θ = (fixed = [-3.0, 0.4], place = (σ = 0.2, z = [-1.0, 0.5]))
    population = [row.population for row in table]
    @test nameof(parentmodule(offset)) == :StatsAPI
    @test (@inferred E(θ)) ≈ population .* rate(θ)
    @test coefnames(E) == coefnames(rate)
    @test occursin("offset(log(population))", sprint(show, E))
    # Another table has its own offset.
    @test effects(E, (; age = :b, place = :s, population = 1))(θ) ≈
        rate(θ)[4]
    @test effects(E, table[1:0])(θ) == Float64[]

    both = effects(@formula(mu ~ offset(population) + offset(2)), table)
    @test both((; fixed = [1.0])) == population .+ 3
    @test_throws "no column `population`" effects(E, [(age = :a, place = :n)])
    @test_throws "`offset(log(population))` is not finite in row 2" effects(
        E, [table[1], (; table[2]..., population = 0)]
    )
    @test_throws "`offset(age)` gives values that are not numbers" effects(
        @formula(mu ~ 1 + offset(age)), table
    )
    @test_throws "a term of its own" effects(
        @formula(mu ~ 1 + age & offset(population)), table
    )
    @test_throws "needs `1` or the name of one column" effects(
        @formula(mu ~ (offset(population) | place)), table
    )
    @test_throws "needs one column" effects(
        @formula(mu ~ 1 + offset(population, age)), table
    )
    @test_throws "no effects" effects(
        @formula(mu ~ 0 + offset(population)), table
    )
end

@testitem "arithmetic that means something else in R is an error" begin
    using ComposableFormulas: effects, offset
    using Statistics: mean
    using StatsModels

    table = [(; x = 0.5i, week = i, age = isodd(i) ? :a : :b) for i in 1:6]
    given(f) = effects(f, table)
    @test_throws "start with `0 +`" given(@formula(mu ~ x - 1))
    @test_throws "start with `0 +`" given(@formula(mu ~ age - 1))
    @test_throws "`(1 + x) - x`" given(@formula(mu ~ 1 + x - x))
    @test_throws "`(1 + age) - x`" given(@formula(mu ~ 1 + age - x))
    @test_throws "does not give interactions" given(@formula(mu ~ (x + week)^2))
    pair = "Write one as `age & place`"
    @test_throws pair given(@formula(mu ~ age:x))
    @test_throws pair given(@formula(mu ~ ((1 | age):x)))
    @test_throws "write `age + age & place`" given(@formula(mu ~ 1 + age / x))
    one_row = "one row at a time"
    @test_throws one_row given(@formula(mu ~ 1 + mean(x)))
    @test_throws one_row given(@formula(mu ~ 1 + log(x / maximum(x))))
    @test_throws one_row given(@formula(mu ~ 1 + age & (x - mean(x))))
    @test_throws one_row given(@formula(mu ~ 1 + offset(log(x / sum(x)))))

    # Arithmetic on a column stays.
    θ = (; fixed = [1.0, 2.0])
    @test given(@formula(mu ~ 1 + (week - 5)))(θ) == 1 .+ 2 .* ((1:6) .- 5)
    @test given(@formula(mu ~ 1 + x^2))(θ) == 1 .+ 2 .* (0.5 .* (1:6)) .^ 2
    @test given(@formula(mu ~ -1 + x))((; fixed = [2.0])) == 1:6
    @test sprint(show, given(@formula(mu ~ 1 + (x > 2)))) ==
        "effects(@formula(mu ~ 1 + (x > 2)), 6 rows)"
end

@testitem "a centred group has the intercept of each place" begin
    using ComposableFormulas: effects
    using StatsModels

    table = [
        (; age, place, x = 0.1i) for (i, (age, place)) in
            enumerate(Iterators.product([:a, :b], [:n, :s, :e]))
    ]
    f = @formula(log(R) ~ 1 + age + (1 | place) + (x | place))
    plain = effects(f, vec(table))
    E = effects(f, vec(table); centred = :place)
    slopes = (σ = 0.2, z = [0.3, 0.1, -0.4])
    z = [0.5, -1.0, 0.2]
    θ = (fixed = [0.7, 0.3], place = (; σ = 0.6, z), x_place = slopes)
    level = 0.7 .+ 0.6 .* z
    centred = (; θ..., place = (; σ = 0.6, level))
    @test (@inferred E(centred)) ≈ plain(θ)
    @test effects(E, table[3])(centred) ≈ plain(θ)[3]
    @test coefnames(E) == coefnames(plain)
    @test endswith(sprint(show, E), "6 rows; centred = :place)")
    @test_throws "level = [3 numbers]" E(θ)

    given(f; centred = :place) = effects(f, vec(table); centred)
    @test_throws "needs an intercept" given(@formula(mu ~ 0 + x + (1 | place)))
    @test_throws "cannot be centred" given(@formula(mu ~ 1 + (x | place)))
    @test_throws "needs the term `(1 | age)`" given(f; centred = :age)
    @test_throws "only one group" given(f; centred = (:place, :age))
end

@testitem "groups made of several columns" begin
    using ComposableFormulas: ComposableFormulas, Parameter, effects, priors
    using Distributions
    using StatsModels

    # North has no Sunday, and years are groups after `|`.
    table = [
        (; day, place, year, week, pair = "day: $day & place: $place")
            for year in (2020, 2021) for week in 1.0:3.0
            for (day, place) in ((:sat, "N"), (:sun, "S"), (:sat, "S"))
    ]
    pairs = [
        "day: sat & place: N", "day: sun & place: S", "day: sat & place: S",
    ]
    f = @formula(log(R) ~ 1 + (1 | day & place) + (week | day & place))
    joined = @formula(log(R) ~ 1 + (1 | pair) + (week | pair))
    E, reference = effects(f, table), effects(joined, table)
    a, b = (σ = 0.3, z = [1.0, -0.5, 0.2]), (σ = 0.1, z = [0.4, 0.1, -1.0])
    θ = (; fixed = [0.2], day_place = a, week_day_place = b)
    @test (@inferred E(θ)) ==
        reference((; fixed = [0.2], pair = a, week_pair = b))
    @test coefnames(E).day_place == coefnames(E).week_day_place == pairs
    @test occursin("(1 | day & place) + (week | day & place)", sprint(show, E))

    # The names are those of an interaction in StatsModels.
    fixed = effects(@formula(y ~ 0 + day & place), table)
    @test issubset(pairs, coefnames(fixed).fixed)
    @test coefnames(
        effects(@formula(y ~ (1 | day & place & year)), table)
    ).day_place_year[1] == "day: sat & place: N & year: 2020"

    # Another table keeps the levels, and a new combination is an error.
    @test effects(E, table[2])(θ) == E(θ)[2]
    @test effects(E, table[[3, 1]])(θ) == E(θ)[[3, 1]]
    new = (; day = :sun, place = "N", week = 1.0)
    @test_throws "is `day: sun & place: N` in row 1" effects(E, new)
    levels = [(; day, place) for day in (:sat, :sun) for place in ("N", "S")]
    every = effects(f, table; levels)
    @test length(coefnames(every).day_place) == 4
    @test effects(every, new) isa ComposableFormulas.Effects
    # `levels` with one of the columns leaves the combinations to the table.
    @test coefnames(effects(f, table; levels = [(; day = :sat)])) ==
        coefnames(E)

    # Options take the name of the part.
    centred = effects(f, table; centred = (; day_place = pairs[1:2]))
    @test centred(
        (;
            θ.fixed, day_place = (; a.σ, level = 0.2 .+ a.σ .* a.z),
            week_day_place = b,
        )
    ) ≈ E(θ)
    @test effects(f, table; centred = :day_place) isa ComposableFormulas.Effects
    held = effects(f, table; priors = (; day_place = (; σ = Exponential(0.2))))
    @test priors(held).day_place.σ == Exponential(0.2)
    pooled(formula) = effects(
        f, table; separate = (; day_place = (; σ = formula))
    )
    spread = pooled(@formula(log(σ) ~ 0 + day))
    @test spread(
        merge(θ, (; day_place = (σ = (; fixed = log.([0.3, 0.6])), z = a.z)))
    ) ≈ effects(@formula(log(R) ~ 1 + (1 | pair) + (week | pair)), table)(
        (;
            fixed = [0.2], week_pair = b,
            pair = (σ = 1.0, z = [0.3, 0.6, 0.3] .* a.z),
        )
    )
    @test_throws "Use a column that several share" pooled(
        @formula(log(σ) ~ 1 + (1 | day & place))
    )

    # A slope of `day` in each place has the same name.
    clash = [(; day, place) for day in 1:3 for place in (:n, :s)]
    @test_throws "two parts of the formula are called `day_place`" effects(
        @formula(mu ~ (1 | day & place) + (day | place)), clash
    )

    # A term of another package gets one column.
    struct Bump end
    struct BumpTerm
        group::Symbol
        levels::Vector
    end
    (::Bump)(x) = x
    bump = Bump()
    ComposableFormulas.read_term(::Bump, columns, data, known, group) =
        BumpTerm(group, unique(known[group]))
    ComposableFormulas.parameters(b::BumpTerm) =
        (; height = Parameter(length(b.levels)))
    ComposableFormulas.at_rows(b::BumpTerm, data) =
        Int[findfirst(==(v), b.levels) for v in data[b.group]]
    ComposableFormulas.row_effects(at::Vector{Int}, θ) = θ.height[at]
    ComposableFormulas.labels(b::BumpTerm) = b.levels
    B = effects(@formula(mu ~ 0 + (bump(week) | day & place)), table)
    @test B((; bump_day_place = (; height = [1.0, 2.0, 3.0]))) ==
        repeat([1.0, 2.0, 3.0], 6)
end

@testitem "an intercept alone is one number for every row" begin
    using ComposableFormulas: effects, offset
    using StatsModels

    table = [(; place, day, x = 2.0) for place in (:n, :s) for day in 1:3]
    R = effects(@formula(log(R) ~ 1), table)
    @test (@inferred R((; fixed = [0.5]))) == fill(exp(0.5), 6)
    @test R((; fixed = [big"0.5"])) isa Vector{BigFloat}
    @test coefnames(R) == (; fixed = ["(Intercept)"])
    @test effects(R, table[1])((; fixed = [0.5])) == exp(0.5)
    @test isempty(effects(R, table[1:0])((; fixed = [0.5])))
    by_day = effects(@formula(mu ~ 1), table; by = (:place, :day))
    @test by_day((; fixed = [0.5])) == fill(0.5, 2, 3)
    @test effects(@formula(log(R) ~ 1 + offset(log(x))), table)(
        (; fixed = [0.5])
    ) ≈ fill(2 * exp(0.5), 6)
    # The result is the caller's to change.
    values = R((; fixed = [0.5]))
    values[1] = 0
    @test values[2] == R((; fixed = [0.5]))[1] == exp(0.5)

    # Beside groups, and with the intercept in their levels.
    θ = (; fixed = [0.5], place = (σ = 0.2, z = [1.0, -1.0]))
    expected = 0.5 .+ 0.2 .* repeat([1.0, -1.0]; inner = 3)
    f = @formula(mu ~ 1 + (1 | place))
    @test (@inferred effects(f, table)(θ)) ≈ expected
    level = 0.5 .+ 0.2 .* [1.0, -1.0]
    @test effects(f, table; centred = :place)(
        (; fixed = [0.5], place = (; σ = 0.2, level))
    ) ≈ expected
end

@testitem "a matrix with a row for each group of a table" begin
    using ComposableFormulas: ComposableFormulas, effects
    using StatsModels

    # The ages are not in order, and nobody in the south is 65.
    groups = [
        (; age, place) for place in (:north, :south) for age in (65, 0, 18)
            if (age, place) != (65, :south)
    ]
    rows = [(; group..., day) for day in 1:4 for group in groups]
    f = @formula(mu ~ 1 + age + place * day)
    θ = (; fixed = [0.1, 0.02, 0.5, -0.3, 0.07])
    exact = [
        0.1 + 0.02g.age + (g.place == :south) * (0.5 + 0.07d) - 0.3d
            for g in groups, d in 1:4
    ]
    E = effects(f, rows; by = (groups, :day))
    @test (@inferred E(θ)) ≈ exact
    # The order is that of `groups`, for any table and any order of the rows.
    order = sortperm(sin.(1:20))
    mixed = effects(f, rows[order]; levels = rows, by = (groups, :day))
    @test mixed(θ) ≈ exact
    @test effects(E, rows[order])(θ) ≈ exact
    @test effects(E, rows[[2:5; 1]])(θ) ≈ exact[:, 1:1]
    turned = [groups[i] for i in 5:-1:1]
    columns = (;
        place = [g.place for g in turned], age = [g.age for g in turned],
    )
    @test effects(f, rows; by = (:day, columns))(θ) ≈ exact[5:-1:1, :]'
    @test effects(f, rows[1:5]; by = (groups,))(θ) ≈ exact[:, 1]
    @test effects(E, rows[7])(θ) ≈ exact[2, 2]
    # A column of the groups that the formula does not read still counts.
    @test effects(@formula(mu ~ 0 + day), rows; by = (groups, :day))(
        (; fixed = [2])
    ) == [2d for _ in groups, d in 1:4]
    # Changing the table afterwards changes nothing.
    reverse!(groups)
    @test effects(E, rows)(θ) ≈ exact
    reverse!(groups)
    @test endswith(
        sprint(show, E), "20 rows; by = (5 groups of age & place, :day))"
    )

    given(rows, by) = effects(f, rows; by)
    @test_throws "no row for `age = 18`, `place = south`, `day = 4`" given(
        rows[1:19], (groups, :day)
    )
    @test_throws ["row 1 is for `age = 65`, `place = north`", "not in"] given(
        rows, (groups[2:5], :day)
    )
    @test_throws "rows 1 and 21 are both for `age = 65`" given(
        rows[[1:20; 1]], (groups, :day)
    )
    @test_throws "`age = 0`, `place = north` twice" given(
        rows, (groups[[1:5; 2]], :day)
    )
    @test_throws "different columns" given(rows, (groups, :place, :day))
    @test_throws "no column `sex`" given(
        rows, ([(; sex = :f), (; sex = :m)], :day)
    )
    @test_throws "`by = (groups, :day)`" given(rows, ((:age, :place), :day))
    @test_throws "`by = (groups, :day)`" given(rows, ((; age = 1), :day))
end
