@testitem "effects match a loop written by hand" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = [
        (; age, place, week) for week in 1:4 for place in ("n", "s", "w")
            for age in (:child, :adult)
    ]
    R = predictor(
        @formula(log(R) ~ 1 + age * week + (1 | place) + (week | place)), table
    )
    intercept, coef = 0.2, [-0.4, 0.1, 0.05]
    place = (σ = 0.3, z = [1.0, -0.5, 0.2])
    week_place = (σ = 0.1, z = [0.4, 0.0, -1.0])
    number = Dict("n" => 1, "s" => 2, "w" => 3)
    byhand = map(table) do row
        adult = row.age === :adult
        i = number[row.place]
        η = intercept + coef[1] * adult + coef[2] * row.week
        η += coef[3] * adult * row.week
        η += place.σ * place.z[i] + week_place.σ * week_place.z[i] * row.week
        exp(η)
    end
    @test R((; intercept, coef, place, week_place)) ≈ byhand rtol = 1.0e-12
    # The parameters are read by name, in any order.
    @test R((; week_place, place, coef, intercept)) ≈ byhand rtol = 1.0e-12
end

@testitem "a vector of named tuples keeps the order of its rows" begin
    using ComposableFormulas: predictor
    using StatsModels, Tables

    rows = [
        (place = :south, age = 30), (place = :north, age = 10),
        (place = :south, age = 20), (place = :north, age = 40),
    ]
    f = @formula(mu ~ 0 + age + (1 | place))
    θ = (coef = [1.0], place = (σ = 100.0, z = [1.0, 2.0]))
    @test predictor(f, rows)(θ) == [130.0, 210.0, 120.0, 240.0]
    columns = Tables.columntable(rows)
    @test predictor(f, columns)(θ) == predictor(f, rows)(θ)
    order = [3, 1, 4, 2]
    @test predictor(predictor(f, rows), rows[order])(θ) ==
        predictor(f, rows)(θ)[order]
end

@testitem "a table without rows gives no numbers" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = [(; age, x = 1.0) for age in (:child, :adult)]
    R = predictor(@formula(log(R) ~ 1 + age * x + (1 | age) + (x | age)), table)
    group = (σ = 1.0, z = [1.0, 2.0])
    θ = (intercept = 0.1, coef = [0.2, 0.3, 0.4], age = group, x_age = group)
    @test predictor(R, table[1:0])(θ) == Float64[]
    none = predictor(@formula(log(R) ~ 1 + age), table[1:0]; levels = table)
    @test none((intercept = 0.1, coef = [0.2])) == Float64[]
end

@testitem "the left side sets the link" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = [(; x = 0.5), (; x = -2.0)]
    θ = (intercept = 0.3, coef = [0.7])
    η = [0.3 + 0.7 * 0.5, 0.3 - 0.7 * 2]
    @test predictor(@formula(mu ~ x), table)(θ) ≈ η
    @test predictor(@formula(log(R) ~ x), table)(θ) ≈ exp.(η)
    p = predictor(@formula(logit(p) ~ x), table)
    @test p(θ) ≈ @. exp(η) / (1 + exp(η))
end

@testitem "groups are in the order they first appear in `levels`" begin
    using ComposableFormulas: predictor
    using StatsModels

    people = [(; age, place) for place in (:n, :s) for age in (:old, :child)]
    f = @formula(mu ~ age + (1 | place))
    one = predictor(f, people[4:4]; levels = people)
    @test coefnames(one) ==
        (coef = ["age: child"], place = [:n, :s])
    θ = (intercept = 1.0, coef = [2.0], place = (σ = 10.0, z = [1.0, 3.0]))
    @test one(θ) == [33.0]
    @test one(θ) == predictor(f, people)(θ)[4:4]
    # A number after `|` is a group.
    @test coefnames(predictor(@formula(mu ~ 0 + (1 | g)), (; g = [7, 2, 7]))) ==
        (; g = [7, 2])
end

@testitem "StatsModels terms work as they do there" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = (
        x = [1.0, 4.0, 9.0], holiday = [true, false, true], g = [:a, :b, :c],
    )
    θ = (; coef = [2.0])
    @test predictor(@formula(mu ~ 0 + sqrt(x)), table)(θ) == [2.0, 4.0, 6.0]
    @test predictor(@formula(mu ~ 0 + holiday), table)(θ) == [2.0, 0.0, 2.0]
    @test predictor(@formula(mu ~ 1), table)((; intercept = 2.0)) ==
        [2.0, 2.0, 2.0]
    # Without an intercept, each value of a group has its own effect.
    @test predictor(@formula(mu ~ 0 + g), table)((; coef = [5.0, 6.0, 7.0])) ==
        [5.0, 6.0, 7.0]
    # A column without a missing value that could have one, and one of type Any.
    loose = (x = Union{Missing, Float64}[1, 2], y = Any[3, 4])
    @test predictor(@formula(mu ~ 0 + x + y), loose)((; coef = [1.0, 10.0])) ==
        [31.0, 42.0]
end

@testitem "the values are type stable and keep the parameters' type" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = [(; g, x = 0.5) for g in (:a, :b)]
    R = predictor(@formula(log(R) ~ 1 + g + (1 | g) + (x | g)), table)
    for T in (Float64, BigFloat)
        groups = (σ = T(0.1), z = T[1, 2])
        θ = (intercept = T(0.1), coef = T[0.2], g = groups, x_g = groups)
        @test (@inferred R(θ)) isa Vector{T}
    end
end

@testitem "errors say what to write" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = [
        (; age, place, week = 1.0) for place in (:n, :s)
            for age in (:child, :adult)
    ]
    R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), table)
    intercept, coef, z = 1.0, [2.0], [1.0, 2.0]
    @test_throws "place = (σ = 1 number, z = [2 numbers])" R(
        (; intercept, coef)
    )
    @test_throws "place = (σ" R(
        (; intercept, coef, place = (; σ = 1.0, z), extra = 1)
    )
    @test_throws "(intercept = 1 number, coef = [1 number], " R(coef)
    @test_throws "`intercept` has to be one number" R(
        (; intercept = [1.0], coef, place = (; σ = 1.0, z))
    )
    @test_throws "`coef` has size 2" R(
        (; intercept, coef = [1.0, 2.0], place = (; σ = 1.0, z))
    )
    @test_throws "`place.z` has size 1" R(
        (; intercept, coef, place = (σ = 1.0, z = [1.0]))
    )
    @test_throws "`place` needs" R((; intercept, coef, place = z))

    @test_throws "no column `aeg`" predictor(@formula(mu ~ aeg), table)
    @test_throws "no known inverse" predictor(@formula(round(mu) ~ age), table)
    @test_throws "has to be a name" predictor(@formula(mu + sd ~ age), table)
    @test_throws "has no effects" predictor(@formula(mu ~ 0), table)
    @test_throws "(1 | place) + (x | place)" predictor(
        @formula(mu ~ (1 + week | place)), table
    )
    @test_throws "joined by `&`" predictor(
        @formula(mu ~ (1 | place * age)), table
    )
    @test_throws "joined by `&`" predictor(
        @formula(mu ~ (1 | place & log(week))), table
    )
    @test_throws "no column `day`" predictor(
        @formula(mu ~ (1 | place & day)), table
    )
    @test_throws "a term of its own" predictor(
        @formula(mu ~ week & (1 | place)), table
    )
    @test_throws "a column of numbers" predictor(
        @formula(mu ~ (age | place)), table
    )
    @test_throws "called `coef`" predictor(
        @formula(mu ~ 1 + (1 | coef)), (; coef = [:a, :b])
    )
    @test_throws "called `intercept`" predictor(
        @formula(mu ~ 0 + (1 | intercept)), (; intercept = [:a, :b])
    )
    for name in (:intercept, :coef), x in ([1.0, 2.0], [:a, :b])
        @test_throws "called `$name`" predictor(
            term(:mu) ~ term(1) + term(name), NamedTuple{(name,)}((x,))
        )
    end
    # Inside a function or an interaction the name is another.
    inside = @formula(mu ~ 0 + exp(coef) + coef & intercept)
    @test coefnames(predictor(inside, (; coef = [0, 1], intercept = [1, 2]))) ==
        (; coef = ["exp(coef)", "coef & intercept"])
    @test_throws "not numbers" predictor(
        @formula(mu ~ uppercase(g)), (; g = ["a", "b"])
    )
    @test_throws "missing in row 2" predictor(
        @formula(mu ~ x), (; x = [1, missing])
    )
    @test_throws "`log(x)` is not finite in row 1" predictor(
        @formula(mu ~ log(x)), (; x = [0.0, 1.0])
    )
    @test_throws "`x` is not finite in row 2" predictor(
        @formula(mu ~ (x | g)), (x = [0.0, NaN], g = [:a, :b])
    )
    @test_throws "nothing to compare" predictor(
        @formula(mu ~ g), (; g = [:a, :a])
    )
    @test_throws "`age` is `old` in row 1" predictor(
        R, [(age = :old, place = :n)]
    )
    @test_throws "and 5 more" predictor(
        @formula(mu ~ (1 | g)), (; g = [16]); levels = (; g = 1:15)
    )
end

@testitem "effects print as the call that builds them" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = [(g = :a, x = 1.0), (g = :b, x = 2.0)]
    show_text(f, t = table) = sprint(show, predictor(f, t))
    @test show_text(@formula(log(R) ~ 1 + g * x + sqrt(x) + (x | g))) ==
        "predictor(@formula(log(R) ~ 1 + g + x + sqrt(x) + g & x + (x | g)), " *
        "2 rows)"
    @test show_text(@formula(mu ~ x), table[1:1]) ==
        "predictor(@formula(mu ~ x), 1 row)"
end

@testitem "`by` gives an array whatever the order of the rows" begin
    using ComposableFormulas: predictor
    using Dates, StatsModels

    start = Date(2026, 1, 1)
    table = [
        (; place, day = start + Day(d)) for d in 0:3 for place in (:s, :n, :w)
    ]
    f = @formula(mu ~ 0 + (1 | place) + (x | place))
    table = [(; row..., x = dayofyear(row.day)) for row in table]
    θ = (place = (σ = 10, z = [1, 2, 3]), x_place = (σ = 1, z = [1, 1, 1]))
    exact = [10 * i + d for i in 1:3, d in 1:4]
    M = predictor(f, table; by = (:place, :day))
    @test (@inferred M(θ)) == exact
    order = [5, 12, 1, 3, 8, 2, 11, 4, 9, 6, 10, 7]
    # Places are in the order of `levels` in the parameters, and of the table
    # in the array.
    shuffled = predictor(f, table[order]; levels = table, by = (:place, :day))
    @test (@inferred shuffled(θ)) == exact[[2, 3, 1], :]
    @test predictor(M, table[order])(θ) == exact[[2, 3, 1], :]
    @test predictor(f, table[order]; levels = table, by = (:day, :place))(θ) ==
        exact[[2, 3, 1], :]'
    @test predictor(f, table[1:3]; by = :place)(θ) == exact[:, 1]
    turned = predictor(f, table; by = (:day, :x, :place)[[1, 3]])
    @test size(turned(θ)) == (4, 3)
    @test sprint(show, M) ==
        "predictor(@formula(mu ~ 0 + (1 | place) + (x | place)), 12 rows; " *
        "by = (:place, :day))"

    @test_throws "no row for `place = w`, `day = 2026-01-04`" predictor(
        f, table[1:11]; by = (:place, :day)
    )
    @test_throws "rows 1 and 13 are both for `place = s`" predictor(
        f, table[[1:12; 1]]; by = (:place, :day)
    )
    @test_throws "no column `week`" predictor(f, table; by = (:place, :week))
    @test_throws "a tuple of columns" predictor(f, table; by = "place")
    @test_throws "different columns" predictor(f, table; by = (:day, :day))
end

@testitem "one row gives one number" begin
    using ComposableFormulas: predictor
    using StatsModels

    people = [(; age, place) for place in (:n, :s) for age in (:child, :adult)]
    R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)
    θ = (intercept = 0.1, coef = [0.2], place = (σ = 0.5, z = [1.0, -1.0]))
    one = predictor(R, (age = :adult, place = :s))
    @test (@inferred one(θ)) == R(θ)[4]
    @test predictor(
        @formula(log(R) ~ 1 + age), (; age = :adult); levels = people
    )((intercept = 0.1, coef = [0.2])) ≈ exp(0.3)
    M = predictor(R, people)
    @test M(θ) isa Vector
end

@testitem "terms with many groups match the columns of StatsModels" begin
    using ComposableFormulas: predictor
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
        R = predictor(f, table)
        has_intercept = first(coefnames(t)) == "(Intercept)"
        θ = has_intercept ? (intercept = β[1], coef = β[2:end]) : (; coef = β)
        @test coefnames(R).coef == coefnames(t)[(1 + has_intercept):end]
        @test !isempty(R.parts.coef.indexed)
        @test (@inferred R(θ)) ≈ X * β
        @test predictor(R, table[7:7])(θ) ≈ (X * β)[7:7]
        @test predictor(R, table[1:0])(θ) == Float64[]
    end
    @test_throws "not finite in row 2" predictor(
        @formula(y ~ 0 + age & place & log(x)),
        vcat(table, [(; table[1]..., x = 0.0)])[[1; end; 2:(end - 1)]]
    )
end

@testitem "an offset is added and has no parameter" begin
    using ComposableFormulas: predictor, offset
    using StatsModels

    table = [
        (; age, place, population) for (age, place, population) in
            zip([:a, :b, :a, :b], [:n, :n, :s, :s], [100, 250, 400, 1000])
    ]
    f = @formula(log(cases) ~ 1 + age + offset(log(population)) + (1 | place))
    E = predictor(f, table)
    rate = predictor(@formula(log(cases) ~ 1 + age + (1 | place)), table)
    θ = (intercept = -3.0, coef = [0.4], place = (σ = 0.2, z = [-1.0, 0.5]))
    population = [row.population for row in table]
    @test nameof(parentmodule(offset)) == :StatsAPI
    @test (@inferred E(θ)) ≈ population .* rate(θ)
    @test coefnames(E) == coefnames(rate)
    @test occursin("offset(log(population))", sprint(show, E))
    # Another table has its own offset.
    @test predictor(E, (; age = :b, place = :s, population = 1))(θ) ≈
        rate(θ)[4]
    @test predictor(E, table[1:0])(θ) == Float64[]

    both = predictor(@formula(mu ~ offset(population) + offset(2)), table)
    @test both((; intercept = 1.0)) == population .+ 3
    @test_throws "no column `population`" predictor(E, [(age = :a, place = :n)])
    @test_throws "`offset(log(population))` is not finite in row 2" predictor(
        E, [table[1], (; table[2]..., population = 0)]
    )
    @test_throws "`offset(age)` gives values that are not numbers" predictor(
        @formula(mu ~ 1 + offset(age)), table
    )
    @test_throws "a term of its own" predictor(
        @formula(mu ~ 1 + age & offset(population)), table
    )
    @test_throws "needs `1` or the name of one column" predictor(
        @formula(mu ~ (offset(population) | place)), table
    )
    @test_throws "needs one column" predictor(
        @formula(mu ~ 1 + offset(population, age)), table
    )
    @test_throws "no effects" predictor(
        @formula(mu ~ 0 + offset(population)), table
    )
end

@testitem "arithmetic that means something else in R is an error" begin
    using ComposableFormulas: predictor, offset
    using Statistics: mean
    using StatsModels

    table = [(; x = 0.5i, week = i, age = isodd(i) ? :a : :b) for i in 1:6]
    given(f) = predictor(f, table)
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
    θ = (intercept = 1.0, coef = [2.0])
    @test given(@formula(mu ~ 1 + (week - 5)))(θ) == 1 .+ 2 .* ((1:6) .- 5)
    @test given(@formula(mu ~ 1 + x^2))(θ) == 1 .+ 2 .* (0.5 .* (1:6)) .^ 2
    @test given(@formula(mu ~ -1 + x))((; coef = [2.0])) == 1:6
    @test sprint(show, given(@formula(mu ~ 1 + (x > 2)))) ==
        "predictor(@formula(mu ~ 1 + (x > 2)), 6 rows)"
end

@testitem "a centred group has the intercept of each place" begin
    using ComposableFormulas: predictor
    using StatsModels

    table = [
        (; age, place, x = 0.1i) for (i, (age, place)) in
            enumerate(Iterators.product([:a, :b], [:n, :s, :e]))
    ]
    f = @formula(log(R) ~ 1 + age + (1 | place) + (x | place))
    plain = predictor(f, vec(table))
    E = predictor(f, vec(table); centred = :place)
    slopes = (σ = 0.2, z = [0.3, 0.1, -0.4])
    z = [0.5, -1.0, 0.2]
    θ = (
        intercept = 0.7, coef = [0.3], place = (; σ = 0.6, z),
        x_place = slopes,
    )
    level = 0.7 .+ 0.6 .* z
    centred = (; θ..., place = (; σ = 0.6, level))
    @test (@inferred E(centred)) ≈ plain(θ)
    @test predictor(E, table[3])(centred) ≈ plain(θ)[3]
    @test coefnames(E) == coefnames(plain)
    @test endswith(sprint(show, E), "6 rows; centred = :place)")
    @test_throws "level = [3 numbers]" E(θ)

    given(f; centred = :place) = predictor(f, vec(table); centred)
    @test_throws "needs an intercept" given(@formula(mu ~ 0 + x + (1 | place)))
    @test_throws "cannot be centred" given(@formula(mu ~ 1 + (x | place)))
    @test_throws "needs the term `(1 | age)`" given(f; centred = :age)
    @test_throws "only one group" given(f; centred = (:place, :age))
end

@testitem "groups made of several columns" begin
    using ComposableFormulas: ComposableFormulas, Parameter, predictor
    using InferenceAdapters: priors, uncertain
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
    E, reference = predictor(f, table), predictor(joined, table)
    a, b = (σ = 0.3, z = [1.0, -0.5, 0.2]), (σ = 0.1, z = [0.4, 0.1, -1.0])
    θ = (; intercept = 0.2, day_place = a, week_day_place = b)
    @test (@inferred E(θ)) ==
        reference((; intercept = 0.2, pair = a, week_pair = b))
    @test coefnames(E).day_place == coefnames(E).week_day_place == pairs
    @test occursin("(1 | day & place) + (week | day & place)", sprint(show, E))

    # The names are those of an interaction in StatsModels.
    alone = predictor(@formula(y ~ 0 + day & place), table)
    @test issubset(pairs, coefnames(alone).coef)
    @test coefnames(
        predictor(@formula(y ~ (1 | day & place & year)), table)
    ).day_place_year[1] == "day: sat & place: N & year: 2020"

    # Another table keeps the levels, and a new combination is an error.
    @test predictor(E, table[2])(θ) == E(θ)[2]
    @test predictor(E, table[[3, 1]])(θ) == E(θ)[[3, 1]]
    new = (; day = :sun, place = "N", week = 1.0)
    @test_throws "is `day: sun & place: N` in row 1" predictor(E, new)
    levels = [(; day, place) for day in (:sat, :sun) for place in ("N", "S")]
    every = predictor(f, table; levels)
    @test length(coefnames(every).day_place) == 4
    @test predictor(every, new) isa ComposableFormulas.Predictor
    # `levels` with one of the columns leaves the combinations to the table.
    @test coefnames(predictor(f, table; levels = [(; day = :sat)])) ==
        coefnames(E)

    # Options take the name of the part.
    centred = predictor(f, table; centred = (; day_place = pairs[1:2]))
    @test centred(
        (;
            θ.intercept, day_place = (; a.σ, level = 0.2 .+ a.σ .* a.z),
            week_day_place = b,
        )
    ) ≈ E(θ)
    @test predictor(f, table; centred = :day_place) isa
        ComposableFormulas.Predictor
    held = uncertain(
        predictor(f, table), (:day_place, :σ) => Exponential(0.2)
    )
    @test priors(held).day_place.σ == Exponential(0.2)
    pooled(formula) = predictor(
        f, table; separate = (; day_place = (; σ = formula))
    )
    spread = pooled(@formula(log(σ) ~ 0 + day))
    @test spread(
        merge(θ, (; day_place = (σ = (; coef = log.([0.3, 0.6])), z = a.z)))
    ) ≈ predictor(@formula(log(R) ~ 1 + (1 | pair) + (week | pair)), table)(
        (;
            intercept = 0.2, week_pair = b,
            pair = (σ = 1.0, z = [0.3, 0.6, 0.3] .* a.z),
        )
    )
    @test_throws "Use a column that several share" pooled(
        @formula(log(σ) ~ 1 + (1 | day & place))
    )

    # A slope of `day` in each place has the same name.
    clash = [(; day, place) for day in 1:3 for place in (:n, :s)]
    @test_throws "two parts of the formula are called `day_place`" predictor(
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
    B = predictor(@formula(mu ~ 0 + (bump(week) | day & place)), table)
    @test B((; bump_day_place = (; height = [1.0, 2.0, 3.0]))) ==
        repeat([1.0, 2.0, 3.0], 6)
end

@testitem "an intercept alone is one number for every row" begin
    using ComposableFormulas: predictor, offset
    using StatsModels

    table = [(; place, day, x = 2.0) for place in (:n, :s) for day in 1:3]
    R = predictor(@formula(log(R) ~ 1), table)
    @test (@inferred R((; intercept = 0.5))) == fill(exp(0.5), 6)
    @test R((; intercept = big"0.5")) isa Vector{BigFloat}
    @test coefnames(R) == (;)
    @test predictor(R, table[1])((; intercept = 0.5)) == exp(0.5)
    @test isempty(predictor(R, table[1:0])((; intercept = 0.5)))
    by_day = predictor(@formula(mu ~ 1), table; by = (:place, :day))
    @test by_day((; intercept = 0.5)) == fill(0.5, 2, 3)
    @test predictor(@formula(log(R) ~ 1 + offset(log(x))), table)(
        (; intercept = 0.5)
    ) ≈ fill(2 * exp(0.5), 6)
    # The result is the caller's to change.
    values = R((; intercept = 0.5))
    values[1] = 0
    @test values[2] == R((; intercept = 0.5))[1] == exp(0.5)

    # Beside groups, and with the intercept in their levels.
    θ = (; intercept = 0.5, place = (σ = 0.2, z = [1.0, -1.0]))
    expected = 0.5 .+ 0.2 .* repeat([1.0, -1.0]; inner = 3)
    f = @formula(mu ~ 1 + (1 | place))
    @test (@inferred predictor(f, table)(θ)) ≈ expected
    level = 0.5 .+ 0.2 .* [1.0, -1.0]
    @test predictor(f, table; centred = :place)(
        (; intercept = 0.5, place = (; σ = 0.2, level))
    ) ≈ expected
end

@testitem "`tanh` and `coth` on the left side" begin
    using ComposableFormulas: ComposableFormulas, predictor
    using StatsModels

    table = [(; x) for x in (0.1, 0.4)]
    near = predictor(@formula(tanh(m) ~ 1 + x), table)
    far = predictor(@formula(coth(m) ~ 1 + x), table)
    @test near((intercept = 0.2, coef = [0.5])) == atanh.([0.25, 0.4])
    @test far((intercept = 2.0, coef = [0.5])) == acoth.([2.05, 2.2])
    # What a number that is not a `Real` gets, as one that Reactant traces.
    _atanh, _acoth = ComposableFormulas._atanh, ComposableFormulas._acoth
    for x in (-0.99, -0.3, 1.0e-9, 0.7)
        @test real(_atanh(complex(x))) ≈ atanh(x)
        @test real(_acoth(complex(inv(x)))) ≈ atanh(x)
    end
end

@testitem "a parameter can be a number that is not a `Real`" begin
    using ComposableFormulas: predictor
    using StatsModels

    # As the numbers that Reactant traces are.
    struct Traced <: Number
        value::Float64
    end
    Base.:+(a::Traced, b::Traced) = Traced(a.value + b.value)
    Base.:*(a::Traced, b::Number) = Traced(a.value * b)
    Base.exp(a::Traced) = Traced(exp(a.value))
    value(x) = x.value

    table = [(; place, day) for place in (:n, :s) for day in 1:3]
    R = predictor(@formula(log(R) ~ 1), table)
    @test value.(R((; intercept = Traced(0.5)))) == R((; intercept = 0.5))
    # Beside a group, where `σ` is one number too.
    E = predictor(@formula(log(R) ~ 1 + (1 | place)), table)
    θ = (; intercept = 0.5, place = (σ = 0.2, z = [1.0, -1.0]))
    traced = (;
        intercept = Traced(0.5), place = (σ = Traced(0.2), z = [1.0, -1.0]),
    )
    @test value.(E(traced)) == E(θ)
    @test_throws "has to be one number" R((; intercept = [0.5]))
    @test_throws "has to be one number" R((; intercept = "0.5"))
end

@testitem "a matrix with a row for each group of a table" begin
    using ComposableFormulas: ComposableFormulas, predictor
    using StatsModels

    # The ages are not in order, and nobody in the south is 65.
    groups = [
        (; age, place) for place in (:north, :south) for age in (65, 0, 18)
            if (age, place) != (65, :south)
    ]
    rows = [(; group..., day) for day in 1:4 for group in groups]
    f = @formula(mu ~ 1 + age + place * day)
    θ = (intercept = 0.1, coef = [0.02, 0.5, -0.3, 0.07])
    exact = [
        0.1 + 0.02g.age + (g.place == :south) * (0.5 + 0.07d) - 0.3d
            for g in groups, d in 1:4
    ]
    E = predictor(f, rows; by = (groups, :day))
    @test (@inferred E(θ)) ≈ exact
    # The order is that of `groups`, for any table and any order of the rows.
    order = sortperm(sin.(1:20))
    mixed = predictor(f, rows[order]; levels = rows, by = (groups, :day))
    @test mixed(θ) ≈ exact
    @test predictor(E, rows[order])(θ) ≈ exact
    @test predictor(E, rows[[2:5; 1]])(θ) ≈ exact[:, 1:1]
    turned = [groups[i] for i in 5:-1:1]
    columns = (;
        place = [g.place for g in turned], age = [g.age for g in turned],
    )
    @test predictor(f, rows; by = (:day, columns))(θ) ≈ exact[5:-1:1, :]'
    @test predictor(f, rows[1:5]; by = (groups,))(θ) ≈ exact[:, 1]
    @test predictor(E, rows[7])(θ) ≈ exact[2, 2]
    # A column of the groups that the formula does not read still counts.
    @test predictor(@formula(mu ~ 0 + day), rows; by = (groups, :day))(
        (; coef = [2])
    ) == [2d for _ in groups, d in 1:4]
    # Changing the table afterwards changes nothing.
    reverse!(groups)
    @test predictor(E, rows)(θ) ≈ exact
    reverse!(groups)
    @test endswith(
        sprint(show, E), "20 rows; by = (5 groups of age & place, :day))"
    )

    given(rows, by) = predictor(f, rows; by)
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
