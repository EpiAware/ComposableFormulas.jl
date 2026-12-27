# Compile the README's first calls when the package is precompiled, so they
# run quickly the first time.
@setup_workload begin
    people = [
        (; age, place) for place in (:north, :south)
            for age in (:child, :adult, :old)
    ]
    θ = (fixed = [0.3, 0.1, -0.4], place = (σ = 0.2, z = [-1.0, 1.0]))
    @compile_workload begin
        R = effects(@formula(log(R) ~ 1 + age + (1 | place)), people)
        R(θ)
        effects(R, people)(θ)
        coefnames(R)
        sprint(show, R)
    end
end
