# Prototype, for reference only

This is the code behind the examples in [ProjectProposals#30](https://github.com/EpiAware/ProjectProposals/issues/30).
It is not package code, and this branch is not meant to be merged.
It is terse, has no tests or docstrings, and does not follow our style.

It ran on the development branches of 24 December 2026.
Things worth keeping in mind:

- Names and levels sit in `Info`, which Mooncake should be told is constant (`Mooncake.tangent_type(::Type{Info}) = Mooncake.NoTangent`). Without it, gradients were up to ten times slower.
- A series is centred on its own average, so the intercept is the average level.
- `block` is the one method a new term needs.
