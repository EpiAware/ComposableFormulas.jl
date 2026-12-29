# Standard EpiAware docstring conventions. DocStringExtensions `@template`
# blocks give every function, type, and the module a consistent docstring
# layout: a signature header and the authored prose. Types do not get a
# list of their fields, which are internal, and name them in the prose.
#
# PACKAGE-OWNED: scaffold writes this once and never overwrites it.

@template (FUNCTIONS, METHODS, MACROS) = """
$(TYPEDSIGNATURES)
$(DOCSTRING)
"""

@template TYPES = """
$(TYPEDEF)
$(DOCSTRING)
"""

@template MODULES = """
$(DOCSTRING)

---
## Exports
$(EXPORTS)
---
## Imports
$(IMPORTS)
"""
