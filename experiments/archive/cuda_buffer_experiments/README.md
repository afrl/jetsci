# Retired CUDA buffer experiments

Archived on 2026-10-20 at the user's request after event handoff produced only
about a 1% improvement in larger solves. The single-device experimental paths
did not justify replacing the established CuPy/DLPack callback implementation.

The `.py.txt` files preserve the native CUDA Vec rebinding/event prototypes and
their tests for reference. They are not executable Python modules or pytest
tests. Active solver methods and benchmark options for both experiments have
been removed. Existing benchmark outputs and traces were retained in place.

This rollback preserves unrelated differentiation fixes, solver options,
profiling diagnostics, and sparse/FEA benchmarks. It makes no new claim about
multi-device or MPI correctness of the established path.
