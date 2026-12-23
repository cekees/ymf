"""Models captured from hand-written code before the code was retired.

``library/legacy/*.ymf`` holds strong-form specs of the coefficient classes proteus's ``TransportCoefficients``,
``SubsurfaceTransportCoefficients`` and friends carried as Python and C (C50 capture round, 2026-12). A spec states the
physics only: unknowns, equations in divergence/ADR form, domain, and every numerical parameter of the legacy class as
a scalar coefficient. Boundary data, discretization and a solve are the caller's.

Each file's header comments name the legacy class, the C routine it called, and the proteus commit the code was read at.
proteus's ``test/capture`` evaluates the legacy routine and the spec on the same random states while the legacy code
still exists; ``tests/test_library_legacy.py`` here checks that every spec reads and classifies.
"""
import os

LEGACY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "legacy")


def legacy_specs():
    """``{name: path}`` of the library's legacy specs."""
    return {f[:-4]: os.path.join(LEGACY_DIR, f) for f in sorted(os.listdir(LEGACY_DIR)) if f.endswith(".ymf")}
