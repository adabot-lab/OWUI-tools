"""Playwright's bundled driver must be able to load every shared library.

Regression 2026-11-28: the image rebuilt onto playwright 1.65.2, whose
``driver/node`` links ``libatomic.so.1``, on a ``python:3.13-slim`` base that
ships no ``libatomic1``. ``ldd`` reported ``libatomic.so.1 => not found`` and
the browser escalation tier (tier 2) died with "Connection closed while
reading from the driver" while every other tier kept working — a silent
degradation that no existing test caught.

The Dockerfile now installs ``libatomic1`` and asserts the driver loads at
build time; this test is the same check at test time. It skips when the
playwright driver is not installed (bare-env runs of this suite) and when
``ldd`` itself is unavailable, and asserts no unresolved library otherwise.
"""

import os
import shutil
import subprocess

import pytest


def _driver_node_path():
    """Absolute path to playwright's bundled node driver, or None."""
    try:
        import playwright  # noqa: PLC0415 — optional in bare-env runs
    except ImportError:
        return None

    package_file = getattr(playwright, "__file__", None)
    if not package_file:
        return None

    node = os.path.join(os.path.dirname(package_file), "driver", "node")
    return node if os.path.isfile(node) else None


def test_playwright_driver_has_no_missing_shared_libraries():
    node = _driver_node_path()
    if node is None:
        pytest.skip("playwright driver not installed (bare-env run)")

    if shutil.which("ldd") is None:
        pytest.skip("ldd not available; cannot inspect the driver's libraries")

    result = subprocess.run(["ldd", node], capture_output=True, text=True)
    output = (result.stdout or "") + (result.stderr or "")

    missing = [line.strip() for line in output.splitlines() if "not found" in line]

    assert not missing, (
        f"playwright driver {node} cannot load these shared libraries:\n"
        + "\n".join(missing)
        + "\nThe image must ship them (see websearch-mcp/Dockerfile: libatomic1)."
    )
