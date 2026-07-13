"""Repo-wide test fixtures.

Lives in tests/ (the sole `testpaths` entry, see pyproject.toml) so pytest
auto-discovers it for every test file under this directory without an
explicit import.
"""
import pytest

from btc_edge import notify


@pytest.fixture(autouse=True)
def _no_real_notifications():
    """Real macOS notifications must never fire from the test suite. Applies
    to every test automatically; individual notify.py tests may still flip
    `notify.enabled` back to True within their own body to exercise that
    code path -- this fixture resets it to False again on teardown so no
    test leaks a live flag into the next one."""
    notify.enabled = False
    yield
    notify.enabled = False
