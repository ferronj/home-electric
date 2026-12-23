"""Render the whole app headless. Catches load-time crashes like the string-cost bug."""

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def in_repo_root():
    old = Path.cwd()
    os.chdir(REPO_ROOT)
    yield
    os.chdir(old)


def test_app_renders_without_exceptions(in_repo_root):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app/main.py", default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
