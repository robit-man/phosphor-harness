"""Results the model can fully read, page-relative links, and a Talker that loads without Triton."""

import importlib.util
import json
import os
import sys
from threading import Event

import pytest

from sophon_harness import tools
from sophon_harness.learned_skills import BrowserLearningTurn


def test_relative_page_links_count_as_observed_and_learnable():
    turn = BrowserLearningTurn(lambda arguments: {}, None)
    receipt = {"rendered": True, "title": "Tesla", "url": "https://www.tesla.com/",
               "elements": [{"tag": "a", "id": "e5", "text": "Robotaxi", "href": "/robotaxi"},
                            {"tag": "a", "id": "e6", "text": "Models", "href": "models/y"}]}
    turn.observe({"action": "snapshot"}, receipt, Event())
    assert {"https://www.tesla.com/robotaxi", "https://www.tesla.com/models/y"} <= turn.observed_urls
    assert turn.grounded_navigation("https://www.tesla.com/robotaxi", "")
    assert set(turn.links) == {"e5", "e6"}


def test_spoken_host_and_port_ground_only_the_stated_endpoint():
    turn = BrowserLearningTurn(None, None)
    request = "Open example.test, port 8247, in my browser."
    assert turn.grounded_navigation("http://example.test:8247", request)
    assert turn.grounded_navigation("https://example.test:8247/", request)
    assert not turn.grounded_navigation("http://example.test:8274/", request)
    assert not turn.grounded_navigation("http://example.test.other.test:8247/", request)
    assert not turn.grounded_navigation("http://example.test:8247/private", request)
    assert not turn.grounded_navigation("http://example.test:8247/?action=delete", request)
    assert not turn.grounded_navigation("http://example.test:8247/", "Open example.test. The room number is 8247.")
    assert not turn.grounded_navigation("http://example.test:99999/", "Open example.test port 99999.")


def test_long_results_keep_page_fields_first_and_point_to_the_full_result(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_TOOL_OUTPUT_DIR", str(tmp_path))
    receipt = {"coordinate_space": {"rows": ["x" * 50] * 400}, "browser_visible_on_desktop": True,
               "url": "https://www.tesla.com/", "title": "Tesla",
               "elements": [{"id": "e5", "text": "Robotaxi", "href": "/robotaxi"}]}
    serialized = tools._json(receipt)
    path = tools._save_full_receipt("browser_interact", serialized)
    assert path.startswith(str(tmp_path)) and oct(os.stat(path).st_mode & 0o777) == "0o600"
    assert json.loads(open(path, encoding="utf-8").read()) == receipt
    shown = tools._middle_cut(tools._json_page_first(receipt), 600, path)
    assert len(shown) < 600 + 150 + len(path)
    assert shown.index('"url"') < shown.index('"elements"') < shown.index("characters cut")
    assert "Robotaxi" in shown and path in shown


def test_short_results_are_unchanged():
    assert tools._middle_cut('{"ok": true}', 100, None) == '{"ok": true}'


def test_navigation_is_not_refused_before_it_runs():
    source = open(tools.__file__, encoding="utf-8").read()
    assert "browser_navigation_ungrounded\"," not in source.split("def run_committed_turn", 1)[1]


def test_talker_loads_without_triton(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("aiohttp")
    from sophon_harness import talker

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *rest: None if name == "triton" else real_find_spec(name, *rest))
    monkeypatch.delitem(sys.modules, "triton", raising=False)
    monkeypatch.delitem(sys.modules, "triton.language", raising=False)
    monkeypatch.delenv("T32_FP8", raising=False)
    assert talker.provide_triton_when_absent()
    assert os.environ["T32_F8TRI"] == "0"
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(x, block: tl.constexpr):
        return x

    with pytest.raises(RuntimeError, match="not installed"):
        kernel[(1,)](1, block=4)
    monkeypatch.setattr(importlib.util, "find_spec", real_find_spec)
    assert importlib.util.find_spec("triton").loader is None


def test_fp8_talker_refuses_to_start_without_triton(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("aiohttp")
    from sophon_harness import talker

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *rest: None if name == "triton" else real_find_spec(name, *rest))
    monkeypatch.setenv("T32_FP8", "1")
    with pytest.raises(RuntimeError, match="FP8"):
        talker.provide_triton_when_absent()


def test_missing_requirements_only_reports_names(monkeypatch):
    import importlib

    module = importlib.import_module("scripts.missing_requirements") if os.path.exists("scripts/__init__.py") else None
    if module is None:
        import runpy

        namespace = runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "scripts", "missing_requirements.py"))
        missing = namespace["missing"]
    else:
        missing = module.missing
    names = missing()
    assert isinstance(names, list) and all(name and name == name.strip() for name in names)
