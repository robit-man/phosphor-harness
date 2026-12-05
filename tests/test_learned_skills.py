from threading import Event
import time

from sophon_harness.learned_skills import BrowserLearningTurn, LinkEvidence, SkillStore, follow_link


def page(path, title, links=(), action=None):
    value = {"rendered": True, "title": title, "url": "https://example.test" + path,
             "elements": [{"tag": "a", "id": key, "text": label, "href": "https://example.test" + href}
                          for key, label, href in links]}
    if action is not None:
        value["action_receipt"] = {"action": action}
    return value


def browser_for(*pages):
    calls = []
    remaining = iter(pages)

    def browser(arguments):
        calls.append(arguments)
        return next(remaining)

    return browser, calls


def observed(*links):
    return [(link, time.time()) for link in links]


def test_learning_requires_separate_verified_turns_and_reloads(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    first = LinkEvidence("https://example.test/a", "https://example.test/b", "first")
    second = LinkEvidence("https://example.test/c", "https://example.test/d", "second")
    store.observe(observed(first, first, second), "one")
    assert store.status()["stage"] == "candidate"
    assert store.status()["evidence"] == 2
    third = LinkEvidence("https://example.test/e", "https://example.test/f", "third")
    store.observe(observed(third), "two")
    assert SkillStore(store.path, "owner").status()["stage"] == "promoted"
    assert SkillStore(store.path, "other").status()["stage"] == "unobserved"


def test_distinct_support_requires_an_independent_pair_not_only_distinct_counts(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    store.observe(observed(LinkEvidence("https://example.test/a", "https://example.test/x", "one")), "first")
    store.observe(observed(
        LinkEvidence("https://example.test/a", "https://example.test/y", "two"),
        LinkEvidence("https://example.test/b", "https://example.test/x", "three"),
    ), "second")
    assert store.status()["evidence"] == 3
    assert store.status()["stage"] == "candidate"


def test_learner_rejects_wrong_effect_and_checks_fresh_destination(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    browser, calls = browser_for(page("/next", "Target"))
    trace = BrowserLearningTurn(browser, store)
    trace.observe({"action": "snapshot"}, page("/start", "Start", [("link", "Next", "/next")]), Event())
    trace.observe({"action": "click", "element_id": "link"}, page("/wrong", "Wrong", action="click"), Event())
    trace.settle()
    assert store.status()["evidence"] == 0 and not calls

    trace.observe({"action": "snapshot"}, page("/start", "Start", [("link", "Next", "/next")]), Event())
    receipt = page("/next", "Target", action="click")
    trace.observe({"action": "click", "element_id": "link"}, receipt, Event())
    assert calls == [{"action": "snapshot"}]
    assert receipt["skill_effect_verified"] is True
    trace.settle()
    assert store.status()["stage"] == "candidate"


def test_learned_command_verifies_replay_and_retires_unverified_effect(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    store.observe(observed(LinkEvidence("https://example.test/a", "https://example.test/b", "first")), "a")
    store.observe(observed(LinkEvidence("https://example.test/c", "https://example.test/d", "second")), "b")
    start = page("/e", "Entry", [("studio", "Studio", "/f")])
    browser, calls = browser_for(start)
    absent = follow_link({"label": "Tickets"}, store, browser, Event())
    assert absent["error"] == "skill_link_unconfirmed"
    assert absent["observed_link_labels"] == ["Studio"]
    assert calls == [{"action": "snapshot"}]
    assert store.status()["promoted"]

    browser, calls = browser_for(start, page("/f", "Destination", action="click"), page("/f", "Destination"))
    assert follow_link({"label": "Studio"}, store, browser, Event())["skill_effect_verified"]
    assert [call["action"] for call in calls] == ["snapshot", "click", "snapshot"]
    assert store.status()["verified_replays"] == 1

    old = observed(LinkEvidence("https://example.test/e", "https://example.test/f", "stale"))
    browser, calls = browser_for(start, page("/wrong", "Unexpected", action="click"))
    failed = follow_link({"label": "Studio"}, store, browser, Event())
    assert failed["error"] == "skill_destination_unverified"
    assert store.status()["stage"] == "retired"
    assert not store.status()["promoted"]
    store.observe(old, "old-turn")
    assert store.status()["stage"] == "retired"
    store.observe(observed(LinkEvidence("https://example.test/g", "https://example.test/h", "fresh")), "new-a")
    assert store.status()["stage"] == "candidate"
    store.observe(observed(LinkEvidence("https://example.test/i", "https://example.test/j", "fresh")), "new-b")
    assert store.status()["stage"] == "promoted"


def test_retired_skill_requires_fresh_distinct_turns_even_when_pages_are_reused(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    links = (
        LinkEvidence("https://example.test/a", "https://example.test/b", "first"),
        LinkEvidence("https://example.test/c", "https://example.test/d", "second"),
    )
    store.observe(observed(links[0]), "original-a")
    stale = observed(links[1])
    store.observe(stale, "original-b")
    assert store.status()["promoted"]
    store.replay(False)
    store.observe(stale, "late-settlement")
    assert store.status()["stage"] == "retired"
    store.observe(observed(links[0]), "fresh-a")
    store.observe(observed(links[0]), "repeat")
    assert store.status()["stage"] == "candidate"
    store.observe(observed(links[1]), "fresh-b")
    assert store.status()["promoted"]


def test_ambiguous_label_never_clicks_even_when_unicode_spelling_differs(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    store.observe(observed(LinkEvidence("https://example.test/a", "https://example.test/b", "first")), "a")
    store.observe(observed(LinkEvidence("https://example.test/c", "https://example.test/d", "second")), "b")
    start = page("/start", "Entry", [
        ("first", "Café", "/east"), ("second", "Cafe\u0301", "/west"),
    ])
    browser, calls = browser_for(start)
    result = follow_link({"label": "Café"}, store, browser, Event())
    assert result["error"] == "skill_link_unconfirmed" and result["matching_links"] == 2
    assert calls == [{"action": "snapshot"}]
    assert store.status()["promoted"]


def test_learned_chain_can_verify_repeated_labels_without_repeating_the_same_click(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    store.observe(observed(LinkEvidence("https://example.test/a", "https://example.test/b", "first")), "a")
    store.observe(observed(LinkEvidence("https://example.test/c", "https://example.test/d", "second")), "b")
    browser, calls = browser_for(
        page("/start", "First", [("next-one", "Next", "/middle")]),
        page("/middle", "Middle", action="click"),
        page("/middle", "Middle", [("next-two", "Next", "/end")]),
        page("/end", "Final", action="click"),
        page("/end", "Final"),
    )
    result = follow_link({"label": "Next", "then_follow": ["Next"], "final_action": True}, store, browser, Event())
    assert result["skill_effect_verified"] and result["final_action"]
    assert [item["title"] for item in result["verified_hops"]] == ["Middle", "Final"]
    assert [item["element_id"] for item in calls if item["action"] == "click"] == ["next-one", "next-two"]
    assert store.status()["verified_replays"] == 1


def test_missing_later_link_reports_partial_progress_and_leaves_skill_available(tmp_path):
    store = SkillStore(tmp_path / "skills.sqlite3", "owner")
    store.observe(observed(LinkEvidence("https://example.test/a", "https://example.test/b", "first")), "a")
    store.observe(observed(LinkEvidence("https://example.test/c", "https://example.test/d", "second")), "b")
    browser, calls = browser_for(
        page("/start", "First", [("next-one", "Next", "/middle")]),
        page("/middle", "Middle", action="click"),
        page("/middle", "Middle"),
    )
    result = follow_link({"label": "Next", "then_follow": ["Missing"]}, store, browser, Event())
    assert result["error"] == "skill_link_unconfirmed"
    assert [item["title"] for item in result["verified_hops"]] == ["Middle"]
    assert [item["action"] for item in calls] == ["snapshot", "click", "snapshot"]
    assert store.status()["promoted"] and store.status()["verified_replays"] == 0
