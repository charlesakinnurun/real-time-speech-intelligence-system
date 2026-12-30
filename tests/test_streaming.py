from __future__ import annotations

from rt_speech.asr.streaming import AgreementState, longest_common_prefix, normalize_token


def test_normalize_ignores_case_and_punctuation() -> None:
    assert normalize_token("Hello,") == normalize_token("hello")
    assert normalize_token("don't") == normalize_token("Don't")


def test_longest_common_prefix() -> None:
    assert longest_common_prefix(["a", "b", "c"], ["A", "b", "z"]) == 2
    assert longest_common_prefix([], ["a"]) == 0
    assert longest_common_prefix(["a"], ["a", "b"]) == 1


def test_first_hypothesis_commits_nothing() -> None:
    state = AgreementState()
    partial = state.observe(["hello", "there", "general"])
    assert partial.committed == ()
    assert partial.display == "hello there general"
    assert not partial.changed


def test_agreement_commits_shared_prefix() -> None:
    state = AgreementState()
    state.observe(["hello", "there", "general"])
    partial = state.observe(["hello", "there", "general", "kenobi"])
    assert partial.committed == ("hello", "there", "general")
    assert partial.newly_committed == ("hello", "there", "general")
    assert partial.stable == "hello there general"
    assert partial.display == "hello there general kenobi"


def test_committed_prefix_never_shrinks() -> None:
    state = AgreementState()
    state.observe(["one", "two", "three"])
    state.observe(["one", "two", "three", "four"])
    partial = state.observe(["one", "two"])
    assert partial.committed == ("one", "two", "three")
    assert partial.display == "one two three"
    assert not partial.changed


def test_tail_revision_does_not_retract_committed_text() -> None:
    state = AgreementState()
    state.observe(["we", "ship", "on", "friday"])
    state.observe(["we", "ship", "on", "friday", "morning"])
    partial = state.observe(["we", "ship", "on", "friday", "at", "nine"])
    assert partial.committed == ("we", "ship", "on", "friday")
    assert partial.display == "we ship on friday at nine"


def test_punctuation_change_still_agrees() -> None:
    state = AgreementState()
    state.observe(["So,", "the", "plan"])
    partial = state.observe(["so", "the", "plan", "works"])
    assert partial.committed == ("so", "the", "plan")  # latest surface form is kept
    assert partial.stable == "so the plan"


def test_finalize_clears_state() -> None:
    state = AgreementState()
    state.observe(["a", "b"])
    state.observe(["a", "b", "c"])
    assert state.finalize("a b c") == "a b c"
    assert state.committed == ()
