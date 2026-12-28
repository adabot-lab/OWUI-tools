#!/usr/bin/env python3
"""Tests for normalize_muse_effort (muse-ember-1.1 @ opencode Go rejects reasoning_effort 'none').

Runs BOTH ways:
  - standalone:  python3 test_normalize_muse_effort.py   (exit 0 = all pass)
  - under pytest: pytest test_normalize_muse_effort.py

No litellm/fastapi install required: imports are stubbed before the module
import when not already importable (same pattern as test_strip_thinking.py /
test_enforce_effort_policy.py).
"""
import asyncio
import copy
import os
import sys
import types

try:
    import litellm  # noqa: F401
except ImportError:
    _cl = types.ModuleType("litellm.integrations.custom_logger")
    _cl.CustomLogger = object
    sys.modules.setdefault("litellm", types.ModuleType("litellm"))
    sys.modules.setdefault("litellm.integrations", types.ModuleType("litellm.integrations"))
    sys.modules.setdefault("litellm.integrations.custom_logger", _cl)

try:
    import fastapi  # noqa: F401
except ImportError:
    _fa = types.ModuleType("fastapi")

    class _HTTPException(Exception):
        def __init__(self, status_code, detail=None):
            super().__init__(f"{status_code}: {detail}")
            self.status_code = status_code
            self.detail = detail

    _fa.HTTPException = _HTTPException
    sys.modules.setdefault("fastapi", _fa)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import enforce_effort_policy as eep  # noqa: E402
import normalize_muse_effort as nme  # noqa: E402

MESSAGES = [{"role": "system", "content": "Title it"}, {"role": "user", "content": "hi"}]


def _base(model, **extra):
    d = {"model": model, "messages": copy.deepcopy(MESSAGES), "max_tokens": 512}
    d.update(extra)
    return d


def _run(data, call_type="acompletion"):
    hook = nme.normalize_muse_effort_handler.async_pre_call_hook
    return asyncio.run(hook(None, None, data, call_type))


def _all_groups():
    return sorted(nme.NormalizeMuseEffortHandler.MUSE_GO_NO_DISABLE_GROUPS)


def test_remaps_none_top_level():
    assert _all_groups(), "group set is empty"
    for m in _all_groups():
        out = _run(_base(m, reasoning_effort="none"))
        assert out["reasoning_effort"] == "minimal", (m, out.get("reasoning_effort"))
        assert out["messages"] == MESSAGES, m


def test_case_and_whitespace_normalized():
    for m in _all_groups():
        for value in ("none", "NONE", " None ", "nOnE"):
            out = _run(_base(m, reasoning_effort=value))
            assert out["reasoning_effort"] == "minimal", (m, value)


def test_other_levels_and_forms_untouched():
    for m in _all_groups():
        for value in ("minimal", "low", "medium", "high", "xhigh", "max", "ultra", "auto", "", None, False):
            d = _base(m, reasoning_effort=value)
            before = copy.deepcopy(d)
            out = _run(d)
            assert out is d
            assert out == before, (m, value)


def test_extra_body_nested_remapped_others_kept():
    for m in _all_groups():
        d = _base(m, extra_body={"reasoning_effort": "none", "some_flag": True})
        out = _run(d)
        assert out["extra_body"] == {"reasoning_effort": "minimal", "some_flag": True}, m


def test_no_carrier_is_noop():
    for m in _all_groups():
        d = _base(m)
        before = copy.deepcopy(d)
        out = _run(d)
        assert out is d and out == before, m


def test_non_member_groups_untouched():
    others = [
        "hermes-tasks",  # managed alias on the same opencode Go muse backing — policy strips client effort
        "openrouter-muse-ember-1.1",  # manual alias on OpenRouter — deliberately out of scope
        "hermes-execute",  # managed alias, opencode Go deepseek backing
        "hermes-plan",
        "hermes-heartbeat-plan",
        "zai-glm-5.3-flash",
        "deepseek-v4-flash",
        "opencode-hy4-flash",
        "openrouter-deepseek-v4-flash",
        "totally-unknown-model",
    ]
    for m in others:
        d = _base(m, reasoning_effort="none")
        out = _run(d)
        assert out["reasoning_effort"] == "none", m


def test_call_type_gate():
    for m in _all_groups():
        for ct in ("text_completion", "embeddings", "moderation", "responses"):
            out = _run(_base(m, reasoning_effort="none"), ct)
            assert out["reasoning_effort"] == "none", ct
        # both completion forms engage; enum member normalizes via .value
        for ct in ("completion", "acompletion"):
            out = _run(_base(m, reasoning_effort="none"), ct)
            assert out["reasoning_effort"] == "minimal", ct

        class _CallType:
            value = "acompletion"

        out = _run(_base(m, reasoning_effort="none"), _CallType())
        assert out["reasoning_effort"] == "minimal", "enum"


def test_non_str_model_untouched():
    for model in (None, 42, {"model": "hermes-chat"}):
        d = _base("hermes-chat", reasoning_effort="none")
        d["model"] = model
        assert _run(d)["reasoning_effort"] == "none"
    d = _base("hermes-chat", reasoning_effort="none")
    del d["model"]
    assert _run(d)["reasoning_effort"] == "none"


def test_idempotent_double_run():
    for m in _all_groups():
        d = _base(m, reasoning_effort="none", extra_body={"reasoning_effort": "none"})
        once = _run(d)
        twice = _run(once)
        assert twice["reasoning_effort"] == "minimal", m
        assert twice["extra_body"]["reasoning_effort"] == "minimal", m


def _config_triples():
    """(model_name, model, api_base) triples scraped from config.yml in this dir."""
    triples = []
    cur_name = None
    cur_model = None
    cur_base = None
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yml")
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("- model_name:"):
                if cur_name is not None:
                    triples.append((cur_name, cur_model, cur_base))
                cur_name = s.split(":", 1)[1].strip().strip('"').strip("'")
                cur_model = None
                cur_base = None
            elif cur_name is not None and cur_model is None and s.startswith("model:"):
                cur_model = s.split(":", 1)[1].strip().strip('"').strip("'")
            elif cur_name is not None and cur_base is None and s.startswith("api_base:"):
                cur_base = s.split(":", 1)[1].strip().strip('"').strip("'")
    if cur_name is not None:
        triples.append((cur_name, cur_model, cur_base))
    return triples


def test_groups_synced_with_config():
    triples = _config_triples()
    assert triples, "config.yml parse came back empty — scanner broken"
    muse_go = {
        n
        for n, m, base in triples
        if m == "openai/muse-ember-1.1" and (base or "").startswith("https://opencode.ai/")
    }
    assert muse_go, "config.yml has no opencode Go muse-ember-1.1 deployments — scanner broken"
    expected = muse_go - set(eep.MANAGED_GROUPS)
    groups = set(nme.NormalizeMuseEffortHandler.MUSE_GO_NO_DISABLE_GROUPS)
    assert expected == groups, (
        f"MUSE_GO_NO_DISABLE_GROUPS out of sync with config.yml: {expected ^ groups}"
    )
    assert not (groups & set(eep.MANAGED_GROUPS)), (
        f"managed aliases must not be listed (policy owns their effort): {groups & set(eep.MANAGED_GROUPS)}"
    )
    non_muse_go = {n for n, _, _ in triples} - muse_go
    assert not (non_muse_go & groups), f"non muse-Go groups wrongly listed: {non_muse_go & groups}"


def test_registered_before_effort_policy():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yml")) as fh:
        lines = [ln.strip() for ln in fh]
    mine = next(
        (i for i, ln in enumerate(lines) if "normalize_muse_effort.normalize_muse_effort_handler" in ln and not ln.startswith("#")),
        None,
    )
    assert mine is not None, "normalize_muse_effort not registered in config.yml callbacks"
    enforce = next(
        (i for i, ln in enumerate(lines) if "enforce_effort_policy.effort_policy_handler" in ln and not ln.startswith("#")),
        None,
    )
    assert enforce is not None, "enforce_effort_policy registration not found"
    assert mine < enforce, "normalize_muse_effort must run before enforce_effort_policy"


def test_compose_mount_present():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docker-compose.yml")
    with open(path) as fh:
        compose = fh.read()
    assert "./config/normalize_muse_effort.py:/app/normalize_muse_effort.py:ro" in compose, (
        "docker-compose.yml missing the normalize_muse_effort.py mount"
    )


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(
        (k, v) for k, v in vars().items() if k.startswith("test_") and callable(v)
    ):
        try:
            fn()
            print("PASS", name)
        except AssertionError as err:
            fails += 1
            print("FAIL", name, "::", err)
    print("VERDICT:", "ALL_PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
