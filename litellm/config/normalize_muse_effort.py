from typing import Optional

from litellm.integrations.custom_logger import CustomLogger

# NOTE: same minimal-import pattern as strip_mistral_reasoning.py — no
# proxy_server imports, so the module stays unit-testable with a stubbed
# CustomLogger.

# The two completion call-type forms this hook engages on: the real proxy
# route presents 'acompletion', in-process callers present 'completion'
# (same runtime-proven contract as enforce_effort_policy, v1.103.2).
_COMPLETION_CALL_TYPES = ("completion", "acompletion")

# The one value muse-ember-1.1 refuses on the opencode Go gateway; its
# published enum starts at the next level up (verified live 2026-12-28:
# "reasoning_effort 'none' is not supported for model 'muse-ember-1.1'.
# Supported values: [minimal, low, medium, high, xhigh, max]").
_REJECTED_LEVEL = "none"
_REPLACEMENT_LEVEL = "minimal"
_EFFORT = "reasoning_effort"


class NormalizeMuseEffortHandler(CustomLogger):
    """Rewrite a client 'no reasoning' request to muse-ember-1.1's floor.

    WHY THIS EXISTS (2026-12-28): muse-ember-1.1 (Meta Muse Ember 1.1 via the
    opencode Go gateway) does not accept `reasoning_effort: "none"` — its
    enum starts at `minimal`. Hermes clients project a DISABLED reasoning
    config as a top-level `reasoning_effort: "none"` on the custom provider
    profile (all profiles reach the proxy as provider: custom). Its
    title-generation call runs with reasoning disabled deliberately, so
    every fresh session on a muse-backed lane burned one doomed upstream
    request (HTTP 400) before Hermes's own "retry without the field"
    recovery produced the title. The proxy is the only layer that knows the
    client-facing alias's backing, so the remap lives here.

    Mapping `none` -> `minimal` mirrors Hermes's own meta-ai provider
    profile for the same model ("disabled/'none' -> minimal, closest to
    off"). Every other level passes through byte-identically — this is NOT
    an effort pin: the lane stays client-controlled.

    Scope: ONLY MUSE_GO_NO_DISABLE_GROUPS (exact membership on the
    client-facing group name) — the UNMANAGED groups whose config
    deployment is `openai/muse-ember-1.1` on the opencode Go api_base
    (test_normalize_muse_effort.py derives the expected set from config.yml
    in both directions). Managed aliases on the same backing (hermes-tasks)
    never reach here with a client value that matters: enforce_effort_policy
    strips their effort carriers entirely. openrouter/meta/muse-ember-1.1
    is deliberately out of scope (not served today).

    Registered BEFORE enforce_effort_policy (same slot logic as
    strip_mistral_reasoning). Idempotent; mutates `data` in place; logs the
    alias only, never message content.
    """

    # Unmanaged groups backed by openai/muse-ember-1.1 on opencode Go —
    # keep in sync with litellm/config/config.yml.
    MUSE_GO_NO_DISABLE_GROUPS = frozenset(
        {
            "hermes-chat",
        }
    )

    async def async_pre_call_hook(
        self,
        user_api_key_dict,
        cache,
        data: dict,
        call_type,
    ) -> Optional[dict]:
        if not isinstance(data, dict):
            return data
        model = data.get("model")
        # Exact membership only — lookalike names (openrouter-muse-ember-1.1,
        # managed hermes-tasks, bare model ids) must never match.
        if not isinstance(model, str) or model not in self.MUSE_GO_NO_DISABLE_GROUPS:
            return data
        call_type_name = getattr(call_type, "value", call_type)
        if call_type_name not in _COMPLETION_CALL_TYPES:
            return data

        changed = 0

        # 1. Top-level reasoning_effort — the Hermes custom-provider carrier.
        value = data.get(_EFFORT)
        if isinstance(value, str) and value.strip().lower() == _REJECTED_LEVEL:
            data[_EFFORT] = _REPLACEMENT_LEVEL
            changed += 1

        # 2. Literal extra_body nested carrier — same wire key when a client
        #    puts it there; other extra_body keys are preserved.
        extra_body = data.get("extra_body")
        if isinstance(extra_body, dict):
            nested = extra_body.get(_EFFORT)
            if isinstance(nested, str) and nested.strip().lower() == _REJECTED_LEVEL:
                extra_body[_EFFORT] = _REPLACEMENT_LEVEL
                changed += 1

        if changed:
            # Alias only, never message content.
            print(
                "[normalize_muse_effort] remapped",
                changed,
                "reasoning_effort carrier(s) none->minimal for",
                model,
            )
        return data  # MUST return data, even if unchanged


# Module-level instance — this is what config.yml references
# (litellm_settings.callbacks: normalize_muse_effort.normalize_muse_effort_handler).
normalize_muse_effort_handler = NormalizeMuseEffortHandler()
