"""Prompt management (RTV-81c) — the crew's 3 task-description prompts brought under Langfuse.

PURE module: no side-effect imports (langfuse / the tracing client are imported LAZILY inside
`resolve_prompt`, matching crew.py's lazy `from .tracing import`). Importing this module must stay
free of any LLM / network / langfuse cost — it only holds the Git-committed BASELINE prompt text and
a fail-safe resolver.

Governance (mirrors the backend's seedLangfusePrompts.ts):
  • the baseline constants below are the single source of truth seeded INTO Langfuse (labels=['latest']);
  • once seeded, iterate as new Langfuse versions and roll out by relabelling — never hand-edit a pod;
  • `resolve_prompt` reads the version at the `LANGFUSE_PROMPT_LABEL` label (dev=`latest`) and, when
    Langfuse is unreachable / disabled, returns the Git baseline verbatim — so behaviour is identical
    to the pre-Langfuse crew whenever Langfuse returns the seeded baseline (or is absent).

Variable convention: CrewAI fills `{controlLibraryVersion}`/`{clauses}`/`{evidenceRefs}` at kickoff
(single-brace, left LITERAL for CrewAI). The ONE runtime value we inject here — `{{catalog}}` — is a
Langfuse Mustache variable (double-brace), compiled by this module before CrewAI ever sees the text.
"""

from __future__ import annotations

import os
import re
from typing import Any

# The canonical verdict vocabulary (moved here from crew.py so the baselines are self-contained).
VERDICTS = ("compliant", "partial", "non_compliant", "insufficient_evidence", "not_applicable")

# Langfuse prompt names (the ids seeded + resolved).
MAP_TASK_NAME = "retrieva-crew-map-task"
GAP_TASK_NAME = "retrieva-crew-gap-task"
SCORE_TASK_NAME = "retrieva-crew-score-task"

# Agent GOAL prompt names — only each agent's GOAL (the tunable directive) is Langfuse-managed
# (AI-engineering tiering decision). STATIC (no variables): resolve_prompt returns the Langfuse
# version at `latest`, else the Git baseline verbatim. `role` (a label) and `backstory` (one-line
# persona flavour) are plain in-code literals in crew.py — not worth managing.
CLAUSE_MAPPER_GOAL_NAME = "retrieva-crew-clause-mapper-goal"
GAP_ANALYST_GOAL_NAME = "retrieva-crew-gap-analyst-goal"
CONTROL_SCORER_GOAL_NAME = "retrieva-crew-control-scorer-goal"


# ── Baseline prompt text (Git source of truth, seeded into Langfuse) ─────────────────────────────
# map_task: the current crew.py description. The runtime `{catalog}` is rewritten as the Langfuse
# variable `{{catalog}}` (double brace); `{controlLibraryVersion}`/`{clauses}`/`{evidenceRefs}` stay
# single-brace LITERAL so CrewAI fills them at kickoff. When compiled with catalog=X and read by
# CrewAI, the final string is byte-identical to the old inline f-string.
MAP_TASK_DESCRIPTION = (
    "Map each clause to the catalog control(s) it addresses (use exact refs).\n"
    "DORA ICT third-party control catalog (assess against THESE, use the exact refs):\n"
    "{{catalog}}\n\n"
    "Control library version: {controlLibraryVersion}\n"
    "Contract clauses (the primary basis for contractual coverage):\n{clauses}\n"
    "Evidence references — cite by id to support a finding; do NOT invent evidence:\n"
    "{evidenceRefs}"
)

# gap_task: fully static (no variables).
GAP_TASK_DESCRIPTION = (
    "For each control in the catalog, state whether ANY clause addresses it and, if so, "
    "what the clause still leaves unspecified. Distinguish two cases clearly: (a) a clause "
    "addresses the control but implementation is unproven = a PARTIAL gap; (b) NO clause "
    "mentions the control at all = a FULL gap. Absence of a separate evidence document is "
    "NOT a full gap when a clause addresses the control."
)

# score_task: static apart from VERDICTS interpolation; built so the final string is byte-identical
# to the old inline f-string (f"verdict ∈ {VERDICTS}; …").
SCORE_TASK_DESCRIPTION = (
    "Produce the final assessment. Output a verdict object for EVERY control in the "
    "catalog above — one per control, NONE omitted (if there are N controls, return N "
    "verdicts). Each `controlRef` MUST be copied VERBATIM from the catalog's `ref` ids "
    "(ASCII, unchanged — do not rename, abbreviate, renumber, or use a different hyphen). "
    "A control that no clause addresses is NOT dropped — it gets `insufficient_evidence` "
    "and its ref is added to insufficientEvidence.\n"
    "DORA Art. 28-30 govern what the CONTRACT must contain, so the clause text is the "
    "primary artefact. Decide each control's verdict by this table:\n"
    "  • a clause addresses it AND cited evidence proves implementation → `compliant`\n"
    "  • a clause addresses the control but implementation is unproven (no/weak evidence) → "
    "`partial`  ← this is the DEFAULT when a clause is present; a missing evidence document "
    "does NOT downgrade it to insufficient_evidence\n"
    "  • a clause exists but explicitly fails/contradicts the requirement → `non_compliant`\n"
    "  • NO clause addresses the control at all → `insufficient_evidence` (list its ref in "
    "insufficientEvidence)\n"
    "  • the control does not apply to this arrangement → `not_applicable`\n"
    "Worked example: a clause granting the client AND the competent authority rights of "
    "access, inspection and audit, with no separate evidence file → the audit/access-rights "
    "control = `partial` (the required provision is in the contract; implementation is "
    "simply unverified). It is NOT insufficient_evidence, because a clause addresses it.\n"
    f"verdict ∈ {VERDICTS}; confidence ∈ [0,1], calibrated (high only with a direct clause "
    "+ cited evidence; NEVER high with insufficient_evidence). Cite ONLY supplied evidence "
    "ids; omit snippet if you have no exact quote. NEVER fabricate a verdict or a citation."
)


# ── Agent GOAL baselines (Git source of truth, seeded into Langfuse) ─────────────────────────────
# Only the GOAL (the tunable directive) is managed. `role`/`backstory` are plain in-code literals in
# crew.py (AI-engineering tiering decision). These goals are STATIC — no variables.
CLAUSE_MAPPER_GOAL = (
    "Map each contract clause to the catalog control(s) it addresses, using the EXACT "
    "catalog ref (e.g. DORA-ART30). Map only what the clause text actually supports."
)

GAP_ANALYST_GOAL = (
    "For EACH catalog control, judge whether the mapped clauses cover its requirement "
    "and what is still missing. A control that NO clause addresses is a full gap."
)

CONTROL_SCORER_GOAL = (
    "Give every catalog control a calibrated verdict + confidence, grounded in the "
    "clause text and any cited evidence — never a guess, never a fabricated citation."
)


def _manual_substitute(text: str, variables: dict[str, Any]) -> str:
    """Mustache-style `{{var}}` substitution for the fallback path (handles optional inner spaces,
    e.g. `{{catalog}}` and `{{ catalog }}`). Leaves single-brace CrewAI vars untouched."""
    out = text
    for key, value in variables.items():
        pattern = re.compile(r"\{\{\s*" + re.escape(key) + r"\s*\}\}")
        out = pattern.sub(str(value), out)
    return out


def resolve_prompt(
    name: str,
    fallback: str,
    variables: dict[str, Any] | None = None,
    label: str | None = None,
) -> str:
    """Fail-safe prompt resolver. Returns the Langfuse-managed prompt at `label` (dev=`latest`),
    compiled with `variables`; on ANY error — or when the Langfuse client is absent — returns the
    Git baseline `fallback` (with `{{var}}` manually substituted). NEVER raises.

    `get_client` is imported lazily to avoid an import cycle and keep langfuse off the no-LLM path.
    """
    label = label or os.getenv("LANGFUSE_PROMPT_LABEL", "latest")
    try:
        from .tracing import get_client  # lazy — mirrors crew.py's lazy tracing import

        client = get_client()
        if client is not None:
            p = client.get_prompt(name, label=label, type="text", fallback=fallback)
            return p.compile(**variables) if variables else p.prompt
    except Exception:  # noqa: BLE001 — resolver must never break the crew; fall through to baseline
        pass
    # Fallback: client absent or an error. Return the baseline with variables manually substituted.
    return _manual_substitute(fallback, variables) if variables else fallback
