#!/usr/bin/env python
"""Seed / publish the crew's managed task-description prompts to Langfuse (RTV-81c prompt management).

Publishes the Git-committed baselines from `retrieva_assessment_crew.prompts` as new Langfuse
versions, labelled `latest` ONLY (governance mirrors the backend's seedLangfusePrompts.ts): a
freshly-seeded version reaches the DEV overlay (LANGFUSE_PROMPT_LABEL=latest); promotion to prod is a
deliberate `production` relabel in the UI after the verdict benchmark passes on dev. The seed never
auto-promotes to production, and no prompt is ever hand-edited in a running pod.

Run in-pod (Langfuse is reachable from the crew container, which carries the creds):
    python scripts/seed_prompts.py
"""

from __future__ import annotations

import os
import sys

from retrieva_assessment_crew.prompts import (
    CLAUSE_MAPPER_GOAL,
    CLAUSE_MAPPER_GOAL_NAME,
    CONTROL_SCORER_GOAL,
    CONTROL_SCORER_GOAL_NAME,
    GAP_ANALYST_GOAL,
    GAP_ANALYST_GOAL_NAME,
    GAP_TASK_DESCRIPTION,
    GAP_TASK_NAME,
    MAP_TASK_DESCRIPTION,
    MAP_TASK_NAME,
    SCORE_TASK_DESCRIPTION,
    SCORE_TASK_NAME,
)

# The crew prompts seeded from their Git baselines (name → baseline text): the 3 task descriptions
# plus the 3 agents' GOAL (the tunable directive). role/backstory are in-code literals, not managed.
SEEDABLE: dict[str, str] = {
    MAP_TASK_NAME: MAP_TASK_DESCRIPTION,
    GAP_TASK_NAME: GAP_TASK_DESCRIPTION,
    SCORE_TASK_NAME: SCORE_TASK_DESCRIPTION,
    CLAUSE_MAPPER_GOAL_NAME: CLAUSE_MAPPER_GOAL,
    GAP_ANALYST_GOAL_NAME: GAP_ANALYST_GOAL,
    CONTROL_SCORER_GOAL_NAME: CONTROL_SCORER_GOAL,
}


def main() -> int:
    host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL")
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not (host and public_key and secret_key):
        print("✗ LANGFUSE_HOST / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY must be set.")
        return 1

    from langfuse import Langfuse

    client = Langfuse(host=host, public_key=public_key, secret_key=secret_key)
    for name, baseline in SEEDABLE.items():
        client.create_prompt(
            name=name,
            type="text",
            prompt=baseline,
            labels=["latest"],  # latest only — prod is a deliberate relabel in the UI, never here
            config={},
        )
        print(f"✓ Published {name}")
    client.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
