# AGENTS.md — retrieva-assessment-crew

Context bridge for coding agents. Kept tiny — the code is the source of truth.

## What this repo is

The Retrieva **CrewAI A2A assessment crew** — a standalone, stateless Python service exposing one skill,
`assess-arrangement`, that the backend calls over A2A from its assessment `gap` node.

<!-- OPENWIKI:START -->
## Project wiki (read first)

This service is documented in the Retrieva product wiki (OpenWiki / OKF v0.2), which lives in the
**`retrieva`** repo at `openwiki/crew/`:

- **Crew overview** — the A2A surface, the Agent Card, the vendored contract, stateless/safe-degrade:
  `retrieva/openwiki/crew/overview.md`
- **Agents & prompts** — clause-mapper → gap-analyst → control-scorer, prompt management, the eval harness:
  `retrieva/openwiki/crew/agents-and-prompts.md`
- The three repos (backend / frontend / crew) are grouped in the **`retrieva` OpenWiki workspace** — query
  across them via the OpenWiki MCP tools (`openwiki_search` / `openwiki_read`). See
  `retrieva/openwiki/workspace.md`.

### Invariants (enforced in code)

1. Output is **PROPOSED, never authoritative** (ADR-AGENT-01) — the backend's human gate decides.
   **No evidence → `insufficient_evidence`**, never an invented verdict.
2. The A2A contract's **source of truth is the backend** (`retrieva-backend/contracts/a2a/
   assessArrangement.contract.ts`); the `_schema/` here is a **vendored copy** — keep in sync.
3. LLM calls go through the **LiteLLM gateway**. Prompts: Langfuse-managed with a **Git baseline fallback**
   (`src/retrieva_assessment_crew/prompts.py`).
<!-- OPENWIKI:END -->
