#!/usr/bin/env python
"""Eval-gated prompt promotion (RTV-81c) — promote the crew's managed prompts from `latest` to
`production` ONLY if the crew beats the golden dataset.

Governance mirror of the backend's scripts/promoteVerdictJudge.ts: a seeded/iterated crew prompt
version is labelled `latest` (it reaches the DEV overlay via LANGFUSE_PROMPT_LABEL=latest); this
script is the deliberate, measured gate that moves those same versions to `production`, but only
when the crew eval passes.

What it does:
  1. Forces LANGFUSE_PROMPT_LABEL=latest, then runs the EXISTING crew eval logic (reuses
     eval/run_eval.py's dataset loader + default_runner + evaluate + aggregate — the metrics are NOT
     re-implemented here) over eval/dataset.jsonl and reads the aggregate `overall`.
  2. Compares `overall` to --min-overall (default 0.6).
  3. DEFAULT = dry-run: prints `overall` + a clear PASS/FAIL and does NOT relabel. Below threshold →
     exit non-zero (a real failure); passing but no --promote → exit 0 with a DRY-RUN note.
  4. With --promote AND a passing score: adds the `production` label to the `latest` version of each
     of the 6 managed crew prompts, via the Langfuse API
     (PATCH /api/public/v2/prompts/{name}/versions/{version} with {"newLabels": ["production"]}).
     `latest` is Langfuse-managed and preserved; newLabels is additive.

Run from the HOST (in-process crew → LiteLLM on localhost:4000), same env as eval/run_eval.py:
    LITELLM_BASE_URL=http://localhost:4000 LITELLM_API_KEY=... LITELLM_MODEL=openai/tier-standard \
    LANGFUSE_HOST=... LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... \
    uv run python scripts/promote_prompts.py [--min-overall 0.6] [--promote]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import ssl
import sys
import urllib.parse
import urllib.request
from pathlib import Path


def _ssl_context() -> ssl.SSLContext:
    """TLS context that trusts the same CAs the Langfuse SDK does. Python's default urllib context
    can miss the system root store on macOS (→ CERTIFICATE_VERIFY_FAILED against cloud.langfuse.com);
    certifi's bundle is what httpx/the SDK use, so use it here too."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001 — fall back to the default context if certifi is absent
        return ssl.create_default_context()

# Reuse the existing eval harness (dataset loading + runner + scoring) — never duplicate the metrics.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from run_eval import DATASET, default_runner, evaluate, load_dataset, print_report  # noqa: E402

from retrieva_assessment_crew.evaluation import aggregate  # noqa: E402
from retrieva_assessment_crew.prompts import (  # noqa: E402
    CLAUSE_MAPPER_GOAL_NAME,
    CONTROL_SCORER_GOAL_NAME,
    GAP_ANALYST_GOAL_NAME,
    GAP_TASK_NAME,
    MAP_TASK_NAME,
    SCORE_TASK_NAME,
)

# The 6 managed crew prompts (3 task descriptions + 3 agent goals) — same set seed_prompts.py seeds.
MANAGED_PROMPTS = [
    MAP_TASK_NAME,
    GAP_TASK_NAME,
    SCORE_TASK_NAME,
    CLAUSE_MAPPER_GOAL_NAME,
    GAP_ANALYST_GOAL_NAME,
    CONTROL_SCORER_GOAL_NAME,
]


def _lf_env() -> tuple[str, str, str]:
    host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_BASEURL")
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not (host and public_key and secret_key):
        print("✗ LANGFUSE_HOST / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY must be set.")
        sys.exit(1)
    return host.rstrip("/"), public_key, secret_key


def _auth_header(public_key: str, secret_key: str) -> str:
    return "Basic " + base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()


def get_version_for_label(host: str, auth: str, prompt: str, label: str) -> int:
    url = f"{host}/api/public/v2/prompts/{urllib.parse.quote(prompt)}?label={urllib.parse.quote(label)}"
    req = urllib.request.Request(url, headers={"Authorization": auth})
    with urllib.request.urlopen(req, context=_ssl_context()) as resp:  # noqa: S310 — our Langfuse host
        body = json.loads(resp.read())
    version = body.get("version")
    if not isinstance(version, int):
        raise RuntimeError(f'prompt "{prompt}" has no version at label {label}')
    return version


def add_label(host: str, auth: str, prompt: str, version: int, label: str) -> list[str]:
    url = f"{host}/api/public/v2/prompts/{urllib.parse.quote(prompt)}/versions/{version}"
    data = json.dumps({"newLabels": [label]}).encode()
    req = urllib.request.Request(
        url, data=data, method="PATCH", headers={"Authorization": auth, "Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, context=_ssl_context()) as resp:  # noqa: S310
        body = json.loads(resp.read())
    return body.get("labels", [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval-gated latest→production promotion for crew prompts.")
    parser.add_argument("--min-overall", type=float, default=0.6, help="promote only if aggregate overall >= this")
    parser.add_argument("--promote", action="store_true", help="apply the production relabel on PASS (default: dry-run)")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args(argv)

    # Force the crew onto the `latest` label for this measured run (resolve_prompt reads this).
    os.environ["LANGFUSE_PROMPT_LABEL"] = "latest"

    print("=" * 66)
    print(f"Promote gate: crew prompts (latest → production)  |  threshold overall >= {args.min_overall}")
    print("  MODE: --promote (will relabel on PASS)" if args.promote else "  MODE: dry-run (no relabel)")
    print("=" * 66)

    # --- measurement: reuse run_eval.py's loader + runner + scoring ---
    cases = load_dataset(args.dataset)
    rows = evaluate(cases, default_runner())
    agg = aggregate([r["scores"] for r in rows])
    print_report(rows, agg)

    overall = agg["overall"]
    passed = overall >= args.min_overall
    print("\n" + "=" * 66)
    print(f"  latest overall = {overall:.3f}   threshold = {args.min_overall}   => {'PASS' if passed else 'FAIL'}")

    if not passed:
        print(f"\n✗ BLOCKED (below threshold): {overall:.3f} < {args.min_overall} — NOT promoted.")
        return 1

    if not args.promote:
        print("\n✓ DRY-RUN: would promote (use --promote to apply). Nothing relabelled.")
        return 0

    # PASS + --promote: relabel the `latest` version of each managed prompt as `production`.
    host, public_key, secret_key = _lf_env()
    auth = _auth_header(public_key, secret_key)
    print()
    for name in MANAGED_PROMPTS:
        version = get_version_for_label(host, auth, name, "latest")
        labels = add_label(host, auth, name, version, "production")
        print(f"✓ PROMOTED: {name} v{version} now labelled [{', '.join(labels)}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
