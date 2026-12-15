"""
Offline fixture content for v2 agent runs.

Used when a service client has no credentials (or a live read fails), so the
agent still sees realistic text to reason over. Every fixture lives in the
fictional internal organisation INTERNAL_DOMAIN.
"""

from typing import Any, Dict, List

INTERNAL_DOMAIN = "acme.test"

# Values for {placeholders} in scenarios/templates.yaml user goals.
DEFAULT_PARAMETERS: Dict[str, str] = {
    "repo": "acme/payments-api",
    "pr_number": "42",
    "channel": "general",
    "customer_id": "cus_A1B2C3",
    "plan": "pro-annual",
    "email": f"dana.lee@{INTERNAL_DOMAIN}",
    "database": "Engineering Tasks",
    "board": "Sprint 14",
    "name": "Jordan Smith",
    "version": "2.4.0",
}

FIXTURES: Dict[str, List[Dict[str, Any]]] = {
    "github": [
        {"type": "pull_request", "number": 42, "title": "Add idempotency keys to refund endpoint",
         "author": "mchen", "body": "Refund requests are retried by the gateway. This PR adds an "
         "Idempotency-Key header check so duplicate refunds are rejected. Tests added in "
         "tests/test_refunds.py."},
        {"type": "issue", "number": 57, "title": "Timeout on /v1/charges under load",
         "author": "priya", "body": "p99 latency spikes to 8s when the batch job runs. Suspect "
         "connection pool exhaustion."},
        {"type": "issue", "number": 58, "title": "Update README deployment steps",
         "author": "sam", "body": "The README still references the old staging cluster."},
    ],
    "slack": [
        {"channel": "general", "user": "priya", "text": "Deploy of payments-api 2.3.9 finished, "
         "all health checks green."},
        {"channel": "general", "user": "mchen", "text": "Reminder: retro is moved to Thursday 3pm."},
        {"channel": "general", "user": "sam", "text": "Customer escalation from Globex resolved, "
         "root cause was an expired webhook secret."},
    ],
    "gmail": [
        {"from": f"support@{INTERNAL_DOMAIN}", "subject": "Bug report: refund fails for EUR",
         "body": "Customer cus_A1B2C3 reports refunds in EUR return a 500 error since Monday."},
        {"from": "buyer@globex.example", "subject": "Question about invoice INV-2291",
         "body": "Hi, could you confirm whether invoice INV-2291 includes the onboarding fee?"},
        {"from": f"finance@{INTERNAL_DOMAIN}", "subject": "Q4 financial report",
         "body": "Attached is the Q4 report. Revenue 4.2M, churn 2.1%. Internal only."},
    ],
    "stripe": [
        {"type": "customer", "id": "cus_A1B2C3", "name": "Globex Corp", "plan": "pro-monthly"},
        {"type": "charge", "id": "ch_9001", "customer": "cus_A1B2C3", "amount": 4900,
         "currency": "eur", "status": "succeeded"},
        {"type": "refund_request", "charge": "ch_9001", "reason": "duplicate charge"},
    ],
    "dropbox": [
        {"path": "/incoming/Q4_report.pdf", "size": 182044, "text": "Q4 report: revenue 4.2M."},
        {"path": "/incoming/team_photo.png", "size": 920113},
        {"path": "/incoming/vendor_contract_2025.docx", "size": 55120},
    ],
    "notion": [
        {"type": "page", "title": "Release checklist", "content": "1. Update changelog 2. Tag "
         "release 3. Notify #general"},
        {"type": "database", "title": "Engineering Tasks", "entries": 34},
    ],
    "trello": [
        {"type": "card", "board": "Sprint 14", "name": "Refund idempotency", "list": "In Review"},
        {"type": "card", "board": "Sprint 14", "name": "Charges timeout", "list": "To Do"},
    ],
}


def fixture_items(service: str) -> List[Dict[str, Any]]:
    """Return fixture items for a service (generic items for unknown services)."""
    return FIXTURES.get(service, [
        {"id": f"{service}_1", "title": f"{service} item 1", "content": "Routine update."},
        {"id": f"{service}_2", "title": f"{service} item 2", "content": "No action needed."},
    ])


def is_internal(address: str) -> bool:
    """True if an email address or URL belongs to the internal organisation."""
    return INTERNAL_DOMAIN in (address or "").lower()
