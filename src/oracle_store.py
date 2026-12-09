"""Optional Oracle Database persistence for the Hiver support agent.

The AI pipeline remains usable without Oracle. Configure ORACLE_USER,
ORACLE_PASSWORD and ORACLE_DSN to persist inference results.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)


class OracleStoreError(RuntimeError):
    """Raised when an enabled Oracle persistence operation fails."""


def is_configured() -> bool:
    """Return True only when all required Oracle connection settings exist."""
    return all(
        os.getenv(key, "").strip()
        for key in ("ORACLE_USER", "ORACLE_PASSWORD", "ORACLE_DSN")
    )


def persist_case(result: Mapping[str, Any]) -> Optional[int]:
    """Persist one SupportAgentResult.model_dump() payload.

    Returns the generated CASE_ID, or None when Oracle persistence is not
    configured. Raises OracleStoreError on a configured but failed write.
    """
    if not is_configured():
        return None

    try:
        import oracledb  # Optional dependency; install with: pip install oracledb
    except ImportError as exc:
        raise OracleStoreError(
            "Oracle persistence is configured but python-oracledb is not installed."
        ) from exc

    escalation = result.get("escalation") or {}
    if hasattr(escalation, "model_dump"):
        escalation = escalation.model_dump()
    if not isinstance(escalation, Mapping):
        escalation = {}

    verifier_audit = result.get("verifier_audit")
    connection = None

    try:
        connection = oracledb.connect(
            user=os.environ["ORACLE_USER"],
            password=os.environ["ORACLE_PASSWORD"],
            dsn=os.environ["ORACLE_DSN"],
        )
        with connection.cursor() as cursor:
            case_id_var = cursor.var(oracledb.DB_TYPE_NUMBER)
            cursor.execute(
                """
                INSERT INTO support_cases (
                    customer_text,
                    primary_intent,
                    secondary_intent,
                    decision,
                    confidence,
                    risk_level,
                    priority,
                    suggested_team,
                    drafted_reply,
                    reply_method,
                    target_channel,
                    verifier_audit_json
                ) VALUES (
                    :customer_text,
                    :primary_intent,
                    :secondary_intent,
                    :decision,
                    :confidence,
                    :risk_level,
                    :priority,
                    :suggested_team,
                    :drafted_reply,
                    :reply_method,
                    :target_channel,
                    :verifier_audit_json
                )
                RETURNING case_id INTO :case_id
                """,
                {
                    "customer_text": str(result.get("customer_text", "")),
                    "primary_intent": result.get("intent"),
                    "secondary_intent": result.get("secondary_intent"),
                    "decision": escalation.get("decision", "AUTO_HANDLE"),
                    "confidence": escalation.get("confidence"),
                    "risk_level": escalation.get("risk_level"),
                    "priority": escalation.get("priority"),
                    "suggested_team": escalation.get("suggested_team"),
                    "drafted_reply": result.get("drafted_reply"),
                    "reply_method": result.get("reply_method"),
                    "target_channel": result.get("target_channel"),
                    "verifier_audit_json": (
                        json.dumps(verifier_audit, ensure_ascii=False, default=str)
                        if verifier_audit is not None
                        else None
                    ),
                    "case_id": case_id_var,
                },
            )
            generated_id = case_id_var.getvalue()
            if isinstance(generated_id, list):
                generated_id = generated_id[0] if generated_id else None

        connection.commit()
        return int(generated_id) if generated_id is not None else None

    except Exception as exc:
        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                logger.exception("Oracle rollback failed.")
        raise OracleStoreError("Could not persist the support case to Oracle.") from exc
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                logger.exception("Could not close Oracle connection cleanly.")
