-- Operational reporting queries for an Oracle interview/demo.
-- Run after creating the schema and loading a few test cases.

-- 1. Queue overview by decision and status.
SELECT decision, status, COUNT(*) AS case_count
FROM support_cases
GROUP BY decision, status
ORDER BY decision, status;

-- 2. Daily workload and escalation volume.
SELECT TRUNC(CAST(created_at AS DATE)) AS created_day,
       COUNT(*) AS total_cases,
       SUM(CASE WHEN decision = 'ESCALATE' THEN 1 ELSE 0 END) AS escalated_cases
FROM support_cases
GROUP BY TRUNC(CAST(created_at AS DATE))
ORDER BY created_day DESC;

-- 3. Most common customer intents.
SELECT primary_intent, COUNT(*) AS ticket_count
FROM support_cases
GROUP BY primary_intent
ORDER BY ticket_count DESC
FETCH FIRST 10 ROWS ONLY;

-- 4. Cases waiting for human attention.
SELECT case_id, primary_intent, priority, risk_level,
       suggested_team, status, created_at
FROM support_cases
WHERE decision = 'ESCALATE'
  AND status IN ('OPEN', 'ASSIGNED', 'IN_REVIEW')
ORDER BY
    CASE priority
        WHEN 'P0_URGENT' THEN 1
        WHEN 'HIGH' THEN 2
        WHEN 'MEDIUM' THEN 3
        ELSE 4
    END,
    created_at;

-- 5. Human-review outcomes (useful for measuring false positives).
SELECT outcome, COUNT(*) AS review_count
FROM support_reviews
GROUP BY outcome
ORDER BY review_count DESC;

-- 6. Average model confidence by predicted decision.
SELECT decision,
       ROUND(AVG(confidence), 4) AS avg_confidence,
       COUNT(*) AS prediction_count
FROM support_cases
GROUP BY decision
ORDER BY decision;

-- 7. Case audit trail. Replace :case_id with a value from SUPPORT_CASES.
SELECT event_type, actor, event_detail, created_at
FROM support_audit_logs
WHERE case_id = :case_id
ORDER BY created_at;
