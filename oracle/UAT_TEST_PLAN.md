# User Acceptance Test Plan

## Scope

Validate the existing Hiver AI Support Agent workflow and its optional Oracle Database persistence layer. These are planned test cases; mark each result only after executing it in the target environment.

## Preconditions

1. The Python application starts using the repository's normal quickstart.
2. The 15,000-pair retrieval corpus and 150-case golden evaluation set are available.
3. For Oracle integration tests, run `oracle/01_schema.sql` and `oracle/02_workflow_package.sql` in a dedicated Oracle schema.
4. Install the optional driver with `pip install oracledb` and configure the three Oracle environment variables described in `oracle/README.md`.

## Acceptance scenarios

| ID | Scenario | Steps | Expected result |
|---|---|---|---|
| UAT-01 | Routine inquiry | Submit a normal order-status inquiry | Intent, retrieved examples and a draft response are returned |
| UAT-02 | High-risk inquiry | Submit an account-security or payment-dispute example | The decision is escalated when the existing policy engine identifies a critical risk |
| UAT-03 | Ambiguous / multi-intent inquiry | Submit a message containing two distinct concerns | Primary and secondary intent fields are populated where supported |
| UAT-04 | Empty input | Submit an empty request to `/api/process` | HTTP 400 and a clear validation message |
| UAT-05 | LLM unavailable | Run without an LLM API key or simulate provider failure | The deterministic/offline path remains available; verifier state is visible |
| UAT-06 | Oracle persistence disabled | Run without Oracle environment variables | Inference works and reports persistence as disabled |
| UAT-07 | Oracle persistence enabled | Configure Oracle and submit a test inquiry | A row is inserted into SUPPORT_CASES and the API returns its case_id |
| UAT-08 | Assignment procedure | Call SUPPORT_CASE_PKG.ASSIGN_CASE for an existing case | Agent and ASSIGNED status are stored; an audit event is written |
| UAT-09 | Human review | Record CONFIRMED_ISSUE or FALSE_POSITIVE | Review row, case status and audit event are stored |
| UAT-10 | Reporting | Execute the queries in 03_reporting_queries.sql | Queue and operational summaries return results |

## Evidence to capture

- Screenshot of one routine inquiry and one escalated inquiry.
- API response for each scenario, including `case_id` when Oracle persistence is enabled.
- Query output for queue summary and review outcomes.
- Test execution date, environment, pass/fail status and any defect IDs.

## Important limitations

- The existing classifier and escalation logic are a prototype, not a production SLA or policy engine.
- The LLM verifier is optional and can be unavailable; do not claim deterministic behavior from an external model.
- Use synthetic or appropriately anonymized test messages. Do not store real customer credentials, payment details, OTPs or other sensitive data.
- UAT results must be measured and recorded; this document does not assert that the scenarios have already passed.
