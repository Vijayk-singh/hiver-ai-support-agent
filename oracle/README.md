# Oracle Database Integration (Interview Extension)

This folder adds an Oracle-oriented enterprise persistence and workflow layer around the existing Hiver AI Support Agent. The existing Python classification, TF-IDF retrieval, response drafting, verifier and escalation pipeline remain the AI core.

## What is included

- `01_schema.sql`: relational schema for support cases, human reviews and audit history.
- `02_workflow_package.sql`: PL/SQL procedures for assignment and human review.
- `03_reporting_queries.sql`: operational SQL queries for queues, escalation volume and review outcomes.
- `UAT_TEST_PLAN.md`: test scenarios aligned with a customer implementation and acceptance workflow.

The Flask API also supports optional persistence through `src/oracle_store.py`. When Oracle settings are absent, the application continues to run without a database connection.

## Setup

1. Create or select a dedicated Oracle Autonomous Database schema.
2. Run `01_schema.sql`, then `02_workflow_package.sql` using SQL Developer, Database Actions or another Oracle SQL client.
3. Install the optional driver:

   ```bash
   pip install oracledb
   ```

4. Set these environment variables in your local `.env` file:

   ```env
   ORACLE_USER=your_schema_user
   ORACLE_PASSWORD=your_schema_password
   ORACLE_DSN=your_host:1521/your_service_name
   ```

   For Autonomous Database, use the connection details supplied by your database and wallet configuration where applicable. Never commit real credentials or wallet files.

5. Start the existing application:

   ```bash
   python3 src/app.py
   ```

6. Submit a test message through the UI or:

   ```bash
   curl -X POST http://localhost:5000/api/process \
     -H "Content-Type: application/json" \
     -d '{"text":"My account may have been accessed by someone else."}'
   ```

7. When Oracle persistence is configured and successful, the JSON response includes `case_id` and `oracle_persistence: "saved"`. Without Oracle configuration it includes `oracle_persistence: "disabled"`. A database failure does not take down inference; it is logged and returned as `oracle_persistence: "failed"`.

## Database model

`SUPPORT_CASES` stores the model's triage result and draft reply. `SUPPORT_REVIEWS` stores human outcomes. `SUPPORT_AUDIT_LOGS` stores assignment and review events. This supports a simple lifecycle:

`OPEN → ASSIGNED → IN_REVIEW → RESOLVED`

The PL/SQL package deliberately does not COMMIT. Transaction ownership stays with the caller.

## Interview positioning

Describe this honestly as an **Oracle Database integration extension** to an existing Python AI support prototype. The SQL schema and PL/SQL workflow are included, and the Python app has an optional Oracle persistence adapter. Only claim an OCI deployment or APEX front end after you have actually deployed and tested those components.

For a short interview demo, show:
1. A ticket being classified and escalated by the existing agent.
2. The resulting record in `SUPPORT_CASES`.
3. `SUPPORT_CASE_PKG.RECORD_REVIEW` recording an analyst's outcome.
4. The SQL reporting query showing the operational queue.
