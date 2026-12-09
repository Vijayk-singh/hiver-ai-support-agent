-- Business workflow procedures for the support operations application.
-- The caller controls COMMIT/ROLLBACK so these procedures can participate
-- in a larger transaction.

CREATE OR REPLACE PACKAGE support_case_pkg AS
    PROCEDURE assign_case (
        p_case_id          IN NUMBER,
        p_assigned_agent   IN VARCHAR2
    );

    PROCEDURE record_review (
        p_case_id          IN NUMBER,
        p_reviewer         IN VARCHAR2,
        p_outcome          IN VARCHAR2,
        p_notes            IN CLOB
    );
END support_case_pkg;
/

CREATE OR REPLACE PACKAGE BODY support_case_pkg AS

    PROCEDURE assign_case (
        p_case_id          IN NUMBER,
        p_assigned_agent   IN VARCHAR2
    ) IS
    BEGIN
        IF p_assigned_agent IS NULL OR TRIM(p_assigned_agent) IS NULL THEN
            RAISE_APPLICATION_ERROR(-20001, 'Assigned agent is required.');
        END IF;

        UPDATE support_cases
           SET assigned_agent = TRIM(p_assigned_agent),
               status = 'ASSIGNED',
               updated_at = SYSTIMESTAMP
         WHERE case_id = p_case_id;

        IF SQL%ROWCOUNT = 0 THEN
            RAISE_APPLICATION_ERROR(-20002, 'Support case does not exist.');
        END IF;

        INSERT INTO support_audit_logs (
            case_id, event_type, actor, event_detail
        ) VALUES (
            p_case_id, 'ASSIGNED', TRIM(p_assigned_agent),
            'Case assigned to support agent.'
        );
    END assign_case;


    PROCEDURE record_review (
        p_case_id          IN NUMBER,
        p_reviewer         IN VARCHAR2,
        p_outcome          IN VARCHAR2,
        p_notes            IN CLOB
    ) IS
        v_new_status support_cases.status%TYPE;
    BEGIN
        IF p_reviewer IS NULL OR TRIM(p_reviewer) IS NULL THEN
            RAISE_APPLICATION_ERROR(-20003, 'Reviewer is required.');
        END IF;

        IF p_outcome NOT IN (
            'CONFIRMED_ISSUE', 'FALSE_POSITIVE', 'NEEDS_FOLLOW_UP'
        ) THEN
            RAISE_APPLICATION_ERROR(-20004, 'Invalid review outcome.');
        END IF;

        IF p_outcome = 'NEEDS_FOLLOW_UP' THEN
            v_new_status := 'IN_REVIEW';
        ELSE
            v_new_status := 'RESOLVED';
        END IF;

        INSERT INTO support_reviews (
            case_id, reviewer, outcome, notes
        ) VALUES (
            p_case_id, TRIM(p_reviewer), p_outcome, p_notes
        );

        UPDATE support_cases
           SET status = v_new_status,
               updated_at = SYSTIMESTAMP
         WHERE case_id = p_case_id;

        IF SQL%ROWCOUNT = 0 THEN
            RAISE_APPLICATION_ERROR(-20002, 'Support case does not exist.');
        END IF;

        INSERT INTO support_audit_logs (
            case_id, event_type, actor, event_detail
        ) VALUES (
            p_case_id, 'REVIEW_RECORDED', TRIM(p_reviewer),
            'Review outcome: ' || p_outcome
        );
    END record_review;

END support_case_pkg;
/
