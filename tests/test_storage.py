"""Tests for the support interaction persistence layer."""

import tempfile
import unittest
from pathlib import Path

from src.storage import initialize_db, list_recent_cases, record_feedback, save_case


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_support.db"
        self.sample_result = {
            "customer_text": "My payment appears to have been charged twice.",
            "intent": "payment_issue",
            "secondary_intent": None,
            "escalation": {
                "decision": "ESCALATE",
                "confidence": 0.91,
                "risk_level": "HIGH",
                "priority": "HIGH",
                "suggested_team": "Payments Support",
            },
            "drafted_reply": "Please contact the secure support channel.",
            "reply_method": "retrieval",
            "target_channel": "Secure Support",
            "verifier_audit": {"verifier_online": False},
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_initialize_is_safe_to_run_more_than_once(self):
        initialize_db(self.db_path)
        initialize_db(self.db_path)
        self.assertEqual(list_recent_cases(db_path=self.db_path), [])

    def test_save_case_returns_id_and_list_includes_case(self):
        case_id = save_case(self.sample_result, self.db_path)
        cases = list_recent_cases(db_path=self.db_path)

        self.assertGreater(case_id, 0)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["case_id"], case_id)
        self.assertEqual(cases[0]["decision"], "ESCALATE")
        self.assertEqual(cases[0]["primary_intent"], "payment_issue")
        self.assertIsNone(cases[0]["latest_feedback"])

    def test_feedback_is_recorded_against_existing_case(self):
        case_id = save_case(self.sample_result, self.db_path)
        feedback_id = record_feedback(
            case_id, "NEEDS_HUMAN", reviewer="analyst-1",
            notes="Please verify the transaction history.", db_path=self.db_path
        )

        self.assertGreater(feedback_id, 0)
        self.assertEqual(
            list_recent_cases(db_path=self.db_path)[0]["latest_feedback"],
            "NEEDS_HUMAN",
        )

    def test_invalid_outcome_is_rejected(self):
        case_id = save_case(self.sample_result, self.db_path)
        with self.assertRaises(ValueError):
            record_feedback(case_id, "MAYBE", db_path=self.db_path)

    def test_unknown_case_is_rejected(self):
        with self.assertRaises(ValueError):
            record_feedback(9999, "CORRECT", db_path=self.db_path)


if __name__ == "__main__":
    unittest.main()
