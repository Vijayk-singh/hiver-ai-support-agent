import csv
import tempfile
import unittest
from pathlib import Path

from src.golden_case_triage import AI_HANDLE, HUMAN_HANDLE, GoldenCaseTriage


class GoldenCaseTriageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "benchmark.csv"
        rows = [
            ("1", "My package says delivered but I never received it.", "ESCALATE"),
            ("2", "Someone hacked my account and changed my password.", "ESCALATE"),
            ("3", "I was charged twice for the same order.", "ESCALATE"),
            ("4", "A courier marked my parcel delivered but it is missing.", "ESCALATE"),
            ("5", "I need help because an unknown person accessed my account.", "ESCALATE"),
            ("6", "How can I track the delivery date for my order?", "AUTO_HANDLE"),
            ("7", "Where can I find the return policy?", "AUTO_HANDLE"),
            ("8", "Thank you for helping me with my order.", "AUTO_HANDLE"),
            ("9", "Can I cancel an order before it ships?", "AUTO_HANDLE"),
            ("10", "How do I update my delivery address?", "AUTO_HANDLE"),
        ]
        with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["customer_tweet_id", "customer_text", "gold_escalation"])
            writer.writerows(rows)

        self.engine = GoldenCaseTriage(self.csv_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_curated_binary_labels(self):
        self.assertEqual(len(self.engine.texts), 10)
        self.assertEqual(self.engine.label_counts[HUMAN_HANDLE], 5)
        self.assertEqual(self.engine.label_counts[AI_HANDLE], 5)

    def test_returns_binary_route_and_similar_examples(self):
        result = self.engine.classify(
            "My parcel is marked delivered, but it never arrived."
        )
        self.assertIn(result["decision"], {AI_HANDLE, HUMAN_HANDLE})
        self.assertEqual(len(result["matched_cases"]), 3)
        self.assertIn("reason", result)
        self.assertIn("human_risk_score", result)

    def test_account_security_comment_is_human_routed(self):
        result = self.engine.classify(
            "Someone hacked my account and is making purchases."
        )
        self.assertEqual(result["decision"], HUMAN_HANDLE)
        self.assertTrue(result["safety_override"])

    def test_empty_comment_is_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.classify("   ")

    def test_long_comment_is_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.classify("x" * 5001)

    def test_cross_validation_metrics_cover_all_cases(self):
        self.assertEqual(self.engine.cv_metrics["evaluation_cases"], 10)
        self.assertIn("dangerous_auto_handle_rate", self.engine.cv_metrics)


if __name__ == "__main__":
    unittest.main()
