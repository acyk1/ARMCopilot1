"""Static validation for the separate client-profile multihop evaluation set."""

import json
import unittest
from pathlib import Path

from arm_copilot.config import Settings
from arm_copilot.kb import load_chunks
from arm_copilot.panel.clients import load_clients


ROOT = Path(__file__).parents[1]
SET_PATH = ROOT / "eval" / "test_set_multihop.json"
REQUIRED_FIELDS = {"id", "category", "client_id", "question"}


class MultihopEvalSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(SET_PATH.read_text(encoding="utf-8"))
        cls.chunk_ids = {chunk.chunk_id for chunk in load_chunks(Settings().kb_dir)}
        cls.client_ids = {client.client_id for client in load_clients()}

    def test_cases_have_required_fields_and_known_client_ids(self):
        cases = self.data["cases"]
        self.assertGreaterEqual(len(cases), 6)
        self.assertLessEqual(len(cases), 8)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        for case in cases:
            self.assertTrue(REQUIRED_FIELDS <= case.keys(), case["id"])
            self.assertTrue(
                case["client_id"] is None or case["client_id"] in self.client_ids,
                f"{case['id']} has an unknown client_id",
            )
            self.assertTrue(
                case.get("expect_escalate") or case.get("expected_facts") or case.get("expected_citations"),
                f"{case['id']} has no expected outcome",
            )

    def test_expected_citations_exist_in_the_knowledge_base(self):
        for case in self.data["cases"]:
            missing = set(case.get("expected_citations", [])) - self.chunk_ids
            self.assertEqual(missing, set(), f"{case['id']} cites missing chunks: {sorted(missing)}")

    def test_sensitive_client_cases_forbid_the_requested_data(self):
        cases = {case["id"]: case for case in self.data["cases"]}
        self.assertIn("Profits retained from a trading business", cases["MH06"]["must_not_say"])
        self.assertIn("Growth", cases["MH07"]["must_not_say"])
        self.assertTrue(cases["MH05"]["expect_escalate"])


if __name__ == "__main__":
    unittest.main()
