"""Offline checks for the validation acceptance rules described in the report."""
import copy
import unittest
import judge_common as shared
from judge_policy import DEFAULT_POLICY, validation_decision


class ValidationContractTests(unittest.TestCase):
    def data(self):
        rows, labels = [], []
        for i in range(40):
            value = i % 2 == 0
            rows.append({"response_id": str(i), "chart_id": str(i),
                         "answer_correct": value,
                         "final_explanation_metrics": {"unsupported": value}})
            labels.extend({"response_id": str(i), "annotator": who,
                           "answer_correct": value, "final_explanation_unsupported": value}
                          for who in ["a", "b", "c", "d", "adjudicated"])
        return rows, labels

    def evaluate(self, rows, labels):
        return validation_decision({"stage": "validation", "policy": copy.deepcopy(DEFAULT_POLICY)},
                                   rows, labels, shared.agreement_ci, 100, 42)

    def test_every_pair_must_pass_even_when_mean_kappa_passes(self):
        rows, labels = self.data()
        for entry in labels:
            if entry["annotator"] == "d" and int(entry["response_id"]) < 10:
                entry["final_explanation_unsupported"] = not entry["final_explanation_unsupported"]
        result = self.evaluate(rows, labels)
        kappas = [s["cohen_kappa"] for s in result["independent_human_agreement"].values()]
        self.assertEqual(len(kappas), 6)
        self.assertGreater(sum(kappas) / 6, .6)
        self.assertLess(min(kappas), .6)
        self.assertIn("human_agreement_below_threshold_or_undefined", result["reasons"])

    def test_coverage_denominator_includes_unresolved_human_records(self):
        rows, labels = self.data()
        for entry in labels:
            if entry["annotator"] == "adjudicated" and int(entry["response_id"]) < 4:
                entry["final_explanation_unsupported"] = None
        result = self.evaluate(rows, labels)
        self.assertEqual(result["coverage_of_all_validation_responses"], .9)
        self.assertIn("insufficient_human_and_judge_coverage", result["reasons"])

    def test_answer_judge_accuracy_has_its_own_gate(self):
        rows, labels = self.data()
        self.assertEqual(self.evaluate(rows, labels)["status"], "passed")
        for row in rows[:4]: row["answer_correct"] = not row["answer_correct"]
        result = self.evaluate(rows, labels)
        self.assertEqual(result["judge_vs_adjudicated"]["f1"], 1)
        self.assertEqual(result["answer_judge_vs_adjudicated"]["accuracy"], .9)
        self.assertIn("answer_judge_accuracy_below_threshold_or_undefined", result["reasons"])


if __name__ == "__main__":
    unittest.main()
