import unittest

from seller_lead_rescue.data import generate_leads
from seller_lead_rescue.model import FEATURES, train_and_score
from seller_lead_rescue.recommendations import recommend_action


class LeadPipelineTests(unittest.TestCase):
    def test_synthetic_dataset_and_active_risk_scores(self):
        leads = generate_leads()
        scored = train_and_score(leads)

        self.assertEqual(len(leads), 1500)
        self.assertTrue(scored.active_leads["Drop-off Probability"].between(0, 1).all())
        self.assertTrue(all(0 <= score <= 1 for score in scored.metrics.values()))
        self.assertFalse(
            {"Lead Status", "Lead Converted", "Drop-off Stage", "Drop-off Reason"} & set(FEATURES)
        )

    def test_recommendation_prioritizes_escalation_and_inspection(self):
        lead = {
            "Follow-ups": 4,
            "Inspection Scheduled": True,
            "Inspection Completed": False,
            "Days Since Last Interaction": 20,
            "Valuation Completed": True,
        }
        self.assertEqual(recommend_action(lead), "Escalate to human agent")

        lead["Follow-ups"] = 1
        self.assertEqual(recommend_action(lead), "Send inspection reminder")


if __name__ == "__main__":
    unittest.main()
