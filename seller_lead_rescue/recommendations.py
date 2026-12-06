import pandas as pd


def recommend_action(lead: pd.Series) -> str:
    if lead["Follow-ups"] >= 4:
        return "Escalate to human agent"
    if lead["Inspection Scheduled"] and not lead["Inspection Completed"]:
        return "Send inspection reminder"
    if lead["Days Since Last Interaction"] >= 7:
        return "Schedule follow-up"
    if lead["Valuation Completed"] and not lead["Inspection Scheduled"]:
        return "Offer valuation review"
    if not lead["Valuation Completed"]:
        return "Offer valuation review"
    return "Schedule follow-up"
