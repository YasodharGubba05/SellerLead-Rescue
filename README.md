# SellerLead Rescue

### A Predictive Analytics Prototype Inspired by CARS24

> **Inspired by CARS24's AI-powered seller engagement and lead recovery initiatives, SellerLead Rescue explores how predictive analytics can help identify potential seller drop-offs earlier, understand disengagement patterns, and recommend targeted recovery actions.**

An independent data analytics and machine learning prototype exploring a specific challenge in the used-car marketplace: **how to prevent potential sellers from dropping out of the selling journey and recover leads before they are lost.**

## The Inspiration

CARS24's seller journey involves multiple stages, from initial inquiry and vehicle valuation to inspection, negotiation, and transaction completion.

Inspired specifically by CARS24's work on AI-powered seller engagement and recovery of lost leads, this project explores an additional opportunity:

**What if data could help identify which sellers are likely to drop off, understand why they're losing interest, and recommend the right action to bring them back?**

Rather than focusing solely on recovering lost leads, SellerLead Rescue explores how analytics and predictive modeling could make the recovery process more proactive.

## The Problem

In an online automotive marketplace, every seller who begins the selling journey but fails to complete it represents a potential lost transaction.

Challenges may include:

- Sellers abandoning the process before completing valuation or inspection
- Delayed follow-ups leading to reduced seller engagement
- Limited visibility into which leads are most likely to disengage
- Recovery teams spending time on leads without clear prioritization
- Difficulty identifying recurring bottlenecks across the seller funnel

## Our Solution

SellerLead Rescue combines funnel analytics, predictive modeling, and recovery recommendations into a unified dashboard.

### 1. Seller Funnel Analytics

Analyze the seller journey across different stages to identify conversion gaps, abandonment patterns, and operational bottlenecks.

### 2. Drop-off Analysis

Explore disengagement patterns based on interaction history, journey stage, vehicle characteristics, and recorded drop-off reasons.

### 3. Predictive Lead Risk Scoring

Use machine learning to estimate the likelihood of an active lead dropping off, helping teams prioritize sellers who may need attention.

### 4. Recovery Recommendations

Generate actionable suggestions based on observed lead behavior:

- Follow-up reminders for inactive leads
- Valuation reviews for sellers showing pricing concerns
- Inspection scheduling assistance
- Human-agent escalation for repeatedly disengaged sellers

### 5. Interactive Analytics Dashboard

Present conversion metrics, funnel bottlenecks, drop-off patterns, high-risk leads, and suggested recovery actions through an interactive Streamlit dashboard.

## Potential Impact for CARS24

This prototype explores how a predictive analytics layer could complement existing seller engagement and recovery workflows.

Potential benefits include:

- **Proactive lead recovery:** Identify sellers showing disengagement signals before they are permanently lost.
- **Smarter prioritization:** Focus recovery efforts on leads with higher potential for successful re-engagement.
- **Improved funnel visibility:** Identify journey stages where conversion losses are concentrated.
- **Personalized interventions:** Recommend follow-ups based on seller behavior instead of relying exclusively on generic outreach.
- **Data-driven optimization:** Analyze patterns to understand which recovery strategies could be most effective.

## Tech Stack

- Python
- Pandas & NumPy
- Scikit-learn
- Streamlit
- Plotly
- Logistic Regression

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app generates a reproducible 1,500-lead CSV at `data/seller_leads.csv` on first launch. The sidebar can regenerate the synthetic data.

## Project Scope

SellerLead Rescue is an independent proof of concept built using synthetic data. It does not use CARS24's internal customer data, integrate with its systems, or claim measured improvements in seller conversion or recovery.

The goal is to demonstrate how analytics and machine learning could be applied to a real-world challenge within CARS24's automotive marketplace.
