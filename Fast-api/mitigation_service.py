import os
import json

from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

STRATEGY_KEYS = ["mitigation_strategy", "action_steps", "expected_outcome"]


def identify_risks_to_reduce(risk_rows):
    """Step 1: keep only the high-priority risks, highest score first."""

    high = [r for r in risk_rows if (r.priority_level or "").strip().lower() == "high"]
    high.sort(key=lambda r: r.risk_score, reverse=True)

    return [
        {
            "category": r.risk_category,
            "score": r.risk_score,
            "priority": r.priority_level,
            "evidence": r.risk_description,
        }
        for r in high
    ]


def generate_mitigation(project, risk_rows):

    # Step 1: collect the high-priority risks
    risks = identify_risks_to_reduce(risk_rows)

    if not risks:
        return {
            "summary": "No high-priority risks were found, so no mitigation is needed.",
            "strategies": [],
        }

    project_data = {
        "project_name": project.project_name,
        "project_type": project.project_type,
        "industry": project.industry,
        "business_model": project.business_model,
        "budget": project.budget,
        "target_market": project.target_market,
        "description": project.description,
    }

    # Step 2: send these risks to the AI to develop mitigation strategies
    prompt = f"""
    You are an expert risk management consultant.

    Create one mitigation strategy for each risk listed below, in the same order.
    Use ONLY the information provided. Do not invent statistics or facts.

    Project Information:
    {json.dumps(project_data, indent=2)}

    High-priority risks to reduce:
    {json.dumps(risks, indent=2)}

    Return ONLY valid json in this format:

    {{
        "summary": "Overall mitigation summary",
        "strategies": [
            {{
                "mitigation_strategy": "How to reduce this risk",
                "action_steps": ["Step 1", "Step 2"],
                "expected_outcome": "Expected improvement"
            }}
        ]
    }}
    """

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json"
        )
    )

    # Step 3: check the AI reply and attach each strategy to its risk
    result = json.loads(response.text)
    items = result.get("strategies")

    if not isinstance(items, list) or len(items) != len(risks):
        raise ValueError("Gemini did not return one strategy per risk")

    strategies = []
    for risk, item in zip(risks, items):
        missing = [key for key in STRATEGY_KEYS if key not in item]
        if missing:
            raise ValueError(f"Strategy missing: {', '.join(missing)}")

        # Category, score and priority come from the risk assessment, not from the AI
        strategies.append({
            "risk_category": risk["category"],
            "risk_score": risk["score"],
            "priority": risk["priority"],
            "mitigation_strategy": item["mitigation_strategy"],
            "action_steps": item["action_steps"],
            "expected_outcome": item["expected_outcome"],
        })

    return {
        "summary": result.get("summary", ""),
        "strategies": strategies,
    }
