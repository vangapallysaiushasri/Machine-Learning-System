import os
import json

from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

PHASE_KEYS = [
    "phase_number", "title", "objectives", "actions",
    "expected_outcomes", "priority", "timeline",
]


def generate_improvement_roadmap(project, risk_rows, prediction, swot, feasibility, mitigation):

    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY")
    )

    project_data = {
        "project_name": project.project_name,
        "project_type": project.project_type,
        "industry": project.industry,
        "business_model": project.business_model,
        "budget": project.budget,
        "target_market": project.target_market,
        "description": project.description,
    }

    risk_data = {
        "overall_risk_score": prediction.overall_risk_score if prediction else None,
        "risk_level": prediction.risk_level if prediction else None,
        "success_probability": prediction.success_probability if prediction else None,
        "category_risks": [
            {
                "category": r.risk_category,
                "score": r.risk_score,
                "priority": r.priority_level,
                "evidence": r.risk_description,
            }
            for r in risk_rows
        ],
    }

    swot_data = {
        "strengths": swot.strengths,
        "weaknesses": swot.weaknesses,
        "opportunities": swot.opportunities,
        "threats": swot.threats,
    }

    feasibility_data = {
        "feasibility_score": feasibility.feasibility_score,
        "feasibility_level": feasibility.feasibility_level,
        "explanation": feasibility.explanation,
    }

    mitigation_data = {
        "summary": mitigation.summary,
        "strategies": mitigation.strategies,
    }

    prompt = f"""
    You are an expert business consultant. Based on the following information,
    create an improvement roadmap of 3 to 5 phases for the project.
    Order the phases by priority, and base the actions on the mitigation strategies,
    the weaknesses and the threats. Use ONLY the information provided.
    Do not invent statistics or facts.

    Project details:
    {json.dumps(project_data, indent=2)}

    Risk assessment:
    {json.dumps(risk_data, indent=2)}

    SWOT analysis:
    {json.dumps(swot_data, indent=2)}

    Feasibility assessment:
    {json.dumps(feasibility_data, indent=2)}

    Mitigation strategies:
    {json.dumps(mitigation_data, indent=2)}

    Return ONLY valid json in this format:

    {{
        "roadmap_summary": "Overall roadmap summary",
        "phases": [
            {{
                "phase_number": 1,
                "title": "Phase title",
                "objectives": ["Objective 1", "Objective 2"],
                "actions": ["Action 1", "Action 2"],
                "expected_outcomes": ["Outcome 1", "Outcome 2"],
                "priority": "High",
                "timeline": "2 months"
            }}
        ]
    }}
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json"
        )
    )

    result = json.loads(response.text)
    phases = result.get("phases")

    if not isinstance(phases, list) or not phases:
        raise ValueError("Gemini returned no roadmap phases")

    for phase in phases:
        missing = [key for key in PHASE_KEYS if key not in phase]
        if missing:
            raise ValueError(f"Roadmap phase missing: {', '.join(missing)}")

    return {
        "roadmap_summary": result.get("roadmap_summary", ""),
        "total_phases": len(phases),
        "phases": phases,
    }
