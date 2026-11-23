import json
import os

from gemini_service import get_client

REQUIRED_KEYS = ["recommendation_text", "expected_benefit", "priority"]
PRIORITIES = ["High", "Medium", "Low"]


def generate_recommendations(project, swot):
    """Ask Gemini for prioritized recommendations based on the project and its SWOT."""

    if not os.getenv("GEMINI_API_KEY", "").strip():
        return [
            {
                "recommendation_text": "LOCAL HEURISTIC: Interview people in the stated target market and test whether the problem is important to them.",
                "expected_benefit": "Collects customer evidence before significant product or marketing spend.",
                "priority": "High",
            },
            {
                "recommendation_text": "LOCAL HEURISTIC: Run a small pilot with clear measures for adoption, repeat use, and customer feedback.",
                "expected_benefit": "Shows whether the proposed solution works for real users and what needs to change.",
                "priority": "High",
            },
            {
                "recommendation_text": "LOCAL HEURISTIC: Break the submitted budget into development, operating, and contingency costs.",
                "expected_benefit": "Makes funding assumptions and possible runway gaps easier to review.",
                "priority": "Medium",
            },
            {
                "recommendation_text": "LOCAL HEURISTIC: Verify competitor products and pricing from public, reliable sources before choosing differentiators.",
                "expected_benefit": "Replaces assumptions about competitors with evidence the team can cite.",
                "priority": "Medium",
            },
        ]

    swot_context = json.dumps({
        "strengths": swot.strengths,
        "weaknesses": swot.weaknesses,
        "opportunities": swot.opportunities,
        "threats": swot.threats,
    })

    prompt = f"""
    You are a startup and project strategy advisor.

    Give practical recommendations for the project below, based on its SWOT analysis.

    Project Name: {project.project_name}
    Project Type: {project.project_type}
    Industry: {project.industry}
    Business Model: {project.business_model}
    Target Market: {project.target_market}
    Budget: {project.budget}
    Description: {project.description}
    Objectives: {project.objectives}

    SWOT Analysis:
    {swot_context}

    Give 4 to 6 recommendations.
    Each one must address a weakness or threat, or use a strength or opportunity.
    Priority must be exactly one of: High, Medium, Low.
    Do not invent statistics or facts that are not in the information above.

    Return ONLY valid JSON in this structure:

    {{
        "recommendations": [
            {{
                "recommendation_text": "What to do",
                "expected_benefit": "What improves if this is done",
                "priority": "High"
            }}
        ]
    }}
    """

    response = get_client().models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )

    items = json.loads(response.text).get("recommendations")

    if not isinstance(items, list) or not items:
        raise ValueError("Gemini returned no recommendations")

    for item in items:
        missing = [key for key in REQUIRED_KEYS if key not in item]
        if missing:
            raise ValueError(f"Recommendation missing: {', '.join(missing)}")
        if item["priority"] not in PRIORITIES:
            raise ValueError(f"Invalid priority: {item['priority']}")

    return items
