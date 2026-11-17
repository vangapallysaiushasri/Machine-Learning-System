import json
import os

from gemini_service import get_client

SWOT_KEYS = ["strengths", "weaknesses", "opportunities", "threats"]


def generate_local_swot(project, market):
    """Build a clearly labeled planning draft from submitted fields only."""
    strengths = ["LOCAL HEURISTIC: A project description has been provided for review."]
    if project.objectives:
        strengths.append("LOCAL HEURISTIC: The submission includes stated objectives.")
    if project.target_market:
        strengths.append("LOCAL HEURISTIC: The submission names a target market to validate.")

    weaknesses = [
        "LOCAL HEURISTIC: The submission does not include customer interview, pilot, or sales evidence.",
        "LOCAL HEURISTIC: A budget amount is provided without a cost breakdown or runway estimate.",
    ]
    if not project.business_model:
        weaknesses.append("LOCAL HEURISTIC: The submission does not specify a business model.")

    opportunities = [
        "LOCAL HEURISTIC: Interview people in the stated target market and test the core problem.",
        "LOCAL HEURISTIC: Run a small pilot and use feedback to refine the product and objectives.",
    ]
    if market and market.market_opportunities:
        opportunities.append("LOCAL HEURISTIC: Review the listed market opportunity as an unverified hypothesis.")
    else:
        opportunities.append("LOCAL HEURISTIC: Research the industry and identify a specific unmet customer need.")

    threats = [
        "LOCAL HEURISTIC: Customer demand may be lower than expected until validated.",
        "LOCAL HEURISTIC: Actual development and operating costs may exceed the submitted budget.",
    ]
    if project.competitors:
        threats.append("LOCAL HEURISTIC: Listed competitors may already serve some of the same customers; compare them using verified sources.")
    else:
        threats.append("LOCAL HEURISTIC: Competitors have not been identified in the submission.")

    return {
        "strengths": strengths,
        "weaknesses": weaknesses,
        "opportunities": opportunities,
        "threats": threats,
    }


def generate_swot(project, market):
    """Ask Gemini for a SWOT analysis using the project and its market analysis."""

    if not os.getenv("GEMINI_API_KEY", "").strip():
        return generate_local_swot(project, market)

    if market:
        market_context = json.dumps({
            "market_overview": market.market_overview,
            "target_customers": market.target_customers,
            "market_opportunities": market.market_opportunities,
            "market_challenges": market.market_challenges,
            "competitors": market.competitors,
            "industry_trends": market.industry_trends,
        })
    else:
        market_context = "Market analysis not available yet."

    prompt = f"""
    You are a startup and project strategy analyst.

    Create a SWOT analysis using ONLY the information below.

    Project Name: {project.project_name}
    Project Type: {project.project_type}
    Industry: {project.industry}
    Business Model: {project.business_model}
    Target Market: {project.target_market}
    Budget: {project.budget}
    Description: {project.description}
    Objectives: {project.objectives}
    Known Competitors: {project.competitors}

    Market Analysis:
    {market_context}

    Give 3 to 5 short, specific points for each category.
    Do not invent statistics or facts that are not in the information above.

    Return ONLY valid JSON in this structure:

    {{
        "strengths": ["..."],
        "weaknesses": ["..."],
        "opportunities": ["..."],
        "threats": ["..."]
    }}
    """

    response = get_client().models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )

    swot = json.loads(response.text)

    missing = [key for key in SWOT_KEYS if key not in swot]
    if missing:
        raise ValueError(f"Gemini response missing: {', '.join(missing)}")

    return swot
