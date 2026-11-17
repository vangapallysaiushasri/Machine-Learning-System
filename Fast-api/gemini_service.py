import json
import os

from dotenv import load_dotenv

load_dotenv()

def get_client():
    """Create the Gemini client only when an AI feature is requested."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in Fast-api/.env to use AI analysis features.")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies to use Gemini AI features.") from exc
    return genai.Client(api_key=api_key)


def generate_local_market_analysis(project):
    """Build a source-free demo draft without presenting guesses as market facts."""
    competitor_names = [
        name.strip()
        for name in (project.competitors or "").replace(";", ",").split(",")
        if name.strip()
    ]
    competitors = [
        {
            "name": name,
            "website": "Not verified",
            "product": "Not verified from an external source",
            "target_segments": [],
            "pricing": "Not verified",
            "strengths": [],
            "weaknesses": [],
            "differentiators": [],
            "evidence_type": "assumption",
            "source_urls": [],
        }
        for name in competitor_names
    ]
    challenges = [
        {
            "challenge": "Customer demand has not been validated with interviews, pilot results, or sales data.",
            "evidence_type": "assumption",
            "source_urls": [],
        },
        {
            "challenge": "This demo has no external market sizing or independently verified competitor research.",
            "evidence_type": "assumption",
            "source_urls": [],
        },
    ]
    if not competitor_names:
        challenges.append({
            "challenge": "No competitor names were supplied in the project submission.",
            "evidence_type": "assumption",
            "source_urls": [],
        })

    return {
        "market_overview": (
            "LOCAL DEMO DRAFT: This is a checklist based only on submitted project details. "
            "No live market research, market-size estimates, or external sources were used."
        ),
        "target_customers": project.target_market or "Not specified in the project submission.",
        "market_opportunities": [{
            "opportunity": "Test the stated customer problem with interviews or a small pilot before investing further.",
            "evidence_type": "assumption",
            "source_urls": [],
        }],
        "market_challenges": challenges,
        "competitors": competitors,
        "industry_trends": [],
        "sources": [],
    }

REQUIRED_ANALYSIS_KEYS = {
    "market_overview",
    "target_customers",
    "market_opportunities",
    "market_challenges",
    "competitors",
    "industry_trends",
    "sources",
}


def generate_market_analysis(project):

    # Keep the endpoint usable for a local demo when no credential is configured.
    # The returned draft clearly says it contains no verified market research.
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return generate_local_market_analysis(project)

    prompt = f"""
    You are an expert market research analyst.

    Analyse the following startup/project idea.

    Project Name: {project.project_name}

    Industry: {project.industry}

    Business Model: {project.business_model}

    Target Market: {project.target_market}

    Budget: {project.budget}

    Description: {project.description}

    Objectives: {project.objectives}

    Existing Competitors: {project.competitors}

    Generate a detailed market and competitor analysis.

    Return ONLY valid JSON using this structure:

    {{
        "market_overview": "Market overview",
        "target_customers": "Target customers",
        "market_opportunities": [
            {{
                "opportunity": "Opportunity description",
                "evidence_type": "verified|estimate|assumption",
                "source_urls": ["https://example.com/source"]
            }}
        ],
        "market_challenges": [
            {{
                "challenge": "Challenge description",
                "evidence_type": "verified|estimate|assumption",
                "source_urls": ["https://example.com/source"]
            }}
        ],
        "competitors": [
            {{
                "name": "Competitor name",
                "website": "https://example.com",
                "product": "Product description",
                "target_segments": ["Target segment"],
                "pricing": "Pricing or 'Not publicly available'",
                "strengths": ["Relevant strength"],
                "weaknesses": ["Relevant weakness"],
                "differentiators": ["Differentiator against our project"],
                "evidence_type": "verified|estimate|assumption",
                "source_urls": ["https://example.com/source"]
            }}
        ],
        "industry_trends": [
            {{
                "trend": "Trend description",
                "evidence_type": "verified|estimate|assumption",
                "source_urls": ["https://example.com/source"]
            }}
        ],
        "sources": [
            {{
                "name": "Source name",
                "url": "https://example.com/source",
                "supports": "Market size, competitor pricing, or trend claim",
                "evidence_type": "verified|estimate|assumption"
            }}
        ]
    }}

    Do not invent market statistics, competitor facts, URLs, or pricing.
    Only mark information as verified when it is supported by a source URL.
    If information is unavailable, use "Not publicly available" and explain that
    in the relevant field. Keep estimates and assumptions clearly labeled.
    """

    response = get_client().models.generate_content(
        model=os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        ),
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    try:
        analysis = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise ValueError("Market analysis returned invalid JSON") from exc

    if not isinstance(analysis, dict):
        raise ValueError("Market analysis must be a JSON object")

    missing_keys = REQUIRED_ANALYSIS_KEYS - analysis.keys()
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(f"Market analysis is missing required fields: {missing}")

    for field in (
        "market_opportunities",
        "market_challenges",
        "competitors",
        "industry_trends",
        "sources",
    ):
        if not isinstance(analysis[field], list):
            raise ValueError(f"Market analysis field '{field}' must be a list")

    return analysis
