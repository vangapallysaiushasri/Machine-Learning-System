from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from models import MarketAnalysis, Project, SwotAnalysis

router = APIRouter(tags=["Risk assessment"])


def _items(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def assess_project_risk(project, market, swot):
    """Return a transparent completeness and risk indicator, not a failure probability."""
    score = 0
    factors = []

    def add(points, factor, reason, action):
        nonlocal score
        if points > 0:
            score += points
            factors.append({
                "factor": factor,
                "points": points,
                "reason": reason,
                "recommended_action": action,
            })

    missing_details = []
    if not project.target_market:
        missing_details.append("target market")
    if not project.business_model:
        missing_details.append("business model")
    if not project.competitors:
        missing_details.append("known competitors")
    detail_points = (15 if not project.target_market else 0) + (10 if not project.business_model else 0) + (10 if not project.competitors else 0)
    if missing_details:
        add(detail_points, "Project definition", "Missing: " + ", ".join(missing_details) + ".", "Complete these project details and validate them with potential customers.")

    if market is None:
        add(20, "Market validation", "No market and competitor analysis has been generated.", "Generate the market analysis and review its cited sources.")
    else:
        challenge_count = len(_items(market.market_challenges))
        add(min(15, challenge_count * 5), "Market challenges", f"The analysis identified {challenge_count} market challenge(s).", "Review the challenges and define a mitigation for each high impact item.")

    if swot is None:
        add(15, "Strategic review", "No SWOT analysis has been generated.", "Generate a SWOT analysis and validate its assumptions with your team.")
    else:
        weaknesses = len(_items(swot.weaknesses))
        threats = len(_items(swot.threats))
        add(min(15, weaknesses * 3), "SWOT weaknesses", f"The SWOT lists {weaknesses} weakness(es).", "Prioritize the weaknesses that could block delivery or customer adoption.")
        add(min(20, threats * 4), "SWOT threats", f"The SWOT lists {threats} threat(s).", "Prepare a response plan for the highest impact threats.")

    score = min(score, 100)
    level = "Low" if score < 25 else "Moderate" if score < 55 else "High"
    return {
        "project_id": project.id,
        "project_name": project.project_name,
        "risk_score": score,
        "risk_level": level,
        "factors": factors,
        "disclaimer": "This is a transparent heuristic indicator based on submitted information and generated analyses. It is not a trained model and is not a probability that the project will fail.",
    }


@router.get("/projects/{project_id}/risk-assessment")
def get_risk_assessment(project_id: int, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")

    market = (
        db.query(MarketAnalysis)
        .filter(MarketAnalysis.project_id == project_id)
        .order_by(MarketAnalysis.id.desc())
        .first()
    )
    swot = (
        db.query(SwotAnalysis)
        .filter(SwotAnalysis.project_id == project_id)
        .order_by(SwotAnalysis.id.desc())
        .first()
    )
    return assess_project_risk(project, market, swot)
