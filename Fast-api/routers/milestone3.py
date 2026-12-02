from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from models import (
    Project, RiskAssessment, SuccessPrediction, SwotAnalysis,
    FeasibilityAssessment, MitigationStrategy,
)

from mitigation_service import generate_mitigation
from roadmap_service import generate_improvement_roadmap


router = APIRouter(
    tags=["Milestone 3"]
)

RISK_CATEGORY_COUNT = 5   # one risk assessment run saves one row per category


def require_project(db: Session, project_id: int):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def get_latest(db: Session, model, project_id: int):
    return (
        db.query(model)
        .filter(model.project_id == project_id)
        .order_by(model.id.desc())
        .first()
    )


def get_latest_risks(db: Session, project_id: int):
    """The rows of the most recent risk assessment run."""
    return (
        db.query(RiskAssessment)
        .filter(RiskAssessment.project_id == project_id)
        .order_by(RiskAssessment.id.desc())
        .limit(RISK_CATEGORY_COUNT)
        .all()
    )


@router.post("/projects/{project_id}/mitigation", status_code=201)
def create_mitigation(project_id: int, db: Session = Depends(get_db)):

    project = require_project(db, project_id)
    risks = get_latest_risks(db, project_id)

    if not risks:
        raise HTTPException(status_code=400, detail="Run the risk assessment first")

    try:
        result = generate_mitigation(project, risks)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Mitigation generation failed: {str(e)}")

    record = MitigationStrategy(
        project_id=project_id,
        summary=result["summary"],
        strategies=result["strategies"],
    )

    db.add(record)
    db.commit()

    return {
        "project_id": project_id,
        "status": "success",
        "message": "Mitigation strategies generated and saved",
        "data": result
    }


@router.get("/projects/{project_id}/mitigation")
def get_mitigation(project_id: int, db: Session = Depends(get_db)):

    require_project(db, project_id)
    result = get_latest(db, MitigationStrategy, project_id)

    if not result:
        raise HTTPException(status_code=404, detail="No mitigation strategies found")

    return result


@router.get("/projects/{project_id}/roadmap")
def create_roadmap(project_id: int, db: Session = Depends(get_db)):

    project = require_project(db, project_id)
    risks = get_latest_risks(db, project_id)
    prediction = get_latest(db, SuccessPrediction, project_id)
    swot = get_latest(db, SwotAnalysis, project_id)
    feasibility = get_latest(db, FeasibilityAssessment, project_id)
    mitigation = get_latest(db, MitigationStrategy, project_id)

    if not risks or not swot or not feasibility or not mitigation:
        raise HTTPException(
            status_code=400,
            detail="Run the risk assessment, SWOT, feasibility and mitigation first"
        )

    try:
        roadmap = generate_improvement_roadmap(
            project, risks, prediction, swot, feasibility, mitigation
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Roadmap generation failed: {str(e)}")

    return {
        "project_id": project_id,
        "status": "success",
        "message": "Improvement roadmap generated successfully",
        "data": roadmap
    }
