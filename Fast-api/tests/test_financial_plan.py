import json
import os
import tempfile
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.financial_plan_service import (
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_CHAT_COMPLETIONS_URL,
    FinancialPlanError,
    generate_financial_plan,
    validate_financial_plan_response,
)


def sample_llm_payload():
    return {
        "financial_plan": {
            "overview": "Prioritize MVP delivery while preserving a 20% contingency buffer.",
            "suggestions": [
                "Track monthly burn rate against milestone deliverables.",
                "Use milestone-based budgeting before scaling acquisition spend.",
                "Keep a reserve for cloud and third-party API usage growth.",
            ],
        },
        "budget_allocation": [
            {
                "category": "Product Development",
                "percentage": 45,
                "rationale": "Core engineering and testing for MVP launch.",
            },
            {
                "category": "Marketing & User Acquisition",
                "percentage": 25,
                "rationale": "Initial customer discovery and early adopter outreach.",
            },
            {
                "category": "Operations & Infrastructure",
                "percentage": 15,
                "rationale": "Hosting, tooling, and compliance essentials.",
            },
            {
                "category": "Contingency Reserve",
                "percentage": 15,
                "rationale": "Buffer for unexpected scope or infrastructure costs.",
            },
        ],
        "cost_reduction_suggestions": [
            "Start with managed open-source tooling and free-tier cloud credits.",
            "Validate demand with a focused MVP before building secondary modules.",
            "Automate repetitive QA checks to reduce manual testing overhead.",
        ],
        "funding_suggestions": [
            "Bootstrap initial validation using existing capital.",
            "Apply for startup accelerator grants or university innovation funds.",
            "Pursue angel pre-seed funding after securing pilot customers.",
        ],
        "revenue_generation_ideas": [
            "Tiered monthly SaaS subscriptions for small and mid-sized teams.",
            "Annual discounted plans to improve upfront cash flow.",
            "Paid onboarding or custom analytics add-ons for enterprise clients.",
        ],
        "project_expansion_opportunities": [
            "Launch integrations with popular project management tools.",
            "Expand from early adopters to adjacent vertical markets.",
            "Offer partner/agency white-label licensing.",
        ],
        "growth_recommendations": {
            "user_acquisition": [
                "Offer a self-serve freemium or 14-day pilot tier.",
                "Publish technical case studies and founder-focused benchmarks.",
                "Partner with startup incubators for cohort onboarding.",
            ],
            "target_market_expansion": [
                "Target remote product teams after initial startup validation.",
                "Localize pricing for emerging international startup hubs.",
                "Serve boutique consulting firms managing multiple client launches.",
            ],
            "feature_improvements": [
                "Add interactive scenario simulation for budget changes.",
                "Provide exportable investor-ready financial summary reports.",
                "Include automated alerts for runway and cost thresholds.",
            ],
            "growth_potential_ideas": [
                "Build a referral program rewarding teams with usage credits.",
                "Create benchmark templates by industry vertical.",
                "Develop an ecosystem API for third-party financial dashboards.",
            ],
        },
    }


class FinancialPlanServiceTests(unittest.TestCase):
    def test_validate_computes_estimated_amounts_for_positive_budget(self):
        raw = json.dumps(sample_llm_payload())
        result = validate_financial_plan_response(raw, positive_budget=20000.0)

        self.assertEqual(result["budget_allocation"][0]["estimated_amount"], 9000.0)
        self.assertEqual(result["budget_allocation"][1]["estimated_amount"], 5000.0)
        self.assertEqual(len(result["growth_recommendations"]["user_acquisition"]), 3)

    def test_validate_handles_missing_budget_and_markdown_fences(self):
        raw = f"```json\n{json.dumps(sample_llm_payload())}\n```"
        result = validate_financial_plan_response(raw, positive_budget=None)

        for item in result["budget_allocation"]:
            self.assertIsNone(item["estimated_amount"])

    def test_validate_rejects_invalid_budget_percentages(self):
        payload = sample_llm_payload()
        payload["budget_allocation"][0]["percentage"] = 120
        with self.assertRaises(FinancialPlanError):
            validate_financial_plan_response(json.dumps(payload), positive_budget=10000)

    def test_generate_financial_plan_uses_openrouter_when_configured(self):
        project = SimpleNamespace(
            project_name="FinPilot",
            project_type="SaaS",
            industry="FinTech",
            business_model="Subscription",
            target_market="Early-stage startups",
            budget=10000,
            description="Financial risk dashboard",
            objectives="Launch MVP in 3 months",
            competitors=None,
        )
        content = json.dumps(sample_llm_payload())
        response_body = json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode("utf-8")
        fake_response = BytesIO(response_body)
        fake_response.__enter__ = lambda self: self
        fake_response.__exit__ = lambda self, exc_type, exc, traceback: False

        with patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": ""},
            clear=False,
        ), patch("services.financial_plan_service.urlopen", return_value=fake_response) as mocked:
            result = generate_financial_plan(project)

        req = mocked.call_args.args[0]
        req_payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(req.full_url, OPENROUTER_CHAT_COMPLETIONS_URL)
        self.assertEqual(req_payload["model"], DEFAULT_OPENROUTER_MODEL)
        self.assertEqual(result["budget_allocation"][0]["estimated_amount"], 4500.0)

    def test_generate_financial_plan_uses_gemini_when_only_gemini_configured(self):
        project = SimpleNamespace(
            project_name="LeanOps",
            project_type="Web App",
            industry="Productivity",
            business_model=None,
            target_market=None,
            budget=None,
            description="Workflow planner",
            objectives="Validate with beta users",
            competitors=None,
        )
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps(sample_llm_payload())
        )

        with patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "", "GEMINI_API_KEY": "test-gemini-key"},
            clear=False,
        ), patch("services.financial_plan_service.get_gemini_client", return_value=fake_client):
            result = generate_financial_plan(project)

        self.assertIn("financial_plan", result)
        self.assertIsNone(result["budget_allocation"][0]["estimated_amount"])

    def test_generate_financial_plan_requires_configured_provider(self):
        project = SimpleNamespace(project_name="NoKeyApp")
        with patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "your_openrouter_api_key_here", "GEMINI_API_KEY": ""},
            clear=False,
        ):
            with self.assertRaisesRegex(FinancialPlanError, "No AI provider is configured"):
                generate_financial_plan(project)


class FinancialPlanEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.temp_dir.name, "test_financial_plan.db")
        os.environ["DATABASE_URL"] = f"sqlite:///{cls.db_path}"

        import database
        import main

        cls.database = database
        cls.main = main
        cls.test_engine = create_engine(
            f"sqlite:///{cls.db_path}",
            connect_args={"check_same_thread": False},
        )
        cls.TestingSessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=cls.test_engine
        )
        database.Base.metadata.create_all(bind=cls.test_engine)

        def override_get_db():
            db = cls.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        cls.override_get_db = override_get_db
        main.app.dependency_overrides[database.get_db] = override_get_db
        cls.client = TestClient(main.app)

    @classmethod
    def tearDownClass(cls):
        cls.main.app.dependency_overrides.clear()
        cls.test_engine.dispose()
        cls.database.engine.dispose()
        cls.temp_dir.cleanup()

    def test_swagger_and_existing_routes_available(self):
        home_resp = self.client.get("/")
        self.assertEqual(home_resp.status_code, 200)

        docs_resp = self.client.get("/docs")
        self.assertEqual(docs_resp.status_code, 200)

        openapi = self.client.get("/openapi.json").json()
        paths = openapi["paths"]
        self.assertIn("/projects/{project_id}/financial-plan", paths)
        self.assertIn("post", paths["/projects/{project_id}/financial-plan"])
        self.assertIn("get", paths["/projects/{project_id}/financial-plan"])
        # Preserve existing Milestone 1 & 2 routes
        self.assertIn("/projects", paths)
        self.assertIn("/projects/{project_id}/market-analysis", paths)
        self.assertIn("/projects/{project_id}/swot", paths)
        self.assertIn("/projects/{project_id}/risk-assessment", paths)
        self.assertIn("/projects/{project_id}/feasibility", paths)
        self.assertIn("/projects/{project_id}/report", paths)

    def test_financial_plan_valid_project_and_persistence(self):
        create_resp = self.client.post(
            "/projects",
            json={
                "project_name": "EcoTrack AI",
                "project_type": "SaaS",
                "industry": "CleanTech",
                "business_model": "B2B Subscription",
                "target_market": "Mid-market logistics companies",
                "budget": 50000,
                "description": "Carbon footprint tracking platform for fleets",
                "objectives": "Onboard 20 pilot fleets within 6 months",
                "competitors": "Persefoni, Watershed",
            },
        )
        self.assertEqual(create_resp.status_code, 200)
        project_id = create_resp.json()["project_id"]

        expected_plan = validate_financial_plan_response(
            json.dumps(sample_llm_payload()), positive_budget=50000
        )
        with patch(
            "routers.financial_plan.generate_financial_plan",
            return_value=expected_plan,
        ):
            plan_resp = self.client.post(f"/projects/{project_id}/financial-plan")

        self.assertEqual(plan_resp.status_code, 201)
        data = plan_resp.json()
        expected_keys = {
            "project_id",
            "financial_plan",
            "budget_allocation",
            "cost_reduction_suggestions",
            "funding_suggestions",
            "revenue_generation_ideas",
            "project_expansion_opportunities",
            "growth_recommendations",
        }
        self.assertEqual(set(data.keys()), expected_keys)
        self.assertEqual(data["project_id"], project_id)
        self.assertEqual(data["budget_allocation"][0]["estimated_amount"], 22500.0)

        get_resp = self.client.get(f"/projects/{project_id}/financial-plan")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["project_id"], project_id)

    def test_financial_plan_missing_optional_fields(self):
        create_resp = self.client.post(
            "/projects",
            json={
                "project_name": "MinimalProject",
                "project_type": "Mobile App",
                "industry": "EdTech",
                "description": "Study flashcard app",
                "objectives": "Release beta",
            },
        )
        self.assertEqual(create_resp.status_code, 200)
        project_id = create_resp.json()["project_id"]

        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps(sample_llm_payload())
        )
        with patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "", "GEMINI_API_KEY": "test-gemini-key"},
            clear=False,
        ), patch("services.financial_plan_service.get_gemini_client", return_value=fake_client):
            resp = self.client.post(f"/projects/{project_id}/financial-plan")

        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertEqual(data["project_id"], project_id)
        self.assertIsNone(data["budget_allocation"][0]["estimated_amount"])

    def test_financial_plan_invalid_project_ids(self):
        self.assertEqual(self.client.post("/projects/999999/financial-plan").status_code, 404)
        self.assertEqual(self.client.post("/projects/0/financial-plan").status_code, 404)
        self.assertEqual(self.client.post("/projects/not-an-id/financial-plan").status_code, 422)

    def test_financial_plan_ai_failure_returns_clear_502(self):
        create_resp = self.client.post(
            "/projects",
            json={
                "project_name": "FailureCaseProject",
                "project_type": "Startup",
                "industry": "HealthTech",
                "description": "Remote triage tool",
                "objectives": "Validate workflow",
            },
        )
        project_id = create_resp.json()["project_id"]

        with patch(
            "routers.financial_plan.generate_financial_plan",
            side_effect=FinancialPlanError("No AI provider is configured."),
        ):
            resp = self.client.post(f"/projects/{project_id}/financial-plan")

        self.assertEqual(resp.status_code, 502)
        self.assertIn("No AI provider is configured", resp.json()["detail"])


if __name__ == "__main__":
    unittest.main()
