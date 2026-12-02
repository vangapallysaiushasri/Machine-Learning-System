import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_service import (
    AgentAnalysisError,
    CalculationError,
    _get_model,
    calculate_expression,
    run_project_agents,
    web_research,
)
from schemas import AgentAnalysisRequest


class AgentServiceTests(unittest.TestCase):
    def test_calculator_supports_basic_arithmetic(self):
        self.assertEqual(calculate_expression("(54000 - 42000) / 42000 * 100"), 28.57142857)
        self.assertEqual(calculate_expression("2 ** 3 + 4"), 12)

    def test_calculator_rejects_code_and_unsafe_expressions(self):
        for expression in ("__import__('os').system('whoami')", "2 ** 11", "1 / 0"):
            with self.subTest(expression=expression):
                with self.assertRaises(CalculationError):
                    calculate_expression(expression)

    def test_research_tool_returns_search_titles_urls_and_summaries(self):
        with patch("agent_service.DDGS") as mocked_ddgs:
            mocked_ddgs.return_value.text.return_value = [{
                "title": "Market report",
                "href": "https://example.test/report",
                "body": "Relevant findings",
            }]
            result = web_research.invoke({"query": "project market"})

        self.assertIn("Market report", result)
        self.assertIn("https://example.test/report", result)
        self.assertIn("Relevant findings", result)

    def test_agents_receive_shared_prior_outputs_and_verified_calculations(self):
        project = SimpleNamespace(
            project_name="Example",
            project_type="Project",
            industry="Technology",
            business_model="Subscription",
            target_market="Small businesses",
            budget=10000,
            description="Example description",
            objectives="Validate demand",
            competitors="",
        )
        agents = [
            SimpleNamespace(invoke=Mock(return_value={
                "messages": [SimpleNamespace(type="ai", content="Research cites sources.")]
            })),
            SimpleNamespace(invoke=Mock(return_value={
                "messages": [SimpleNamespace(type="ai", content="The calculation is 2500.")]
            })),
            SimpleNamespace(invoke=Mock(return_value={
                "messages": [SimpleNamespace(type="ai", content="Code review complete.")]
            })),
        ]

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=False), patch(
            "agent_service._get_model", return_value=object()
        ), patch("agent_service.create_agent", side_effect=agents) as create_agent:
            result = run_project_agents(
                project=project,
                market={"market_overview": "Growing market"},
                risk_assessment={"overall_risk_score": 30},
                calculations=["10000 * 0.25"],
                code_sample="def total(items): return sum(items)",
            )

        self.assertEqual(create_agent.call_count, 3)
        self.assertEqual(result["math"]["calculations"], [
            {"expression": "10000 * 0.25", "result": 2500}
        ])
        self.assertEqual(result["code_analysis"], "Code review complete.")
        math_prompt = agents[1].invoke.call_args.args[0]["messages"][0]["content"]
        code_prompt = agents[2].invoke.call_args.args[0]["messages"][0]["content"]
        self.assertIn("Research cites sources.", math_prompt)
        self.assertIn("Research cites sources.", code_prompt)
        self.assertIn("The calculation is 2500.", code_prompt)
        self.assertTrue(result["coordination_context"]["market_analysis_used"])
        self.assertTrue(result["coordination_context"]["risk_assessment_used"])

    def test_agents_require_openrouter_key(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(AgentAnalysisError, "OPENROUTER_API_KEY"):
                _get_model()

    def test_request_requires_code_and_bounded_calculation_list(self):
        with self.assertRaises(ValueError):
            AgentAnalysisRequest(code_sample="", calculations=["1 + 1"])
        with self.assertRaises(ValueError):
            AgentAnalysisRequest(
                code_sample="print('example')",
                calculations=["1 + 1"] * 11,
            )


if __name__ == "__main__":
    unittest.main()
