import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase
from langchain_core.messages import AIMessage

from documents.models import AgentInteraction, Conversation, Document
from documents.services.agent.multi_hop_workflow import (
    _apply_chart,
    _execute_financial,
    build_multihop_plan,
    run_multihop_workflow,
    should_use_multihop,
)
from documents.services.agent.evidence_builder import build_evidence_pack, response_sources
from documents.services.agent.evidence_verifier import verify_evidence
from documents.services.agent.comparative_analysis import (
    build_comparative_analysis,
    build_report_vintage_pack,
    should_use_comparative_workflow,
)
from documents.services.agent.financial_commentary import (
    _commentary_grounding_issues,
    build_commentary_brief,
    commentary_detail_level,
    deterministic_commentary,
    generate_financial_commentary,
)
from documents.services.agent.executive_summary import (
    build_executive_summary_brief,
    generate_executive_summary,
    should_generate_executive_summary,
)
from documents.services.agent.financial_report_generator import (
    _metric_tables_markdown,
    build_financial_report_brief,
    deterministic_financial_report,
    generate_financial_report,
    generate_financial_report_from_brief,
    prepare_financial_report,
    should_generate_financial_report,
)
from documents.services.agent.report_planner import (
    build_report_plan,
    normalize_report_configuration,
)
from documents.services.agent.management_claim_verification import (
    build_management_claim_brief,
    generate_management_claim_verification,
    management_claim_intent,
    should_verify_management_claim,
)
from documents.services.agent.narrative_consistency import (
    build_narrative_consistency_brief,
    generate_narrative_consistency,
    narrative_consistency_intent,
    narrative_search_steps,
    should_compare_narratives,
)
from documents.services.agent.outlook_verification import (
    build_outlook_verification_brief,
    generate_outlook_verification,
    outlook_plan_steps,
    outlook_verification_intent,
    should_verify_outlook,
)
from documents.services.agent import tools as agent_tools
from documents.services.agent.llm_gateway import LLMCall, chat
from documents.services.agent.state_graph_workflow import (
    _executive_summary_node,
    _financial_report_node,
    _financial_commentary_node,
    _align_comparative_chart_series,
    _compatible_comparative_chart_series,
    _plan_node,
    _route_after_financial_commentary,
    _management_claim_verification_node,
    _route_after_management_claim_verification,
    _narrative_consistency_node,
    _outlook_verification_node,
    run_stategraph_multihop_workflow,
)
from documents.services.agent.plan_repairer import repair_plan
from documents.services.agent.plan_validator import PlanValidator
from documents.services.agent.query_normalizer import normalize_query
from documents.services.agent.query_intelligence import analyze_query
from documents.services.agent.prompt_registry import (
    get_prompt,
    prompt_metadata,
    render_prompt,
)
from documents.services.agent.analysis_workflow import _run_series_analysis
from documents.services.agent.quantitative_workflow import (
    extract_latest_year_count,
    parse_chart_request,
    run_chart_workflow,
)
from documents.services.agent.report_comparison import (
    ComparativeValue,
    _values_in_report,
    extract_comparative_values,
    parse_report_vintage_request,
    report_metrics_in_question,
)
from documents.services.agent.tools import (
    FinancialSeriesResult,
    _canonical_metric,
    financial_series_tool,
)
from documents.services.agent.agents.supervisor import (
    SmartRouter,
    _run_relationship_workflow,
)
from documents.views import (
    _can_recover_chart_from_history,
    _chart_request_details,
    _collect_current_turn_tools,
    _conversation_history,
    _chart_series_metadata,
    _fast_chart_preflight,
    _fast_metric_preflight,
    _fast_valuation_preflight,
    _chart_followup_query,
    _report_comparison_preflight,
    _is_report_vintage_request,
    _resolve_contextual_followup,
    _wants_report_comparison,
)
from documents.services.ollama_config import get_ollama_base_url


class NarrativeConsistencyEngineTests(SimpleTestCase):
    def _pack(self):
        return {
            "qualitative_evidence": [
                {
                    "id": "qualitative:1",
                    "domain": "strategy",
                    "subject": "expansion internationale",
                    "text": "En 2022, la croissance repose sur l'expansion internationale.",
                    "sources": [{
                        "document_id": 22,
                        "document": "Rapport Annuel 2022",
                        "publication_year": 2022,
                        "page": 18,
                        "quote": "La croissance repose sur l'expansion internationale.",
                        "evidence_status": "partial",
                    }],
                },
                {
                    "id": "qualitative:2",
                    "domain": "strategy",
                    "subject": "expansion internationale",
                    "text": "En 2024, la croissance combine expansion internationale et acquisitions.",
                    "sources": [{
                        "document_id": 24,
                        "document": "Rapport Annuel 2024",
                        "publication_year": 2024,
                        "page": 12,
                        "quote": "La croissance combine expansion internationale et acquisitions.",
                        "evidence_status": "partial",
                    }],
                },
            ],
            "conflicts": [],
        }

    def test_simple_document_lookup_does_not_trigger_narrative_engine(self):
        question = "Que dit le rapport 2024 sur l'expansion internationale ?"
        self.assertFalse(should_compare_narratives(question))
        intelligence = analyze_query(question)
        self.assertEqual(intelligence["recommended_workflow"], "document_agent")

    def test_temporal_narrative_comparison_routes_to_stategraph(self):
        question = (
            "Comment le discours sur l'expansion internationale a-t-il évolué "
            "entre les rapports 2022 et 2024 ?"
        )
        self.assertTrue(narrative_consistency_intent(question)["required"])
        self.assertTrue(normalize_query(question)["requires_narrative_consistency"])
        self.assertEqual(analyze_query(question)["intent"], "narrative_consistency")
        self.assertTrue(should_use_multihop(question))

    def test_builds_one_parallel_search_hop_per_year(self):
        steps = narrative_search_steps(
            "Compare le discours sur les risques entre 2022 et 2024"
        )
        self.assertEqual([step["years"] for step in steps], [[2022], [2023], [2024]])

    def test_brief_tracks_publication_coverage(self):
        brief = build_narrative_consistency_brief(
            "Compare le discours entre 2022 et 2024", self._pack()
        )
        self.assertEqual(brief["covered_publication_years"], [2022, 2024])
        self.assertFalse(brief["complete_publication_coverage"])

    @patch("documents.services.agent.narrative_consistency.chat")
    def test_validates_evidence_ids_and_keeps_grounded_evolution(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=json.dumps({"comparisons": [{
                "theme": "Moteurs de croissance",
                "status": "evolved",
                "evidence_ids": ["qualitative:1", "qualitative:2", "unknown:9"],
                "summary": "Le discours ajoute les acquisitions à l'expansion internationale.",
                "confidence": 0.91,
            }]}),
            provider="openai",
            model="gpt-4o-mini",
            purpose="narrative_consistency",
            elapsed_seconds=0.2,
        )
        result = generate_narrative_consistency(
            "Comment le discours a-t-il évolué entre 2022 et 2024 ?",
            self._pack(),
        )
        self.assertEqual(result["comparisons"][0]["status"], "evolved")
        self.assertEqual(
            result["comparisons"][0]["evidence_ids"],
            ["qualitative:1", "qualitative:2"],
        )
        self.assertIn("Rapport Annuel 2022, page 18", result["answer"])

    @patch("documents.services.agent.narrative_consistency.chat")
    def test_does_not_claim_disappearance_without_full_coverage(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=json.dumps({"comparisons": [{
                "theme": "Expansion internationale",
                "status": "disappeared",
                "evidence_ids": ["qualitative:1"],
                "summary": "Le thème disparaît.",
                "confidence": 0.95,
            }]}),
            provider="openai",
            model="gpt-4o-mini",
            purpose="narrative_consistency",
            elapsed_seconds=0.2,
        )
        result = generate_narrative_consistency(
            "Le thème disparaît-il entre 2022 et 2024 ?", self._pack()
        )
        self.assertEqual(result["comparisons"][0]["status"], "insufficient")
        self.assertLessEqual(result["comparisons"][0]["confidence"], 0.49)

    @patch("documents.services.agent.state_graph_workflow.generate_narrative_consistency")
    def test_stategraph_node_preserves_result_and_trace(self, mocked_generate):
        mocked_generate.return_value = {
            "answer": "Analyse narrative",
            "status": "complete",
            "overall_status": "stable",
            "comparisons": [],
            "mode": "llm_structured",
        }
        update = _narrative_consistency_node({
            "question": "Compare le discours entre les rapports 2022 et 2024",
            "results": [],
            "evidence_pack": {},
            "evidence_verification": {"status": "complete"},
            "llm_calls": [],
        })
        self.assertEqual(update["answer"], "Analyse narrative")
        self.assertEqual(update["narrative_consistency"]["overall_status"], "stable")


class OutlookVerificationEngineTests(SimpleTestCase):
    @staticmethod
    def _pack(*, measurable=True):
        outlook = (
            "La direction vise un chiffre d'affaires de 900 M MAD en 2024."
            if measurable
            else "La direction ambitionne de poursuivre une croissance rentable."
        )
        return {
            "qualitative_evidence": [
                {
                    "id": "qualitative:1",
                    "domain": "strategy",
                    "subject": "perspectives de croissance",
                    "text": outlook,
                    "sources": [{
                        "document_id": 21,
                        "document": "Rapport Annuel 2021",
                        "publication_year": 2021,
                        "page": 14,
                        "quote": outlook,
                        "evidence_status": "partial",
                    }],
                },
                {
                    "id": "qualitative:2",
                    "domain": "management_commentary",
                    "subject": "croissance réalisée",
                    "text": "En 2024, la progression a été portée par l'activité internationale.",
                    "sources": [{
                        "document_id": 24,
                        "document": "Rapport Annuel 2024",
                        "publication_year": 2024,
                        "page": 79,
                        "quote": "La progression a été portée par l'activité internationale.",
                        "evidence_status": "partial",
                    }],
                },
            ],
            "facts": [{
                "id": "revenue:2024:consolidated:1",
                "subject": "revenue",
                "fiscal_year": 2024,
                "scope": "consolidated",
                "value": 1204.3,
                "unit": "M MAD",
                "currency": "MAD",
                "usable": True,
                "sources": [{
                    "document_id": 24,
                    "document": "Rapport Annuel 2024",
                    "publication_year": 2024,
                    "page": 70,
                    "quote": "Chiffre d'affaires 1 204,3 M MAD",
                    "evidence_status": "verified",
                }],
            }, {
                "id": "net_income:2024:consolidated:1",
                "subject": "net_income",
                "fiscal_year": 2024,
                "scope": "consolidated",
                "value": 75.3,
                "unit": "M MAD",
                "currency": "MAD",
                "usable": True,
                "sources": [],
            }],
        }

    def test_simple_outlook_lookup_stays_documentary(self):
        question = "Quelles sont les perspectives annoncées dans le rapport 2024 ?"
        self.assertFalse(should_verify_outlook(question))
        self.assertEqual(analyze_query(question)["recommended_workflow"], "document_agent")

    def test_outlook_comparison_routes_to_stategraph_before_claim_engine(self):
        question = (
            "Les objectifs de chiffre d'affaires annoncés en 2021 ont-ils été "
            "atteints en 2024 ?"
        )
        self.assertTrue(outlook_verification_intent(question)["required"])
        self.assertTrue(normalize_query(question)["requires_outlook_verification"])
        self.assertEqual(analyze_query(question)["intent"], "outlook_verification")
        self.assertTrue(should_use_multihop(question))

    def test_plan_separates_announcement_outcomes_and_financial_facts(self):
        steps = outlook_plan_steps(
            "Vérifie si l'objectif de chiffre d'affaires annoncé en 2021 a été atteint en 2024",
            ["revenue"],
        )
        self.assertEqual(steps[0]["years"], [2021])
        self.assertEqual(steps[1]["years"], [2024])
        self.assertEqual(steps[2]["metric"], "revenue")
        self.assertEqual(steps[2]["years"], [2024])

    def test_year_parser_keeps_announcement_before_later_range(self):
        intent = outlook_verification_intent(
            "Compare les perspectives annoncées en 2021 avec les résultats "
            "publiés entre 2022 et 2025."
        )
        self.assertEqual(intent["announcement_year"], 2021)
        self.assertEqual(intent["outcome_years"], [2022, 2023, 2024, 2025])

    def test_brief_keeps_only_later_financial_facts(self):
        pack = self._pack()
        pack["facts"].append({
            **pack["facts"][0],
            "id": "revenue:2020:consolidated:1",
            "fiscal_year": 2020,
        })
        brief = build_outlook_verification_brief(
            "L'objectif annoncé en 2021 a-t-il été atteint en 2024 ?", pack
        )
        self.assertEqual(len(brief["outlook_statements"]), 1)
        self.assertNotIn(
            "revenue:2020:consolidated:1",
            {fact["id"] for fact in brief["subsequent_financial_facts"]},
        )

    @patch("documents.services.agent.outlook_verification.chat")
    def test_validates_ids_and_keeps_only_comparable_kpi(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=json.dumps({"assessments": [{
                "outlook_evidence_id": "qualitative:1",
                "status": "attained",
                "result_fact_ids": [
                    "revenue:2024:consolidated:1",
                    "net_income:2024:consolidated:1",
                    "invented:1",
                ],
                "explanation_evidence_ids": ["qualitative:2", "invented:2"],
                "explanation": "Le chiffre d'affaires publié dépasse la cible annoncée.",
                "confidence": 0.94,
            }]}),
            provider="openai",
            model="gpt-4o-mini",
            purpose="outlook_verification",
            elapsed_seconds=0.2,
        )
        result = generate_outlook_verification(
            "L'objectif de chiffre d'affaires annoncé en 2021 a-t-il été atteint en 2024 ?",
            self._pack(),
        )
        assessment = result["assessments"][0]
        self.assertEqual(assessment["status"], "attained")
        self.assertEqual(
            assessment["result_fact_ids"], ["revenue:2024:consolidated:1"]
        )
        self.assertEqual(assessment["explanation_evidence_ids"], ["qualitative:2"])
        self.assertIn("Rapport Annuel 2021, page 14", result["answer"])

    @patch("documents.services.agent.outlook_verification.chat")
    def test_qualitative_ambition_cannot_be_declared_attained(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=json.dumps({"assessments": [{
                "outlook_evidence_id": "qualitative:1",
                "status": "attained",
                "result_fact_ids": ["revenue:2024:consolidated:1"],
                "explanation_evidence_ids": [],
                "explanation": "La croissance est positive.",
                "confidence": 0.95,
            }]}),
            provider="openai",
            model="gpt-4o-mini",
            purpose="outlook_verification",
            elapsed_seconds=0.2,
        )
        result = generate_outlook_verification(
            "L'ambition annoncée en 2021 a-t-elle été réalisée en 2024 ?",
            self._pack(measurable=False),
        )
        self.assertEqual(result["assessments"][0]["status"], "not_measurable")
        self.assertEqual(result["assessments"][0]["result_fact_ids"], [])
        self.assertNotIn("croissance est positive", result["assessments"][0]["explanation"])
        self.assertLessEqual(result["assessments"][0]["confidence"], 0.65)

    @patch("documents.services.agent.outlook_verification.chat")
    def test_entity_target_cannot_use_consolidated_result(self, mocked_chat):
        pack = self._pack()
        pack["qualitative_evidence"][0]["text"] = (
            "CR2 prévoit un chiffre d'affaires de 320 M MAD en 2024."
        )
        mocked_chat.return_value = LLMCall(
            content=json.dumps({"assessments": [{
                "outlook_evidence_id": "qualitative:1",
                "status": "attained",
                "result_fact_ids": ["revenue:2024:consolidated:1"],
                "explanation_evidence_ids": [],
                "explanation": "Le chiffre d'affaires consolidé dépasse la cible.",
                "confidence": 0.95,
            }]}),
            provider="openai",
            model="gpt-4o-mini",
            purpose="outlook_verification",
            elapsed_seconds=0.2,
        )
        result = generate_outlook_verification(
            "La prévision de CR2 annoncée en 2021 a-t-elle été atteinte en 2024 ?",
            pack,
        )
        self.assertEqual(result["assessments"][0]["status"], "insufficient")
        self.assertEqual(result["assessments"][0]["result_fact_ids"], [])

    def test_mmad_perspective_is_measurable_and_scoped_to_cr2(self):
        pack = self._pack()
        pack["qualitative_evidence"][0]["text"] = (
            "CR2 contribue à la dynamique commerciale du Groupe avec des "
            "perspectives de chiffre d'affaires de 320 MMAD en 2025."
        )
        brief = build_outlook_verification_brief(
            "La perspective de CR2 annoncée en 2021 a-t-elle été atteinte en 2024 ?",
            pack,
        )
        self.assertTrue(brief["outlook_statements"][0]["measurable_target"])
        self.assertEqual(brief["outlook_statements"][0]["scope"], "cr2")

    @patch("documents.services.agent.state_graph_workflow.generate_outlook_verification")
    def test_stategraph_node_preserves_outlook_result(self, mocked_generate):
        mocked_generate.return_value = {
            "answer": "Vérification des perspectives",
            "status": "complete",
            "overall_status": "attained",
            "assessments": [],
            "mode": "llm_structured",
        }
        update = _outlook_verification_node({
            "question": "L'objectif annoncé en 2021 a-t-il été atteint en 2024 ?",
            "results": [],
            "evidence_pack": {},
            "evidence_verification": {"status": "complete"},
            "llm_calls": [],
        })
        self.assertEqual(update["answer"], "Vérification des perspectives")
        self.assertEqual(update["outlook_verification"]["overall_status"], "attained")


class PromptRegistryTests(SimpleTestCase):
    def test_every_active_prompt_is_registered_and_non_empty(self):
        prompt_ids = (
            "financial_agent",
            "document_agent",
            "supervisor",
            "multi_hop_planner",
            "multi_hop_synthesis",
            "financial_commentary",
            "executive_summary",
            "management_claim_verification",
            "narrative_consistency",
            "outlook_verification",
            "kpi_extraction",
            "figure_extraction",
            "vision_metric_extraction",
            "vision_assets_extraction",
            "retrieval_query_variants",
        )
        for prompt_id in prompt_ids:
            with self.subTest(prompt_id=prompt_id):
                self.assertTrue(get_prompt(prompt_id))
                self.assertEqual(prompt_metadata(prompt_id)["prompt_version"], "v1")

    def test_render_requires_every_declared_context_value(self):
        with self.assertRaises(KeyError):
            render_prompt("retrieval_query_variants", COUNT=2)

    def test_render_replaces_context_without_leaving_placeholders(self):
        rendered = render_prompt(
            "retrieval_query_variants",
            COUNT=2,
            QUERY="Compare le chiffre d'affaires en 2023 et 2024",
        )
        self.assertNotIn("<<", rendered)
        self.assertIn("2 variantes", rendered)
        self.assertIn("chiffre d'affaires", rendered)


class FinancialCommentaryTests(SimpleTestCase):
    @staticmethod
    def _evidence_pack(*, documented_driver=False):
        qualitative_text = (
            "La progression s'explique principalement par le développement international."
            if documented_driver
            else "Le groupe poursuit son développement international."
        )
        return {
            "facts": [{
                "id": "revenue:2024:consolidated:1",
                "subject": "revenue",
                "fiscal_year": 2024,
                "period": "annual",
                "scope": "consolidated",
                "value": 1_204_300_000,
                "unit": "MAD",
                "currency": "MAD",
                "status": "verified",
                "usable": True,
                "sources": [{
                    "document_id": 24,
                    "document": "Rapport Annuel 2024",
                    "page": 70,
                    "quote": "Chiffre d'affaires 1 204 300 000 MAD",
                    "evidence_status": "verified",
                    "verified": True,
                }],
            }, {
                "id": "revenue:2023:consolidated:1",
                "subject": "revenue",
                "fiscal_year": 2023,
                "period": "annual",
                "scope": "consolidated",
                "value": 999,
                "unit": "MAD",
                "currency": "MAD",
                "status": "conflicting",
                "usable": False,
                "sources": [],
            }],
            "calculations": ["Variation calculée de 2023 à 2024 : +1,07 %"],
            "qualitative_evidence": [{
                "domain": "strategy",
                "subject": "développement international",
                "text": qualitative_text,
                "sources": [{
                    "document_id": 24,
                    "document": "Rapport Annuel 2024",
                    "page": 18,
                    "quote": qualitative_text,
                    "evidence_status": "partial",
                }],
            }],
            "external_evidence": [],
            "conflicts": [],
            "missing_information": [],
            "candidate_sources": [],
            "coverage": 1.0,
        }

    @staticmethod
    def _verification():
        return {
            "status": "complete",
            "coverage": 1.0,
            "confidence": 0.95,
            "missing_requirements": {
                "financial": [],
                "documentary": [],
                "external": [],
            },
        }

    def test_detail_level_is_selected_without_llm(self):
        self.assertEqual(commentary_detail_level("Fais un résumé bref"), "executive")
        self.assertEqual(commentary_detail_level("Fais une analyse détaillée"), "detailed")
        self.assertEqual(commentary_detail_level("Compare les KPI en détail"), "detailed")
        self.assertEqual(commentary_detail_level("Analyse les résultats"), "detailed")

    def test_brief_separates_context_from_documented_drivers(self):
        context_brief = build_commentary_brief(
            "Analyse la performance",
            self._evidence_pack(documented_driver=False),
            self._verification(),
        )
        driver_brief = build_commentary_brief(
            "Analyse la performance",
            self._evidence_pack(documented_driver=True),
            self._verification(),
        )

        self.assertEqual(len(context_brief["documentary_context"]), 1)
        self.assertEqual(context_brief["documented_drivers"], [])
        self.assertEqual(len(driver_brief["documented_drivers"]), 1)
        self.assertEqual(len(context_brief["verified_facts"]), 1)
        self.assertEqual(context_brief["verified_facts"][0]["display_value"], "1 204,3 M MAD")

    @patch("documents.services.agent.financial_commentary.chat")
    def test_grounded_model_commentary_is_kept(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=(
                "Les données proviennent des rapports annuels de HPS, notamment "
                "le **Rapport Annuel 2024, page 70**. Le chiffre d'affaires atteint "
                "1 204,3 M MAD en 2024 selon "
                "**Rapport Annuel 2024, page 70**."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="commentary",
            elapsed_seconds=0.2,
        )

        result = generate_financial_commentary(
            "Analyse le chiffre d'affaires",
            self._evidence_pack(),
            self._verification(),
        )

        self.assertEqual(result["mode"], "llm_grounded")
        self.assertIn("1 204,3 M MAD", result["answer"])

    @patch("documents.services.agent.financial_commentary.chat")
    def test_validated_number_may_be_rounded_for_display(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=(
                "Le chiffre d'affaires atteint 1 204 M MAD en 2024 selon "
                "**Rapport Annuel 2024, page 70**."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="commentary",
            elapsed_seconds=0.2,
        )

        result = generate_financial_commentary(
            "Analyse le chiffre d'affaires",
            self._evidence_pack(),
            self._verification(),
        )

        self.assertEqual(result["mode"], "llm_grounded")

    @patch("documents.services.agent.financial_commentary.chat")
    def test_invented_number_uses_deterministic_fallback(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content="Le chiffre d'affaires progresse de 999,99 %.",
            provider="openai",
            model="gpt-4o-mini",
            purpose="commentary",
            elapsed_seconds=0.2,
        )

        result = generate_financial_commentary(
            "Analyse le chiffre d'affaires",
            self._evidence_pack(),
            self._verification(),
        )

        self.assertEqual(result["mode"], "deterministic_guard_fallback")
        self.assertNotIn("999,99 %", result["answer"])

    @patch("documents.services.agent.financial_commentary.chat")
    def test_unsupported_causality_uses_deterministic_fallback(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=(
                "Le chiffre d'affaires atteint 1 204,3 M MAD en 2024. "
                "Cette évolution s'explique par la baisse des coûts."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="commentary",
            elapsed_seconds=0.2,
        )

        result = generate_financial_commentary(
            "Analyse le chiffre d'affaires",
            self._evidence_pack(),
            self._verification(),
        )

        self.assertEqual(result["mode"], "deterministic_guard_fallback")
        self.assertNotIn("baisse des coûts", result["answer"])

    @patch("documents.services.agent.financial_commentary.chat")
    def test_isolated_speculative_sentence_is_removed_without_losing_analysis(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=(
                "Le chiffre d'affaires atteint 1 204,3 M MAD en 2024 selon "
                "**Rapport Annuel 2024, page 70**. "
                "Cette évolution soulève des questions sur la gestion des coûts."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="commentary",
            elapsed_seconds=0.2,
        )

        result = generate_financial_commentary(
            "Analyse le chiffre d'affaires",
            self._evidence_pack(),
            self._verification(),
        )

        self.assertEqual(result["mode"], "llm_grounded_sanitized")
        self.assertIn("1 204,3 M MAD", result["answer"])
        self.assertNotIn("gestion des coûts", result["answer"])

    @patch("documents.services.agent.financial_commentary.chat")
    def test_causal_paragraph_requires_its_own_citation(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=(
                "La croissance est soutenue par des projets stratégiques.\n\n"
                "Le chiffre d'affaires atteint 1 204,3 M MAD selon "
                "**Rapport Annuel 2024, page 70**."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="commentary",
            elapsed_seconds=0.2,
        )

        result = generate_financial_commentary(
            "Analyse le chiffre d'affaires",
            self._evidence_pack(documented_driver=True),
            self._verification(),
        )

        self.assertEqual(result["mode"], "deterministic_guard_fallback")
        self.assertIn("uncited_causal_claim", result["guard_issues"])


class MultiHopWorkflowTests(SimpleTestCase):
    @staticmethod
    def _financial_result():
        return {
            "step": {"id": "metric_1", "kind": "financial_series", "metric": "revenue", "years": [2022, 2023, 2024]},
            "series": [
                {"year": 2022, "value": 1_000_000},
                {"year": 2023, "value": 1_200_000},
                {"year": 2024, "value": 1_400_000},
            ],
        }

    def test_only_relationship_questions_trigger_multihop(self):
        self.assertTrue(should_use_multihop(
            "Comment les acquisitions influencent-elles la croissance et les risques d'intégration ?"
        ))
        self.assertFalse(should_use_multihop("Quel était le chiffre d'affaires en 2024 ?"))

    def test_financial_market_relationship_triggers_multihop(self):
        self.assertTrue(should_use_multihop(
            "Mets en relation l'évolution du chiffre d'affaires entre 2021 et "
            "2025 avec la valorisation boursière actuelle, sans présenter la "
            "corrélation comme une causalité."
        ))

    def test_comparative_chart_renders_two_series(self):
        rendered = agent_tools.comparative_chart_tool(
            "line",
            [
                {"metric": "revenue", "label": "Chiffre d'affaires", "labels": ["2023", "2024"], "values": [100, 130]},
                {"metric": "net_income", "label": "Résultat net", "labels": ["2023", "2024"], "values": [10, 8]},
            ],
            colors=["bleu", "violet"],
        )

        self.assertIn("/api/chart-image/", rendered["path"])

    def test_compact_revenue_typo_is_understood_in_chart_request(self):
        question = "fqis moi un graphe pour le chiffredaffaires"

        self.assertEqual(_canonical_metric(question), "revenue")
        self.assertIsNotNone(parse_chart_request(question))

    def test_chart_preflight_does_not_swallow_relationship_analysis(self):
        result = _fast_chart_preflight(
            "Analyse comment le SaaS influence les revenus et fais un graphique en barres",
            [],
        )
        self.assertIsNone(result)


    def test_multihop_chart_is_not_replaced_by_history(self):
        result = {
            "series": {"labels": ["2021", "2022"], "values": [796.7, 1007.0]},
            "workflow": {"type": "multi_hop"},
            "tools": [{"name": "chart_tool", "args": {"title": "Chiffre d'affaires (MAD)"}}],
        }
        tools = _collect_current_turn_tools([], result)

        self.assertEqual(tools[0]["name"], "chart_tool")
        self.assertFalse(_can_recover_chart_from_history(result, chart_generated=True))
        self.assertFalse(_can_recover_chart_from_history(result, chart_generated=False))

    def test_remote_only_rejects_local_ollama(self):
        with patch.dict(os.environ, {
            "OLLAMA_BASE_URL": "http://localhost:11434",
            "OLLAMA_REMOTE_ONLY": "True",
        }, clear=False):
            with self.assertRaisesRegex(RuntimeError, "interdit Ollama local"):
                get_ollama_base_url()

    def test_remote_only_accepts_tailscale_ollama(self):
        with patch.dict(os.environ, {
            "OLLAMA_BASE_URL": "http://100.104.223.6:11434/",
            "OLLAMA_REMOTE_ONLY": "True",
        }, clear=False):
            self.assertEqual(get_ollama_base_url(), "http://100.104.223.6:11434")

    @patch("documents.services.agent.multi_hop_workflow._latest_metric_years", return_value=[2021, 2022])
    @patch("documents.services.agent.multi_hop_workflow._chat")
    def test_plan_rejects_metric_not_grounded_in_question(self, mocked_chat, _mocked_years):
        mocked_chat.return_value = json.dumps({
            "objective": "Relier cybersécurité et continuité",
            "steps": [
                {"id": "doc_1", "kind": "document_search", "query": "Risques cyber et continuité"},
                {"id": "doc_2", "kind": "document_search", "query": "Sécurité et confiance client"},
                {"id": "metric_1", "kind": "financial_series", "metric": "revenue"},
            ],
        })
        plan = build_multihop_plan(
            "Quels liens existent entre les risques cyber, la continuité et la confiance client ?"
        )
        self.assertEqual([step["kind"] for step in plan["steps"]], ["document_search", "document_search"])

    @patch("documents.services.agent.multi_hop_workflow.t.kpi_lookup")
    def test_sign_crossing_does_not_produce_growth_or_cagr(self, mocked_lookup):
        mocked_lookup.return_value = [
            {"year": 2022, "value": -88_300_000, "source": "Rapport 2022", "page": 1},
            {"year": 2025, "value": 156_000_000, "source": "Rapport 2025", "page": 2},
        ]
        result = _execute_financial({
            "id": "metric_1", "kind": "financial_series",
            "metric": "net_debt", "years": [2022, 2025],
        })
        evidence = " ".join(result["evidence"])
        self.assertIn("Variation absolue calculée", evidence)
        self.assertIn("CAGR non calculés", evidence)
        self.assertNotIn("Variation calculée de", evidence)

    @patch("documents.services.agent.multi_hop_workflow.t.chart_tool", return_value={"path": "/api/chart-image/test.png"})
    def test_chart_is_rendered_after_financial_hop(self, mocked_chart):
        result = _apply_chart(
            "Analyse l'impact sur le chiffre d'affaires avec un graphique en barres rouge bleu vert",
            "Analyse sourcée",
            [self._financial_result()],
            {"chart_type": "bar", "colors": ["rouge", "bleu", "vert"], "color": "rouge"},
        )
        self.assertIn("![Graphique](/api/chart-image/test.png)", result["answer"])
        self.assertEqual(result["tool"]["name"], "chart_tool")
        self.assertFalse(result["chart_choice_needed"])
        mocked_chart.assert_called_once()

    def test_missing_chart_choices_expose_series_for_picker(self):
        result = _apply_chart(
            "Analyse l'impact sur le chiffre d'affaires et fais un graphique",
            "Analyse sourcée",
            [self._financial_result()],
            {"chart_type": None, "colors": [], "color": None},
        )
        self.assertTrue(result["chart_choice_needed"])
        self.assertEqual(result["series"]["labels"], ["2022", "2023", "2024"])
        self.assertIn("| 2024 | 1.4 M MAD |", result["answer"])

    @patch("documents.services.agent.multi_hop_workflow.t.financial_series_tool")
    def test_financial_hop_uses_db_then_retrieval_contract(self, mocked_series):
        mocked_series.return_value = [{
            "year": 2007, "value": 37_571_593, "source": "Rapport Annuel 2007",
            "document_id": 50, "page": 27, "quote": "Bénéfice net", "verified": True,
        }]

        result = _execute_financial({
            "id": "metric_1", "kind": "financial_series",
            "metric": "net_income", "years": [2007],
        })

        mocked_series.assert_called_once_with("résultat net consolidé", [2007])
        self.assertEqual(result["series"][0]["value"], 37_571_593)

    @patch("documents.services.agent.multi_hop_workflow._synthesize", return_value="Réponse fusionnée")
    @patch("documents.services.agent.multi_hop_workflow.build_multihop_plan")
    def test_independent_hops_execute_concurrently(self, mocked_plan, _mocked_synthesis):
        mocked_plan.return_value = {
            "objective": "test",
            "steps": [
                {"id": f"doc_{index}", "kind": "document_search", "query": f"query {index}", "years": []}
                for index in range(3)
            ],
        }
        lock = threading.Lock()
        active = 0
        max_active = 0

        def fake_execute(step):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return {
                "step": step, "evidence": [step["query"]], "sources": [],
                "tool": {"name": "retriever_tool", "args": {}}, "elapsed": 0.05,
            }

        with patch("documents.services.agent.multi_hop_workflow._execute_step", side_effect=fake_execute):
            result = run_multihop_workflow("question complexe")

        self.assertGreater(max_active, 1)
        self.assertEqual(result["answer"], "Réponse fusionnée")
        self.assertEqual(result["workflow"]["type"], "multi_hop")


class QueryIntelligenceTests(SimpleTestCase):
    def test_financial_typo_and_chart_typo_are_corrected(self):
        result = analyze_query("fais un grapfe du chifre dafaire en 2024")

        self.assertEqual(
            result["corrected_query"],
            "fais un graphe du chiffre d'affaires en 2024",
        )
        self.assertEqual(result["metrics"], ["revenue"])
        self.assertEqual(result["intent"], "chart_generation")
        self.assertFalse(result["requires_clarification"])

    def test_valid_financial_qualifier_is_not_fuzzy_corrected(self):
        result = analyze_query("Donne la marge nette 2024")

        self.assertEqual(result["corrected_query"], "Donne la marge nette 2024")
        self.assertEqual(result["metrics"], ["net_margin"])
        self.assertEqual(result["corrections"], [])

    def test_valid_feminine_financial_adjective_is_not_fuzzy_corrected(self):
        result = analyze_query(
            "Compare les performances financières entre 2021 et 2025."
        )

        self.assertIn("performances financières", result["corrected_query"])
        self.assertEqual(result["corrections"], [])
        self.assertEqual(
            result["metrics"],
            ["revenue", "net_income", "operating_margin", "roe"],
        )

    def test_misspelled_net_margin_is_corrected_without_clarification(self):
        result = analyze_query("Donne la marge nete 2024")

        self.assertEqual(result["corrected_query"], "Donne la marge nette 2024")
        self.assertEqual(result["metrics"], ["net_margin"])
        self.assertFalse(result["requires_clarification"])

    def test_ambiguous_profitability_requests_clarification(self):
        result = analyze_query("Analyse la rentablité en 2024")

        self.assertEqual(result["corrected_query"], "Analyse la rentabilité en 2024")
        self.assertTrue(result["requires_clarification"])
        self.assertIn("ROE", result["clarification_message"])
        self.assertEqual(result["confidence"], 0.5)
        self.assertEqual(result["intent"], "clarification_required")
        self.assertEqual(result["recommended_workflow"], "clarification")

    def test_domain_entities_are_extracted_without_changing_protected_names(self):
        result = analyze_query("Analyse PowerCARD et HPS en Afrique")

        self.assertEqual(result["entities"]["companies"], ["HPS"])
        self.assertEqual(result["entities"]["products"], ["PowerCARD"])
        self.assertEqual(result["entities"]["regions"], ["Afrique"])
        self.assertEqual(result["recommended_workflow"], "document_agent")
        self.assertEqual(result["corrections"], [])

    def test_clarification_choice_inherits_previous_year(self):
        history = [
            {"role": "user", "content": "Analyse la rentabilité en 2024"},
            {
                "role": "assistant",
                "content": "J'ai besoin d'une précision. Par rentabilité, souhaitez-vous dire ROE, ROA ou marge nette ?",
            },
        ]

        resolved = _resolve_contextual_followup("marge nette", history)

        self.assertEqual(resolved, "Donne marge nette en 2024.")

    def test_altman_explanation_stays_on_deterministic_valuation_route(self):
        result = analyze_query(
            "Le score Altman Z est-il disponible ? Explique les composants manquants."
        )

        self.assertEqual(result["intent"], "valuation_analysis")
        self.assertEqual(result["recommended_workflow"], "valuation_workflow")
        self.assertFalse(should_use_multihop(result["normalized_query"]))

    def test_powercard_research_margin_relation_is_multihop(self):
        question = (
            "Analyse les liens documentés entre PowerCARD, la R&D et la marge "
            "opérationnelle entre 2021 et 2025."
        )
        result = analyze_query(question)

        self.assertEqual(result["recommended_workflow"], "stategraph_multi_hop")
        self.assertTrue(result["requirements"]["requires_documentary_data"])
        self.assertTrue(should_use_multihop(question))


class QueryIntelligenceAPITests(TestCase):
    @patch("documents.views.analyze_query", side_effect=RuntimeError("boom"))
    def test_unhandled_preflight_error_is_returned_as_json(self, _mocked_analysis):
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "Analyse HPS", "agent": "multi"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response["Content-Type"], "application/json")
        self.assertEqual(response.json()["error"], "Erreur interne (RuntimeError).")

    @patch("documents.views._fast_chart_preflight")
    def test_revenue_chart_request_reaches_fast_chart_route(self, mocked_chart):
        mocked_chart.return_value = {
            "answer": "Série 2020-2025 prête pour le graphique.",
            "tool": {"name": "chart_tool", "args": {}},
            "series": {
                "labels": ["2020", "2021", "2022", "2023", "2024", "2025"],
                "values": [674.1, 796.7, 1007.0, 1191.5, 1204.3, 1476.3],
            },
            "chart_choice_needed": False,
        }

        response = self.client.post(
            "/api/ask",
            data=json.dumps({
                "question": "donne moi les chiffres d affaire de 2020 a 2025 et fais moi un graphe",
                "agent": "multi",
            }),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["tools"][0]["name"], "chart_tool")
        self.assertFalse(response.json()["chart_choice_needed"])

    def test_ambiguity_stops_before_tools_and_llm(self):
        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "Analyse la rentablité en 2024", "agent": "multi"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["requires_clarification"])
        self.assertEqual(payload["tools"], [])
        self.assertEqual(payload["query_intelligence"]["corrected_query"], "Analyse la rentabilité en 2024")
        interaction = AgentInteraction.objects.get()
        self.assertEqual(interaction.model_name, "query_intelligence")
        self.assertEqual(interaction.question, "Analyse la rentablité en 2024")

    @patch("documents.views._fast_chart_preflight")
    def test_corrected_query_is_sent_to_workflow(self, mocked_chart):
        mocked_chart.return_value = {
            "answer": "Données prêtes",
            "tool": {"name": "financial_series_tool", "args": {}},
            "series": {"labels": ["2024"], "values": [1.0]},
            "chart_choice_needed": True,
        }

        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "fais un grapfe du chifre dafaire en 2024", "agent": "multi"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        normalized_question = mocked_chart.call_args.args[0]
        self.assertEqual(normalized_question, "fais un graphe du chiffre d'affaires en 2024")
        payload = response.json()
        self.assertEqual(payload["query_intelligence"]["metrics"], ["revenue"])
        self.assertEqual(AgentInteraction.objects.get().question, "fais un grapfe du chifre dafaire en 2024")

    @patch("documents.views._fast_chart_preflight", return_value=None)
    @patch("documents.views._get_agent")
    def test_recommended_document_workflow_controls_agent_selection(
        self, mocked_get_agent, _mocked_chart
    ):
        mocked_get_agent.return_value.invoke.return_value = {
            "messages": [AIMessage(content="Analyse documentaire")]
        }

        response = self.client.post(
            "/api/ask",
            data=json.dumps({"question": "Analyse PowerCARD en Afrique", "agent": "multi"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        mocked_get_agent.assert_called_once_with("document")
        self.assertEqual(
            response.json()["query_intelligence"]["recommended_workflow"],
            "document_agent",
        )


class LLMGatewayTests(SimpleTestCase):
    @patch("documents.services.agent.llm_gateway._openai_chat")
    def test_openai_is_selected_and_returns_usage(self, mocked_openai):
        mocked_openai.return_value = LLMCall(
            content="Réponse GPT",
            provider="openai",
            model="gpt-4o-mini",
            purpose="synthesis",
            elapsed_seconds=0.2,
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        )

        result = chat(
            [{"role": "user", "content": "Analyse"}],
            purpose="synthesis",
            max_tokens=500,
            provider="openai",
        )

        self.assertEqual(result.content, "Réponse GPT")
        self.assertEqual(result.total_tokens, 120)
        mocked_openai.assert_called_once()

    @patch("documents.services.agent.llm_gateway._ollama_chat")
    @patch(
        "documents.services.agent.llm_gateway._openai_chat",
        side_effect=RuntimeError("proxy indisponible"),
    )
    def test_openai_failure_falls_back_to_ollama(self, _mocked_openai, mocked_ollama):
        mocked_ollama.return_value = LLMCall(
            content="Réponse Qwen",
            provider="ollama",
            model="qwen3.5:9b",
            purpose="planner",
            elapsed_seconds=0.3,
        )

        with patch.dict(os.environ, {"OPENAI_FALLBACK_TO_OLLAMA": "True"}):
            result = chat(
                [{"role": "user", "content": "Planifie"}],
                purpose="planner",
                max_tokens=200,
                json_mode=True,
                provider="openai",
            )

        self.assertEqual(result.provider, "ollama")
        self.assertEqual(result.fallback_from, "openai")
        mocked_ollama.assert_called_once()


class EvidenceBuilderTests(SimpleTestCase):
    @staticmethod
    def _result(*series, metric="net_income", years=None):
        return {
            "step": {
                "id": "metric_1",
                "kind": "financial_series",
                "metric": metric,
                "years": years or sorted({item["year"] for item in series}),
            },
            "series": list(series),
            "evidence": [],
            "sources": [],
        }

    @staticmethod
    def _item(value, *, document_id, source, document_type="annual_report", scope="consolidated"):
        return {
            "year": 2024,
            "value": value,
            "unit": "MAD",
            "currency": "MAD",
            "scope": scope,
            "source": source,
            "document_id": document_id,
            "document_type": document_type,
            "publication_year": 2024,
            "page": 70,
            "quote": f"Résultat net {value}",
            "verified": True,
        }

    def test_equivalent_values_are_one_corroborated_fact(self):
        result = self._result(
            self._item(75_300_000, document_id=1, source="Rapport Annuel 2024"),
            self._item(
                75_310_000,
                document_id=2,
                source="Présentation Résultats 2024",
                document_type="earnings_presentation",
            ),
        )

        pack = build_evidence_pack([result])

        self.assertEqual(len(pack["facts"]), 1)
        self.assertEqual(pack["facts"][0]["status"], "corroborated")
        self.assertEqual(len(pack["facts"][0]["sources"]), 2)
        self.assertEqual(pack["conflicts"], [])

    def test_different_scopes_remain_two_non_conflicting_facts(self):
        result = self._result(
            self._item(75_300_000, document_id=1, source="Rapport Annuel 2024", scope="consolidated"),
            self._item(71_800_000, document_id=2, source="Rapport Annuel 2024", scope="parent"),
        )

        pack = build_evidence_pack([result])

        self.assertEqual(len(pack["facts"]), 2)
        self.assertEqual({fact["scope"] for fact in pack["facts"]}, {"consolidated", "parent"})
        self.assertTrue(all(fact["usable"] for fact in pack["facts"]))
        self.assertEqual(pack["conflicts"], [])

    def test_same_scope_same_authority_conflict_requires_review(self):
        result = self._result(
            self._item(75_300_000, document_id=1, source="Rapport Annuel FR 2024"),
            self._item(74_100_000, document_id=2, source="Rapport Annuel EN 2024"),
        )

        pack = build_evidence_pack([result])

        self.assertEqual(len(pack["conflicts"]), 1)
        self.assertEqual(pack["conflicts"][0]["resolution"], "manual_review_required")
        self.assertIsNone(pack["conflicts"][0]["selected_fact_id"])
        self.assertTrue(all(not fact["usable"] for fact in pack["facts"]))
        self.assertEqual(pack["calculations"], [])

    def test_higher_priority_source_resolves_conflict_but_preserves_both_values(self):
        result = self._result(
            self._item(75_300_000, document_id=1, source="Rapport Annuel 2024"),
            self._item(
                74_100_000,
                document_id=2,
                source="Présentation Résultats 2024",
                document_type="earnings_presentation",
            ),
        )

        pack = build_evidence_pack([result])

        self.assertEqual(len(pack["facts"]), 2)
        self.assertEqual(sum(fact["usable"] for fact in pack["facts"]), 1)
        selected = next(fact for fact in pack["facts"] if fact["usable"])
        self.assertEqual(selected["value"], 75_300_000)
        self.assertEqual(pack["conflicts"][0]["resolution"], "source_priority")
        self.assertEqual(pack["coverage"], 1.0)

    def test_missing_requested_year_is_reported(self):
        result = self._result(
            self._item(75_300_000, document_id=1, source="Rapport Annuel 2024"),
            years=[2023, 2024],
        )

        pack = build_evidence_pack([result])

        self.assertEqual(
            pack["missing_information"],
            [{"subject": "net_income", "fiscal_year": 2023}],
        )
        self.assertEqual(pack["coverage"], 0.5)

    def test_unvalidated_retrieval_reference_is_preserved_as_candidate(self):
        result = self._result(years=[2021])
        result["candidate_sources"] = [{
            "year": 2021,
            "publication_year": 2022,
            "source": "Rapport Annuel 2022",
            "document_id": 22,
            "page": 35,
            "text": "Passage financier proche, sans valeur validée.",
            "rank": 1,
            "evidence_status": "candidate",
            "candidate_for": "net_income",
            "candidate_year": 2021,
        }]

        pack = build_evidence_pack([result])
        sources = response_sources(pack)

        self.assertEqual(pack["coverage"], 0.0)
        self.assertEqual(pack["statistics"]["candidate_source_count"], 1)
        self.assertEqual(sources[0]["evidence_status"], "candidate")
        self.assertFalse(sources[0]["used_in_answer"])

    def test_market_snapshot_is_preserved_as_external_evidence(self):
        result = {
            "step": {"id": "market_1", "kind": "market_snapshot"},
            "data": {
                "price": 610.04,
                "currency": "MAD",
                "provider": "stockanalysis.com",
                "retrieved_at": "2026-08-10T10:00:00Z",
            },
            "evidence": [],
            "sources": [],
        }

        pack = build_evidence_pack([result])

        self.assertEqual(len(pack["external_evidence"]), 1)
        self.assertEqual(pack["external_evidence"][0]["data"]["price"], 610.04)
        self.assertEqual(pack["statistics"]["external_evidence_count"], 1)


class EvidenceVerifierTests(SimpleTestCase):
    @staticmethod
    def _financial_plan(years=(2023, 2024)):
        return {
            "objective": "Analyser le résultat net",
            "steps": [{
                "id": "financial_net_income",
                "kind": "financial_series",
                "metric": "net_income",
                "years": list(years),
            }],
        }

    @staticmethod
    def _financial_result(years=(2023, 2024)):
        series = [{
            "year": year,
            "value": 75_300_000 + (year - 2023) * 1_000_000,
            "scope": "consolidated",
            "source": f"Rapport Annuel {year}",
            "document_id": year,
            "page": 70,
            "quote": f"Résultat net {year}",
            "verified": True,
        } for year in years]
        return {
            "step": {
                "id": "financial_net_income",
                "kind": "financial_series",
                "metric": "net_income",
                "years": [2023, 2024],
            },
            "series": series,
            "evidence": [],
            "sources": [],
        }

    def test_complete_pack_is_ready_for_synthesis(self):
        plan = self._financial_plan()
        results = [self._financial_result()]
        decision = verify_evidence(plan, build_evidence_pack(results), results)

        self.assertEqual(decision["status"], "complete")
        self.assertTrue(decision["ready_for_synthesis"])
        self.assertEqual(decision["coverage"], 1.0)
        self.assertEqual(decision["targeted_steps"], [])

    def test_missing_year_creates_one_targeted_financial_retry(self):
        plan = self._financial_plan()
        results = [self._financial_result(years=(2024,))]
        decision = verify_evidence(plan, build_evidence_pack(results), results)

        self.assertEqual(decision["status"], "retry")
        self.assertEqual(decision["coverage"], 0.5)
        self.assertEqual(decision["targeted_steps"], [{
            "id": "verify_financial_1_net_income",
            "kind": "financial_series",
            "metric": "net_income",
            "years": [2023],
        }])

    def test_candidate_source_does_not_satisfy_financial_requirement(self):
        plan = self._financial_plan(years=(2021,))
        result = self._financial_result(years=())
        result["step"]["years"] = [2021]
        result["candidate_sources"] = [{
            "year": 2021,
            "source": "Rapport Annuel 2021",
            "document_id": 21,
            "page": 30,
            "text": "Résultats financiers 2021",
            "rank": 1,
            "evidence_status": "candidate",
        }]
        results = [result]

        decision = verify_evidence(plan, build_evidence_pack(results), results)

        self.assertEqual(decision["status"], "retry")
        self.assertEqual(decision["coverage"], 0.0)

    def test_retry_budget_exhaustion_returns_insufficient(self):
        plan = self._financial_plan()
        results = [self._financial_result(years=(2024,))]
        decision = verify_evidence(
            plan,
            build_evidence_pack(results),
            results,
            retry_count=2,
        )

        self.assertEqual(decision["status"], "insufficient")
        self.assertFalse(decision["ready_for_synthesis"])

    def test_kpi_without_page_and_quote_is_not_usable(self):
        plan = self._financial_plan(years=(2024,))
        result = self._financial_result(years=(2024,))
        result["step"]["years"] = [2024]
        result["series"][0]["page"] = None
        result["series"][0]["quote"] = ""
        results = [result]
        decision = verify_evidence(plan, build_evidence_pack(results), results)

        self.assertEqual(decision["status"], "retry")
        self.assertEqual(len(decision["invalid_sources"]), 1)
        self.assertEqual(
            decision["missing_requirements"]["financial"],
            [{"subject": "net_income", "fiscal_year": 2024}],
        )

    def test_unresolved_same_scope_conflict_is_reported(self):
        plan = self._financial_plan(years=(2024,))
        result = self._financial_result(years=(2024,))
        result["step"]["years"] = [2024]
        second = dict(result["series"][0])
        second.update({
            "value": 71_800_000,
            "document_id": 999,
            "source": "Rapport Annuel EN 2024",
        })
        result["series"].append(second)
        results = [result]
        decision = verify_evidence(plan, build_evidence_pack(results), results)

        self.assertEqual(decision["status"], "retry")
        self.assertEqual(len(decision["unresolved_conflicts"]), 1)

    def test_market_requires_provider_date_and_value(self):
        plan = {
            "objective": "Analyser le marché",
            "steps": [{"id": "market_1", "kind": "market_snapshot"}],
        }
        results = [{
            "step": {"id": "market_1", "kind": "market_snapshot"},
            "data": {"price": 610.04},
            "evidence": [],
            "sources": [],
        }]
        decision = verify_evidence(plan, build_evidence_pack(results), results)

        self.assertEqual(decision["status"], "retry")
        self.assertEqual(decision["missing_requirements"]["external"], ["market_data"])
        self.assertEqual(decision["targeted_steps"][0]["kind"], "market_snapshot")

    def test_successful_document_retry_satisfies_original_step(self):
        plan = {
            "objective": "Analyser PowerCARD",
            "steps": [{
                "id": "document_1",
                "kind": "document_search",
                "query": "PowerCARD stratégie HPS",
                "years": [2024],
            }],
        }
        failed = {
            "step": plan["steps"][0],
            "evidence": [],
            "sources": [],
        }
        successful = {
            "step": {
                **plan["steps"][0],
                "id": "verify_document_1_1",
            },
            "evidence": ["PowerCARD contribue à la stratégie produit."],
            "sources": [{
                "document_id": 24,
                "page": 42,
                "source": "Rapport Annuel 2024",
                "quote": "PowerCARD contribue à la stratégie produit.",
            }],
        }
        results = [failed, successful]
        decision = verify_evidence(plan, build_evidence_pack(results), results, retry_count=1)

        self.assertEqual(decision["status"], "complete")
        self.assertEqual(decision["coverage"], 1.0)
        self.assertEqual(decision["missing_requirements"]["documentary"], [])


class ComparativeAnalysisEngineTests(SimpleTestCase):
    @staticmethod
    def _pack(values, *, qualitative=None):
        return {
            "facts": [
                {
                    "subject": "revenue",
                    "fiscal_year": year,
                    "value": value,
                    "usable": True,
                    "sources": [{
                        "document_id": year,
                        "document": f"Rapport Annuel {year}",
                        "page": 30,
                        "quote": f"Chiffre d'affaires {year}",
                        "verified": True,
                    }],
                }
                for year, value in values
            ],
            "qualitative_evidence": qualitative or [],
        }

    def test_builds_trend_variances_cagr_and_chart_data(self):
        analysis = build_comparative_analysis(
            "Compare et analyse le chiffre d'affaires entre 2021 et 2024",
            self._pack([
                (2021, 100_000_000),
                (2022, 120_000_000),
                (2023, 108_000_000),
                (2024, 140_000_000),
            ]),
        )

        metric = analysis["metrics"][0]
        self.assertEqual(analysis["comparison_type"], "multi_period")
        self.assertEqual(metric["trend"]["direction"], "volatile")
        self.assertEqual(metric["trend"]["turning_points"], [2022, 2023])
        self.assertEqual(metric["trend"]["high"]["year"], 2024)
        self.assertEqual(metric["trend"]["low"]["year"], 2021)
        self.assertEqual(metric["trend"]["cagr"]["periods"], 3)
        self.assertEqual(
            analysis["chart_data"][0]["labels"],
            ["2021", "2022", "2023", "2024"],
        )
        self.assertEqual(len(metric["significant_variances"]), 3)

    def test_documented_driver_is_linked_and_avoids_retrieval(self):
        qualitative = [{
            "subject": "Chiffre d'affaires HPS variation 2023 2024",
            "text": (
                "En 2024, la progression du chiffre d'affaires s'explique "
                "principalement par le développement international."
            ),
            "sources": [{
                "document_id": 24,
                "document": "Rapport Annuel 2024",
                "page": 15,
                "quote": "La progression s'explique principalement...",
            }],
        }]
        analysis = build_comparative_analysis(
            "Analyse l'évolution du chiffre d'affaires entre 2023 et 2024",
            self._pack([(2023, 100), (2024, 130)], qualitative=qualitative),
        )

        variance = analysis["metrics"][0]["significant_variances"][0]
        self.assertEqual(len(variance["documented_explanations"]), 1)
        self.assertEqual(analysis["targeted_search_steps"], [])

    def test_targeted_retrieval_is_bounded_and_not_repeated(self):
        values = [(2021, 100), (2022, 150), (2023, 90), (2024, 180)]
        analysis = build_comparative_analysis(
            "Analyse et explique les écarts du chiffre d'affaires de 2021 à 2024",
            self._pack(values),
        )
        after_retry = build_comparative_analysis(
            "Analyse et explique les écarts du chiffre d'affaires de 2021 à 2024",
            self._pack(values),
            search_done=True,
        )

        self.assertEqual(len(analysis["targeted_search_steps"]), 2)
        self.assertTrue(all(
            step["years"] for step in analysis["targeted_search_steps"]
        ))
        self.assertEqual(after_retry["targeted_search_steps"], [])

    def test_budget_actual_is_explicitly_unavailable_without_evidence(self):
        analysis = build_comparative_analysis(
            "Compare le budget au réalisé 2024",
            self._pack([(2024, 120_000_000)]),
        )

        self.assertEqual(analysis["comparison_type"], "budget_vs_actual")
        self.assertEqual(analysis["status"], "not_available")
        self.assertIn("Budget/Forecast", analysis["limitations"][0])

    def test_report_vintage_comparison_uses_unified_pack(self):
        comparison = {
            "newer_document": SimpleNamespace(year=2024),
            "older_document": SimpleNamespace(year=2023),
            "exercise_year": 2023,
            "rows": [{
                "metric": "revenue",
                "label": "Chiffre d'affaires",
                "newer_value": 1_191_500_000,
                "older_value": 1_191_500_000,
                "difference": 0,
                "matches": True,
                "newer_page": 70,
                "older_page": 39,
            }],
            "sources": [{"document_id": 24, "page": 70}],
        }

        pack = build_report_vintage_pack(comparison)

        self.assertEqual(pack["comparison_type"], "report_vintage")
        self.assertEqual(pack["rows"][0]["percentage_difference"], 0)
        self.assertIn("correspondent exactement", pack["answer"])

    def test_router_reserves_stategraph_for_composed_comparisons(self):
        self.assertTrue(should_use_comparative_workflow(
            "Compare le chiffre d'affaires et le résultat net de 2021 à 2025."
        ))
        self.assertTrue(should_use_comparative_workflow(
            "Compare le budget au chiffre d'affaires réalisé en 2024."
        ))
        self.assertTrue(should_use_comparative_workflow(
            "Analyse et explique les écarts du chiffre d'affaires de 2021 à 2025."
        ))
        self.assertFalse(should_use_comparative_workflow(
            "Compare le chiffre d'affaires de 2021 à 2025 avec le CAGR."
        ))

    def test_api_chart_metadata_accepts_comparative_series(self):
        count, labels = _chart_series_metadata([
            {"metric": "revenue", "label": "Chiffre d'affaires (MAD)"},
            {"metric": "net_income", "label": "Résultat net (MAD)"},
        ])

        self.assertEqual(count, 2)
        self.assertEqual(labels, ["Chiffre d'affaires (MAD)", "Résultat net (MAD)"])

    def test_cagr_support_wording_is_not_treated_as_business_causality(self):
        brief = {
            "verified_facts": [],
            "validated_calculations": [{"display_value": "+16,67 %"}],
            "documented_drivers": [],
            "documentary_context": [],
            "candidate_references": [],
        }

        issues = _commentary_grounding_issues(
            "Cette tendance est soutenue par un CAGR de 16,67 %.", brief
        )

        self.assertNotIn("unsupported_causality", issues)
        self.assertNotIn("uncited_causal_claim", issues)

    def test_negative_variation_may_be_written_as_decline_magnitude(self):
        brief = {
            "verified_facts": [],
            "validated_calculations": [{"display_value": "-24,65 %"}],
            "documented_drivers": [],
            "documentary_context": [],
            "candidate_references": [],
        }

        decline_issues = _commentary_grounding_issues(
            "Le résultat net enregistre une baisse de 24,65 %.", brief
        )
        increase_issues = _commentary_grounding_issues(
            "Le résultat net enregistre une hausse de 24,65 %.", brief
        )

        self.assertNotIn("unsupported_number", decline_issues)
        self.assertIn("unsupported_number", increase_issues)

    def test_annual_variations_can_support_a_calculated_trend(self):
        brief = {
            "verified_facts": [],
            "validated_calculations": [{"display_value": "+26,40 %"}],
            "documented_drivers": [],
            "documentary_context": [],
            "candidate_references": [],
        }

        issues = _commentary_grounding_issues(
            "La tendance est soutenue par des variations positives annuelles de 26,40 %.",
            brief,
        )

        self.assertNotIn("unsupported_causality", issues)
        self.assertNotIn("uncited_causal_claim", issues)

    def test_comparative_fallback_is_compact(self):
        brief = {
            "verified_facts": [],
            "validated_calculations": [],
            "documented_drivers": [],
            "documentary_context": [],
            "candidate_references": [],
            "missing_information": {},
            "conflicts": [],
            "comparative_analysis": {
                "metrics": [{
                    "metric": "revenue",
                    "label": "Chiffre d'affaires",
                    "series": [
                        {
                            "year": 2021,
                            "display_value": "796,7 M MAD",
                            "sources": [{"reference": "Rapport Annuel 2021, page 30"}],
                        },
                        {
                            "year": 2022,
                            "display_value": "1 007,0 M MAD",
                            "sources": [{"reference": "Rapport Annuel 2022, page 35"}],
                        },
                        {
                            "year": 2023,
                            "display_value": "1 191,5 M MAD",
                            "sources": [{"reference": "Rapport Annuel 2023, page 39"}],
                        },
                        {
                            "year": 2024,
                            "display_value": "1 204,3 M MAD",
                            "sources": [{"reference": "Rapport Annuel 2024, page 70"}],
                        },
                    ],
                    "trend": {
                        "direction": "croissante",
                        "total_change": {
                            "start_year": 2021,
                            "end_year": 2025,
                            "display_change": "+85,31 %",
                        },
                        "cagr": {"display_value": "+16,67 %"},
                        "high": {"year": 2025, "display_value": "1 476,3 M MAD"},
                        "low": {"year": 2021, "display_value": "796,7 M MAD"},
                    },
                    "significant_variances": [],
                }],
                "missing_explanations": [],
            },
        }

        answer = deterministic_commentary(brief)

        self.assertIn("Synthèse comparative", answer)
        self.assertIn("+85,31 %", answer)
        self.assertNotIn("Performances observées", answer)

    def test_comparative_fallback_keeps_market_evidence(self):
        brief = {
            "verified_facts": [],
            "validated_calculations": [],
            "documented_drivers": [],
            "documentary_context": [],
            "candidate_references": [],
            "missing_information": {},
            "conflicts": [],
            "comparative_analysis": {
                "metrics": [{
                    "metric": "revenue",
                    "label": "Chiffre d'affaires",
                    "trend": {"direction": "croissante", "total_change": {}},
                    "significant_variances": [],
                }],
                "missing_explanations": [],
            },
            "external_evidence": [{
                "data": {
                    "display_values": {"market_cap": "4,76 Md MAD", "price": "643,03 MAD"},
                    "source": "stockanalysis.com",
                    "scraped_at": "2026-08-13T07:33:15+00:00",
                },
            }],
        }

        answer = deterministic_commentary(brief)

        self.assertIn("4,76 Md MAD", answer)
        self.assertIn("stockanalysis.com", answer)

    def test_external_evidence_requires_provenance_in_commentary(self):
        brief = {
            "verified_facts": [],
            "validated_calculations": [],
            "documented_drivers": [],
            "documentary_context": [],
            "candidate_references": [],
            "external_evidence": [{
                "data": {
                    "source": "stockanalysis.com",
                    "source_url": "https://stockanalysis.com/quote/cbse/HPS/",
                    "scraped_at": "2026-08-13T07:33:15+00:00",
                    "market_cap": 4_760_000_000,
                },
            }],
        }

        issues = _commentary_grounding_issues(
            "La capitalisation est de 4 760 000 000 MAD.", brief
        )

        self.assertIn("missing_external_source", issues)
        self.assertIn("missing_external_url", issues)
        self.assertIn("missing_external_timestamp", issues)

    def test_documented_driver_claim_requires_reference(self):
        brief = {
            "verified_facts": [],
            "validated_calculations": [],
            "documented_drivers": [{
                "statement": "La hausse est attribuée à l'intégration.",
                "sources": [{"reference": "Rapport Annuel 2025, page 53"}],
            }],
            "documentary_context": [],
            "candidate_references": [],
            "external_evidence": [],
        }

        issues = _commentary_grounding_issues(
            "Les facteurs de la hausse sont documentés.", brief
        )

        self.assertIn("uncited_documented_claim", issues)

    def test_commentary_brief_deduplicates_comparative_drivers(self):
        explanation = {
            "statement": "La hausse est attribuée à l'intégration.",
            "sources": [{"reference": "Rapport Annuel 2025, page 53"}],
        }
        comparative = {
            "metrics": [{
                "metric": "revenue",
                "significant_variances": [
                    {"documented_explanations": [explanation]},
                    {"documented_explanations": [explanation]},
                ],
            }],
        }

        brief = build_commentary_brief("Analyse", {}, {}, comparative)

        self.assertEqual(len(brief["documented_drivers"]), 1)


class ExecutiveSummaryEngineTests(SimpleTestCase):
    def _commentary(self):
        return {
            "answer": (
                "Analyse financière validée. La période présente des trajectoires "
                "contrastées selon les indicateurs."
            ),
            "brief": {
                "verified_facts": [],
                "validated_calculations": [],
                "comparative_analysis": {
                    "status": "complete",
                    "periods": [2023, 2024],
                    "metrics": [{
                        "metric": "revenue",
                        "label": "Chiffre d'affaires",
                        "trend": {"direction": "croissante"},
                        "significant_variances": [],
                    }],
                    "limitations": [],
                },
                "documented_drivers": [],
                "documentary_context": [],
                "external_evidence": [],
                "conflicts": [],
                "missing_information": {
                    "financial": [], "documentary": [], "external": [],
                },
                "verification": {
                    "status": "complete", "coverage": 1.0, "confidence": 0.95,
                },
            },
        }

    def test_activation_is_explicit_and_does_not_slow_ordinary_questions(self):
        self.assertTrue(should_generate_executive_summary(
            "Prépare une synthèse exécutive pour le comité de direction."
        ))
        self.assertFalse(should_generate_executive_summary(
            "Analyse le chiffre d'affaires entre 2023 et 2024."
        ))
        self.assertEqual(
            _route_after_financial_commentary({"question": "Analyse le chiffre d'affaires"}),
            "chart",
        )
        self.assertEqual(
            _route_after_financial_commentary({
                "question": "Prépare un executive summary pour le comité de direction"
            }),
            "executive_summary",
        )

    def test_brief_uses_only_validated_upstream_outputs(self):
        brief = build_executive_summary_brief(
            "Synthèse exécutive",
            self._commentary(),
            {"status": "complete", "coverage": 1.0, "confidence": 0.95},
        )

        self.assertEqual(brief["verification"]["status"], "complete")
        self.assertEqual(brief["key_metrics"][0]["metric"], "revenue")
        self.assertIn("Analyse financière validée", brief["validated_commentary"])
        self.assertNotIn("retrieval", brief)

    @patch("documents.services.agent.executive_summary.chat")
    def test_grounded_llm_summary_is_retained(self, mocked_chat):
        commentary = self._commentary()
        commentary["brief"]["documented_drivers"] = [{
            "domain": "strategy",
            "subject": "growth",
            "statement": "La progression s'explique par le développement international.",
            "sources": [],
        }]
        mocked_chat.return_value = LLMCall(
            content=(
                "**Synthèse exécutive**\n\nLa période présente des trajectoires contrastées.\n\n"
                "**Messages clés**\n\n- La dynamique diffère selon les indicateurs.\n\n"
                "**Points d'attention**\n\nAucune limite supplémentaire n'est signalée.\n\n"
                "**Conclusion décisionnelle**\n\nLa lecture reste consolidée."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="executive_summary",
            elapsed_seconds=0.2,
        )

        result = generate_executive_summary(
            "Prépare une synthèse exécutive",
            commentary,
        )

        self.assertEqual(result["mode"], "llm_grounded")
        self.assertIn("Synthèse exécutive", result["answer"])

    @patch("documents.services.agent.executive_summary.chat")
    def test_unsupported_number_triggers_deterministic_fallback(self, mocked_chat):
        commentary = self._commentary()
        commentary["brief"]["documented_drivers"] = [{
            "domain": "strategy",
            "subject": "growth",
            "statement": "La progression s'explique par le développement international.",
            "sources": [],
        }]
        mocked_chat.return_value = LLMCall(
            content="**Synthèse exécutive**\n\nLa performance progresse de 999 %.",
            provider="openai",
            model="gpt-4o-mini",
            purpose="executive_summary",
            elapsed_seconds=0.2,
        )

        result = generate_executive_summary(
            "Prépare une synthèse exécutive",
            commentary,
        )

        self.assertEqual(result["mode"], "deterministic_guard_fallback")
        self.assertIn("unsupported_number", result["guard_issues"])
        self.assertNotIn("999", result["answer"])

    @patch("documents.services.agent.executive_summary.chat")
    def test_numeric_only_summary_skips_second_llm_call(self, mocked_chat):
        result = generate_executive_summary(
            "Prépare une synthèse exécutive",
            self._commentary(),
        )

        mocked_chat.assert_not_called()
        self.assertEqual(result["mode"], "deterministic_numeric_summary")
        self.assertIn("Messages clés", result["answer"])

    def test_verified_evidence_pack_context_is_available_to_summary(self):
        brief = build_executive_summary_brief(
            "Synthèse exécutive des risques",
            self._commentary(),
            evidence_pack={
                "qualitative_evidence": [{
                    "domain": "risk",
                    "subject": "risques HPS",
                    "text": "Le rapport présente un risque de cybersécurité.",
                    "status": "extracted",
                    "sources": [{
                        "document_id": 24,
                        "document": "Rapport Annuel 2024",
                        "page": 42,
                        "quote": "Risque de cybersécurité",
                        "evidence_status": "candidate",
                    }],
                }],
            },
        )

        self.assertEqual(brief["documentary_context"][0]["domain"], "risk")
        self.assertEqual(
            brief["documentary_context"][0]["sources"][0]["reference"],
            "Rapport Annuel 2024, page 42",
        )

    @patch("documents.services.agent.executive_summary.chat")
    def test_documentary_context_uses_fast_cited_summary(self, mocked_chat):
        result = generate_executive_summary(
            "Prépare une synthèse exécutive des risques",
            self._commentary(),
            evidence_pack={
                "qualitative_evidence": [{
                    "domain": "risk",
                    "subject": "risques HPS",
                    "text": "Le rapport présente un risque de cybersécurité.",
                    "sources": [{
                        "document": "Rapport Annuel 2024",
                        "page": 42,
                        "quote": "Risque de cybersécurité",
                    }],
                }],
            },
        )

        mocked_chat.assert_not_called()
        self.assertEqual(result["mode"], "deterministic_documentary_summary")
        self.assertIn("Rapport Annuel 2024, page 42", result["answer"])
        self.assertNotIn("[Rapport Annuel", result["answer"])

    @patch("documents.services.agent.executive_summary.chat")
    def test_uncited_risk_and_recommendation_are_rejected(self, mocked_chat):
        commentary = self._commentary()
        commentary["brief"]["documented_drivers"] = [{
            "domain": "risk",
            "subject": "cybersecurity",
            "statement": "Le rapport décrit ce risque.",
            "sources": [],
        }]
        evidence_pack = {
            "qualitative_evidence": [{
                "domain": "risk",
                "subject": "risques HPS",
                "text": "Le rapport présente un risque de cybersécurité.",
                "status": "extracted",
                "sources": [{
                    "document": "Rapport Annuel 2024",
                    "page": 42,
                    "quote": "Risque de cybersécurité",
                }],
            }],
        }
        mocked_chat.return_value = LLMCall(
            content=(
                "**Synthèse exécutive**\n\nLe risque de cybersécurité nécessite "
                "une surveillance continue."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="executive_summary",
            elapsed_seconds=0.2,
        )

        result = generate_executive_summary(
            "Prépare une synthèse exécutive des risques",
            commentary,
            evidence_pack=evidence_pack,
        )

        self.assertEqual(result["mode"], "deterministic_guard_fallback")
        self.assertIn("uncited_qualitative_claim", result["guard_issues"])
        self.assertIn("unsupported_recommendation", result["guard_issues"])


class FinancialReportGeneratorTests(SimpleTestCase):
    def _commentary(self):
        return {
            "answer": (
                "**Commentaire financier vérifié**\n\n"
                "Le chiffre d'affaires suit une tendance croissante."
            ),
            "brief": {
                "verified_facts": [{
                    "subject": "revenue",
                    "label": "Chiffre d'affaires",
                    "fiscal_year": 2024,
                    "display_value": "1 204,3 M MAD",
                    "sources": [{
                        "reference": "Rapport Annuel 2024, page 70",
                        "quote": "Chiffre d'affaires 1 204,3 M MAD",
                    }],
                }],
                "comparative_analysis": {
                    "status": "complete",
                    "periods": [2021, 2022, 2023, 2024],
                    "metrics": [{
                        "metric": "revenue",
                        "label": "Chiffre d'affaires",
                        "series": [
                            {
                                "year": 2021,
                                "display_value": "796,7 M MAD",
                                "sources": [{"reference": "Rapport Annuel 2021, page 30"}],
                            },
                            {
                                "year": 2022,
                                "display_value": "1 007,0 M MAD",
                                "sources": [{"reference": "Rapport Annuel 2022, page 35"}],
                            },
                            {
                                "year": 2023,
                                "display_value": "1 191,5 M MAD",
                                "sources": [{"reference": "Rapport Annuel 2023, page 39"}],
                            },
                            {
                                "year": 2024,
                                "display_value": "1 204,3 M MAD",
                                "sources": [{"reference": "Rapport Annuel 2024, page 70"}],
                            },
                        ],
                        "trend": {
                            "direction": "croissante",
                            "total_change": {"display_change": "+51,2 %"},
                            "cagr": {"display_value": "+14,8 %"},
                            "high": {"year": 2024, "display_value": "1 204,3 M MAD"},
                            "low": {"year": 2021, "display_value": "796,7 M MAD"},
                        },
                    }],
                    "limitations": [],
                },
                "documented_drivers": [],
                "external_evidence": [],
                "conflicts": [],
                "missing_information": {
                    "financial": [], "documentary": [], "external": [],
                },
            },
        }

    def test_report_request_is_explicit(self):
        self.assertTrue(should_generate_financial_report(
            "Prépare un rapport financier complet pour le comité de direction."
        ))
        self.assertTrue(should_generate_financial_report(
            "Génère un rapport PDF avec graphiques et sources."
        ))
        self.assertTrue(should_generate_financial_report("Générer un rapport sur HPS."))
        self.assertTrue(should_generate_financial_report("Fait un rapport détaillé."))
        self.assertTrue(should_generate_financial_report("Faire un rapport."))
        self.assertFalse(should_generate_financial_report(
            "Donne-moi le chiffre d'affaires du rapport 2024."
        ))
        self.assertEqual(
            analyze_query("Prépare un rapport financier complet sur HPS 2021-2024")["intent"],
            "financial_report_generation",
        )

    def test_report_brief_uses_validated_outputs_only(self):
        brief = build_financial_report_brief(
            "Prépare un rapport financier",
            commentary=self._commentary(),
            executive_summary={"answer": "**Synthèse exécutive**\n\nSynthèse validée."},
            comparative_analysis={
                "status": "complete",
                "periods": [2021, 2024],
                "metrics": self._commentary()["brief"]["comparative_analysis"]["metrics"],
            },
            evidence_pack={
                "facts": [{
                    "subject": "revenue",
                    "sources": [{
                        "document": "Rapport Annuel 2024",
                        "page": 70,
                        "quote": "Chiffre d'affaires",
                        "evidence_status": "verified",
                    }],
                }],
            },
        )

        self.assertIn("Synthèse validée", brief["executive_summary"])
        self.assertEqual(brief["references"][0]["reference"], "Rapport Annuel 2024, page 70")
        self.assertNotIn("retrieval", brief)

    def test_report_brief_removes_serialized_conversation_from_objective(self):
        brief = build_financial_report_brief(
            "Contexte conversationnel à conserver : ancien tableau et ancien texte. "
            "Nouvelle demande : Génère un rapport détaillé sur HPS entre 2021 et 2025.",
            commentary=self._commentary(),
        )

        self.assertEqual(
            brief["objective"],
            "Génère un rapport détaillé sur HPS entre 2021 et 2025.",
        )
        self.assertNotIn("ancien tableau", brief["objective"])

    def test_deterministic_report_has_professional_sections(self):
        brief = build_financial_report_brief(
            "Prépare un rapport financier",
            commentary=self._commentary(),
            executive_summary={"answer": "**Synthèse exécutive**\n\nSynthèse validée."},
            comparative_analysis=self._commentary()["brief"]["comparative_analysis"],
            evidence_pack={
                "facts": [{
                    "subject": "revenue",
                    "sources": [{
                        "document": "Rapport Annuel 2024",
                        "page": 70,
                        "quote": "Chiffre d'affaires",
                        "evidence_status": "verified",
                    }],
                }],
            },
        )
        answer = deterministic_financial_report(brief)

        self.assertTrue(answer.startswith("# Analyse du chiffre d'affaires de HPS"))
        self.assertNotIn("## Plan de rapport proposé", answer)
        self.assertIn("## Résumé exécutif", answer)
        self.assertIn("**Série retenue — Chiffre d'affaires :**", answer)
        self.assertIn("| 2024 | 1 204,3 M MAD | Rapport Annuel 2024, page 70 |", answer)
        self.assertIn("## Traçabilité et références documentaires", answer)
        self.assertIn("## Conclusion générale", answer)

    def test_deterministic_report_filters_document_table_of_contents_noise(self):
        brief = {
            "title": "Rapport HPS",
            "objective": "Faire un rapport financier.",
            "report_plan": {
                "sections": [
                    {"id": "executive_summary", "selected": True},
                    {"id": "conclusion", "selected": True},
                ],
                "options": {},
            },
            "executive_summary": (
                "Élément utile.\n"
                "- Mentions obligatoires dans le rapport de gestion | "
                "Pages du rapport financier annuel |--------------------|\n"
                "Conclusion utile."
            ),
        }

        answer = deterministic_financial_report(brief)

        self.assertIn("Élément utile", answer)
        self.assertIn("Conclusion utile", answer)
        self.assertNotIn("Mentions obligatoires", answer)
        self.assertNotIn("--------------------", answer)

    def test_metric_tables_are_generated_for_non_revenue_kpis(self):
        table = _metric_tables_markdown([{
            "metric": "operating_margin",
            "label": "Marge opérationnelle",
            "series": [
                {
                    "year": 2021,
                    "display_value": "17,3 %",
                    "sources": [{"reference": "Rapport Annuel 2021, page 31"}],
                },
                {
                    "year": 2022,
                    "display_value": "15,4 %",
                    "sources": [{"reference": "Rapport Annuel 2022, page 35"}],
                },
                {
                    "year": 2023,
                    "display_value": "16,5 %",
                    "sources": [{"reference": "Rapport Annuel 2023, page 39"}],
                },
                {
                    "year": 2024,
                    "display_value": "12,8 %",
                    "sources": [{"reference": "Rapport Annuel 2024, page 70"}],
                },
            ],
        }])

        self.assertIn("**Série retenue — Marge opérationnelle :**", table)
        self.assertIn("| Année | Marge opérationnelle | Source |", table)
        self.assertIn("| 2024 | 12,8 % | Rapport Annuel 2024, page 70 |", table)

    @patch("documents.services.agent.financial_report_generator.chat")
    def test_complete_llm_report_is_kept(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=(
                "# Rapport financier HPS\n\n## Résumé exécutif\n\n"
                + ("Analyse financière validée et documentée. " * 160)
                + "\n\n## Lecture des indicateurs financiers\n\nAnalyse détaillée."
                + "\n\n## Conclusion générale\n\nConclusion validée."
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="financial_report",
            elapsed_seconds=0.2,
        )

        result = generate_financial_report(
            "Prépare un rapport financier",
            commentary=self._commentary(),
        )

        self.assertEqual(result["mode"], "llm_structured_report")
        self.assertIn("Rapport financier HPS", result["answer"])

    @patch("documents.services.agent.financial_report_generator.chat")
    def test_short_llm_report_uses_detailed_fallback(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content="# Rapport financier HPS\n\n## Résumé exécutif\n\nTrop court.",
            provider="openai",
            model="gpt-4o-mini",
            purpose="financial_report",
            elapsed_seconds=0.2,
        )

        result = generate_financial_report(
            "Prépare un rapport financier",
            commentary=self._commentary(),
        )

        self.assertEqual(result["mode"], "deterministic_completeness_fallback")
        self.assertIn("## Conclusion générale", result["answer"])

    def test_report_planner_supports_ten_professional_requests(self):
        questions = [
            "Prépare un rapport PDF sur le chiffre d'affaires de HPS entre 2021 et 2025.",
            "Génère un rapport sur le résultat net 2021-2025 avec tableau KPI.",
            "Prépare un rapport pour le comité de direction sur les performances 2021-2025.",
            "Crée un rapport détaillé sur la rentabilité de HPS.",
            "Produis un rapport d'audit avec sources et explainability.",
            "Prépare un rapport comparatif sur le chiffre d'affaires et la marge opérationnelle.",
            "Génère un rapport financier avec graphiques sur la dette nette et l'EBITDA.",
            "Rédige un rapport académique sur les performances et les risques.",
            "Prépare une note pour le comité de direction avec synthèse et perspectives.",
            "Crée un rapport complet avec KPI, comparaisons, commentaires et références.",
        ]
        for question in questions:
            with self.subTest(question=question):
                prepared = prepare_financial_report(
                    question,
                    commentary=self._commentary(),
                    comparative_analysis=self._commentary()["brief"]["comparative_analysis"],
                )
                plan = prepared["brief"]["report_plan"]
                self.assertEqual(plan["status"], "awaiting_human_validation")
                self.assertTrue(plan["options"]["human_validation_required"])
                self.assertEqual(plan["options"]["detail_level"], "detaille")
                self.assertNotIn("profile", plan["options"])
                self.assertNotIn("visual_theme", plan["options"])
                self.assertNotIn("appendices", {item["id"] for item in plan["sections"]})
                self.assertGreaterEqual(len(plan["sections"]), 17)
                self.assertTrue(all(item["available"] for item in plan["sections"]))
                configured = normalize_report_configuration(
                    plan,
                    {
                        "sections": [
                            item["id"] for item in plan["sections"]
                            if item["selected"]
                        ],
                        "format": "pdf",
                    },
                )
                prepared["brief"]["report_plan"] = configured
                answer = deterministic_financial_report(prepared["brief"])
                self.assertTrue(answer.startswith("# "))
                self.assertIn("## Conclusion générale", answer)
                self.assertNotIn("## Plan de rapport proposé", answer)

    def test_ready_claim_and_explainability_sections_are_preselected(self):
        plan = build_report_plan(
            "Génère un rapport PDF et vérifie les affirmations du management.",
            title="Rapport HPS",
            key_metrics=[],
            available_sections={"claims": True, "explainability": True},
        )
        selected = {
            section["id"] for section in plan["sections"] if section["selected"]
        }

        self.assertIn("claims", selected)
        self.assertIn("explainability", selected)
        self.assertEqual(plan["options"]["format"], "pdf")

    def test_human_configuration_controls_generated_sections(self):
        prepared = prepare_financial_report(
            "Prépare un rapport financier détaillé",
            commentary=self._commentary(),
            comparative_analysis=self._commentary()["brief"]["comparative_analysis"],
        )
        self.assertEqual(prepared["mode"], "awaiting_human_validation")
        self.assertNotIn("## Analyse comparative", prepared["answer"])
        configured = normalize_report_configuration(
            prepared["brief"]["report_plan"],
            {
                "sections": ["executive_summary", "conclusion"],
                "format": "pdf",
            },
        )
        prepared["brief"]["report_plan"] = configured
        answer = deterministic_financial_report(prepared["brief"])
        self.assertIn("## Résumé exécutif", answer)
        self.assertIn("## Conclusion générale", answer)
        self.assertNotIn("## Analyse comparative", answer)
        self.assertNotIn("## Lecture des indicateurs financiers", answer)

    def test_report_configuration_supports_formats_and_custom_sections(self):
        plan = build_report_plan(
            "Prépare un rapport Word détaillé",
            title="Rapport HPS",
            key_metrics=[],
        )
        configured = normalize_report_configuration(plan, {
            "sections": ["scope", "conclusion"],
            "format": "markdown",
            "custom_sections": [{
                "title": "Priorités 2026",
                "instructions": "Présenter les décisions à surveiller à partir des preuves disponibles.",
            }],
        })

        self.assertEqual(configured["options"]["format"], "markdown")
        self.assertEqual(configured["options"]["detail_level"], "detaille")
        self.assertEqual(configured["sections"][-1]["label"], "Priorités 2026")
        self.assertNotIn("appendices", {item["id"] for item in configured["sections"]})

    @patch("documents.services.agent.state_graph_workflow.prepare_financial_report")
    def test_stategraph_report_node_preserves_report_result(self, mocked_report):
        mocked_report.return_value = {
            "answer": "# Rapport financier HPS",
            "brief": {"title": "Rapport financier HPS"},
            "mode": "awaiting_human_validation",
        }
        state = {
            "question": "Prépare un rapport financier complet",
            "commentary": self._commentary(),
            "executive_summary": {"answer": "Synthèse"},
            "comparative_analysis": {},
            "evidence_pack": {},
            "evidence_verification": {},
            "chart_result": {"answer": "Réponse précédente"},
            "timings": {},
            "llm_calls": [],
        }

        update = _financial_report_node(state)

        self.assertEqual(update["answer"], "# Rapport financier HPS")
        self.assertEqual(update["chart_result"]["answer"], "# Rapport financier HPS")
        mocked_report.assert_called_once()


class ReportHumanValidationApiTests(TestCase):
    @patch("documents.services.agent.financial_report_generator.chat")
    def test_validation_generates_draft_in_same_interaction(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=(
                "# Analyse financière HPS\n\n"
                "## Résumé exécutif\n\nSynthèse validée. "
                + "Les résultats sont présentés à partir des seules preuves "
                "financières disponibles et validées. " * 55
                + "\n\n## Conclusion générale\n\nConclusion validée. "
                + "La lecture finale conserve les limites documentaires "
                "et n'attribue aucune causalité non démontrée. " * 20
            ),
            provider="openai",
            model="gpt-4o-mini",
            purpose="financial_report",
            elapsed_seconds=0.2,
        )
        conversation = Conversation.objects.create(title="Rapport HPS")
        prepared = prepare_financial_report(
            "Prépare un rapport financier pour le comité de direction"
        )
        interaction = AgentInteraction.objects.create(
            conversation=conversation,
            question="Prépare un rapport financier pour le comité de direction",
            model_name="stategraph",
            plan={"workflow": {"financial_report": prepared}},
            final_answer=prepared["answer"],
            sources=[],
            elapsed_seconds=0.1,
        )

        response = self.client.post(
            "/api/reports/generate",
            data=json.dumps({
                "conversation_id": conversation.id,
                "interaction_id": interaction.id,
                "configuration": {
                    "profile": "executive",
                    "sections": ["executive_summary", "conclusion"],
                    "detail_level": "executif",
                    "writing_style": "decisionnel",
                    "format": "pdf",
                    "include_sources": True,
                },
            }),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["report_draft"])
        self.assertEqual(payload["interaction_id"], interaction.id)
        self.assertEqual(conversation.interactions.count(), 1)
        interaction.refresh_from_db()
        self.assertEqual(interaction.model_name, "financial_report_generator")
        self.assertIn("Synthèse validée", interaction.final_answer)
        self.assertEqual(interaction.tool_calls.count(), 1)
        report_plan = interaction.plan["report_configuration"]
        self.assertEqual(report_plan["status"], "human_validated")
        selected = {
            item["id"] for item in report_plan["sections"] if item["selected"]
        }
        self.assertEqual(selected, {"executive_summary", "conclusion"})

    def test_validation_rejects_silent_chart_omission_when_series_are_missing(self):
        conversation = Conversation.objects.create(title="Rapport sans série")
        prepared = prepare_financial_report("Prépare un rapport avec graphiques")
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question="Prépare un rapport avec graphiques",
            model_name="stategraph", plan={"workflow": {"financial_report": prepared}},
            final_answer=prepared["answer"], sources=[], elapsed_seconds=0.1,
        )

        response = self.client.post(
            "/api/reports/generate",
            data=json.dumps({
                "conversation_id": conversation.id,
                "interaction_id": interaction.id,
                "configuration": {
                    "sections": ["charts", "conclusion"],
                    "include_charts": True, "chart_type": "bar",
                    "chart_colors": ["violet"], "format": "pdf",
                },
            }),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("aucune série KPI", response.json()["error"])

    @patch("documents.views.render_chart_tool")
    @patch("documents.services.agent.financial_report_generator.chat")
    def test_validation_generates_selected_charts_with_report(self, mocked_chat, mocked_chart):
        mocked_chat.return_value = LLMCall(
            content="# Rapport HPS\n\n## Conclusion générale\n\nConclusion validée.",
            provider="openai", model="gpt-4o-mini", purpose="financial_report",
            elapsed_seconds=0.2,
        )
        mocked_chart.return_value = {"path": "/api/chart-image/report-test.png"}
        metric = {
            "metric": "revenue", "label": "Chiffre d'affaires",
            "series": [
                {"year": 2023, "value": 1191.5, "display_value": "1 191,5 M MAD"},
                {"year": 2024, "value": 1204.3, "display_value": "1 204,3 M MAD"},
            ],
        }
        commentary = {"brief": {"comparative_analysis": {"metrics": [metric]}}}
        prepared = prepare_financial_report(
            "Prépare un rapport avec graphique", commentary=commentary,
            comparative_analysis={"metrics": [metric]},
        )
        self.assertTrue(prepared["brief"]["report_plan"]["chart"]["available"])
        conversation = Conversation.objects.create(title="Rapport graphique")
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question="Prépare un rapport avec graphique",
            model_name="stategraph", plan={"workflow": {"financial_report": prepared}},
            final_answer=prepared["answer"], sources=[], elapsed_seconds=0.1,
        )

        response = self.client.post(
            "/api/reports/generate",
            data=json.dumps({
                "conversation_id": conversation.id,
                "interaction_id": interaction.id,
                "configuration": {
                    "profile": "detailed", "sections": ["charts", "conclusion"],
                    "detail_level": "detaille", "writing_style": "analytique",
                    "format": "pdf", "include_charts": True,
                    "chart_type": "line", "chart_colors": ["violet"],
                },
            }),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("/api/chart-image/report-test.png", payload["answer"])
        self.assertEqual([tool["name"] for tool in payload["tools"]], ["chart_tool", "financial_report_generator"])
        mocked_chart.assert_called_once()
        self.assertEqual(mocked_chart.call_args.kwargs["chart_type"], "line")
        interaction.refresh_from_db()
        self.assertEqual(
            list(interaction.tool_calls.order_by("step_order").values_list("tool_name", flat=True)),
            ["chart_tool", "financial_report_generator"],
        )

    @patch("documents.views.render_chart_tool")
    @patch("documents.services.agent.financial_report_generator.chat")
    def test_validation_uses_comparative_chart_data_when_key_metrics_are_trend_only(
        self, mocked_chat, mocked_chart
    ):
        mocked_chat.return_value = LLMCall(
            content="# Rapport HPS\n\n## Conclusion générale\n\nConclusion validée.",
            provider="openai", model="gpt-4o-mini", purpose="financial_report",
            elapsed_seconds=0.2,
        )
        mocked_chart.return_value = {"path": "/api/chart-image/comparative-test.png"}
        trend_metric = {
            "metric": "revenue", "label": "Chiffre d'affaires",
            "trend": {"direction": "croissante"},
        }
        comparative = {
            "metrics": [trend_metric],
            "chart_data": [{
                "metric": "revenue", "label": "Chiffre d'affaires",
                "labels": ["2023", "2024"], "values": [1191.5, 1204.3],
            }],
        }
        commentary = {"brief": {"comparative_analysis": comparative}}
        prepared = prepare_financial_report(
            "Prépare un rapport avec graphique",
            commentary=commentary,
            comparative_analysis=comparative,
        )
        self.assertTrue(prepared["brief"]["report_plan"]["chart"]["available"])
        conversation = Conversation.objects.create(title="Rapport graphique comparatif")
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question="Prépare un rapport avec graphique",
            model_name="stategraph", plan={"workflow": {"financial_report": prepared}},
            final_answer=prepared["answer"], sources=[], elapsed_seconds=0.1,
        )

        response = self.client.post(
            "/api/reports/generate",
            data=json.dumps({
                "conversation_id": conversation.id,
                "interaction_id": interaction.id,
                "configuration": {
                    "sections": ["charts", "conclusion"], "format": "pdf",
                    "include_charts": True, "chart_type": "bar",
                    "chart_colors": ["violet"],
                },
            }),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("/api/chart-image/comparative-test.png", response.json()["answer"])
        mocked_chart.assert_called_once()
        self.assertEqual(mocked_chart.call_args.kwargs["labels"], ["2023", "2024"])


class ManagementClaimVerificationTests(SimpleTestCase):
    def _pack(self):
        return {
            "facts": [{
                "id": "revenue:2024:consolidated:1",
                "subject": "revenue",
                "fiscal_year": 2024,
                "scope": "consolidated",
                "value": 1_204_300_000,
                "unit": "MAD",
                "currency": "MAD",
                "usable": True,
                "sources": [{
                    "document": "Rapport Annuel 2024",
                    "page": 70,
                    "quote": "Chiffre d'affaires 1 204,3 M MAD",
                    "evidence_status": "verified",
                }],
            }],
            "qualitative_evidence": [{
                "id": "qualitative:1",
                "domain": "management_commentary",
                "subject": "croissance rentable",
                "text": "La direction affirme que la croissance est soutenue.",
                "sources": [{
                    "document": "Rapport Annuel 2024",
                    "page": 18,
                    "quote": "La croissance est soutenue.",
                    "evidence_status": "partial",
                }],
            }],
            "conflicts": [],
        }

    def test_routing_requires_a_claim_to_results_relationship(self):
        positives = [
            "Vérifie si les affirmations de la direction sur la croissance "
            "sont confirmées par le chiffre d'affaires 2024.",
            "Est-ce que la stratégie annoncée se reflète dans les résultats financiers ?",
            "La direction affirme une amélioration de la rentabilité : confronte ce "
            "discours aux KPI publiés.",
        ]
        negatives = [
            "Donne-moi le chiffre d'affaires 2024.",
            "Crée un graphique du résultat net entre 2021 et 2025.",
            "Quelle est la stratégie RSE de HPS ?",
            "Analyse la rentabilité entre 2021 et 2025.",
            "Compare le Forecast aux résultats 2024 et explique les écarts "
            "à partir des commentaires de la direction.",
        ]
        for question in positives:
            with self.subTest(question=question):
                self.assertTrue(should_verify_management_claim(question))
                self.assertTrue(should_use_multihop(question))
        for question in negatives:
            with self.subTest(question=question):
                self.assertFalse(should_verify_management_claim(question))

    def test_query_contract_exposes_auditable_routing_reason(self):
        question = (
            "Vérifie si les affirmations de la direction sur la croissance sont "
            "confirmées par le chiffre d'affaires 2024."
        )
        intent = management_claim_intent(question)
        normalized = normalize_query(question)
        intelligence = analyze_query(question)

        self.assertTrue(intent["required"])
        self.assertIn("verification_request", intent["reasons"])
        self.assertTrue(normalized["requires_claim_verification"])
        self.assertTrue(normalized["requires_documentary_data"])
        self.assertEqual(intelligence["intent"], "management_claim_verification")
        self.assertEqual(
            intelligence["recommended_workflow"],
            "stategraph_multi_hop",
        )

    def test_brief_contains_only_usable_facts_and_traceable_statements(self):
        pack = self._pack()
        pack["facts"].append({
            "id": "revenue:2023:unknown:1",
            "subject": "revenue",
            "fiscal_year": 2023,
            "usable": False,
            "sources": [],
        })
        brief = build_management_claim_brief("Vérifie le discours", pack)

        self.assertEqual(len(brief["validated_financial_facts"]), 1)
        self.assertEqual(len(brief["management_statements"]), 1)
        self.assertEqual(
            brief["validated_financial_facts"][0]["sources"][0]["reference"],
            "Rapport Annuel 2024, page 70",
        )

    def test_brief_rejects_accounting_policy_as_management_claim(self):
        pack = self._pack()
        pack["qualitative_evidence"] = [{
            "id": "qualitative:policy",
            "domain": "management_commentary",
            "subject": "revenue recognition",
            "text": (
                "Le chiffre d'affaires est comptabilisé selon la méthode du "
                "bénéfice net partiel et le degré d'avancement des contrats."
            ),
            "sources": [{
                "document": "Rapport Annuel 2022",
                "page": 41,
                "evidence_status": "partial",
            }],
        }]

        brief = build_management_claim_brief("Vérifie la croissance", pack)

        self.assertEqual(brief["management_statements"], [])

    def test_brief_keeps_only_claims_about_the_requested_metric(self):
        pack = self._pack()
        pack["qualitative_evidence"].append({
            "id": "qualitative:net-income",
            "domain": "management_commentary",
            "subject": "profitability",
            "text": "Le résultat net a fortement diminué durant l'exercice.",
            "sources": [{
                "document": "Rapport Annuel 2024",
                "page": 71,
                "evidence_status": "partial",
            }],
        })

        brief = build_management_claim_brief(
            "Vérifie la croissance du chiffre d'affaires 2024",
            pack,
        )

        self.assertEqual(
            [item["id"] for item in brief["management_statements"]],
            ["qualitative:1"],
        )

    @patch("documents.services.agent.management_claim_verification.chat")
    def test_unknown_evidence_ids_are_downgraded_to_not_verifiable(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=json.dumps({
                "claims": [{
                    "claim_evidence_id": "qualitative:999",
                    "financial_fact_ids": ["invented:fact"],
                    "verdict": "confirmed",
                    "confidence": 0.99,
                    "explanation": "Confirmation inventée.",
                }],
            }),
            provider="openai",
            model="gpt-4o-mini",
            purpose="claim_verification",
            elapsed_seconds=0.1,
        )

        result = generate_management_claim_verification(
            "Vérifie si le discours de la direction correspond aux résultats.",
            self._pack(),
        )

        self.assertEqual(result["claims"][0]["verdict"], "not_verifiable")
        self.assertLess(result["claims"][0]["confidence"], 0.5)
        self.assertIn("Non vérifiable", result["answer"])

    @patch("documents.services.agent.management_claim_verification.chat")
    def test_valid_ids_produce_a_traceable_verdict(self, mocked_chat):
        mocked_chat.return_value = LLMCall(
            content=json.dumps({
                "claims": [{
                    "claim_evidence_id": "qualitative:1",
                    "financial_fact_ids": ["revenue:2024:consolidated:1"],
                    "verdict": "partially_confirmed",
                    "confidence": 0.82,
                    "explanation": "Le KPI va dans le même sens, mais une seule année est disponible.",
                }],
            }),
            provider="openai",
            model="gpt-4o-mini",
            purpose="claim_verification",
            elapsed_seconds=0.1,
        )

        result = generate_management_claim_verification(
            "Vérifie si le discours de la direction correspond aux résultats.",
            self._pack(),
        )

        self.assertEqual(result["overall_verdict"], "partially_confirmed")
        self.assertIn("Partiellement confirmée", result["answer"])
        self.assertIn("Rapport Annuel 2024, page 70", result["answer"])

    @patch(
        "documents.services.agent.state_graph_workflow."
        "generate_management_claim_verification"
    )
    def test_state_node_preserves_commentary_and_appends_verification(self, mocked_engine):
        mocked_engine.return_value = {
            "answer": "**Vérification**\nVerdict traçable.",
            "status": "complete",
            "overall_verdict": "confirmed",
            "claims": [{}],
            "mode": "llm_structured",
        }
        state = {
            "question": "Vérifie le discours de la direction avec les résultats.",
            "answer": "Commentaire financier existant.",
            "evidence_pack": self._pack(),
            "evidence_verification": {"status": "complete"},
            "llm_calls": [],
        }

        update = _management_claim_verification_node(state)

        self.assertIn("Commentaire financier existant", update["answer"])
        self.assertIn("Verdict traçable", update["answer"])
        self.assertEqual(
            _route_after_management_claim_verification(state),
            "chart",
        )


class StateGraphWorkflowTests(SimpleTestCase):
    @patch("documents.services.agent.state_graph_workflow.generate_executive_summary")
    @patch("documents.services.agent.state_graph_workflow.generate_financial_commentary")
    def test_commentary_and_summary_receive_their_exact_state_contracts(
        self, mocked_commentary, mocked_summary
    ):
        state = {
            "question": "Synthèse exécutive",
            "evidence_pack": {"facts": []},
            "evidence_verification": {"status": "complete"},
            "comparative_analysis": {"status": "complete"},
            "llm_calls": [],
        }
        mocked_commentary.return_value = {
            "answer": "Commentaire", "brief": {}, "mode": "llm_grounded",
        }
        commentary_update = _financial_commentary_node(state)
        state.update(commentary_update)
        mocked_summary.return_value = {
            "answer": "Résumé", "brief": {}, "mode": "llm_grounded",
        }

        _executive_summary_node(state)

        self.assertEqual(mocked_commentary.call_args.args[1], {"facts": []})
        self.assertEqual(len(mocked_commentary.call_args.args), 4)
        self.assertEqual(mocked_summary.call_args.args[4], {"facts": []})

    @patch("documents.services.agent.state_graph_workflow.legacy._execute_step")
    def test_budget_forecast_acceptance_prompts_stop_without_false_analysis(
        self, mocked_execute
    ):
        cases = [
            (
                "Compare le chiffre d’affaires budgété au chiffre d’affaires réalisé "
                "pour l’exercice 2024. Calcule l’écart absolu et relatif, puis explique "
                "les principales différences à partir des informations disponibles "
                "dans les rapports financiers.",
                "budget_vs_actual",
                "Comparaison Budget/Réalisé indisponible",
            ),
            (
                "Analyse les écarts entre le budget et le réalisé concernant le chiffre "
                "d’affaires, l’EBITDA, le résultat net et la marge opérationnelle pour "
                "l’année 2024. Présente les indicateurs ayant dépassé ou non les "
                "objectifs fixés.",
                "budget_vs_actual",
                "Comparaison Budget/Réalisé indisponible",
            ),
            (
                "Compare les prévisions financières (Forecast) avec les résultats "
                "réellement obtenus pour l’exercice 2024. Identifie les principaux "
                "écarts et explique leurs causes à partir des commentaires de la direction.",
                "forecast_vs_actual",
                "Comparaison Forecast/Réalisé indisponible",
            ),
            (
                "Prépare une analyse Budget vs Réalisé des principaux indicateurs "
                "financiers. Calcule les écarts, identifie les KPI les plus éloignés "
                "des objectifs et génère un graphique comparatif.",
                "budget_vs_actual",
                "Comparaison Budget/Réalisé indisponible",
            ),
            (
                "Compare le Budget, le Forecast et le Réalisé pour les exercices 2023 "
                "et 2024. Analyse les écarts observés, explique les différences "
                "documentées dans les rapports et indique les éventuelles données manquantes.",
                "budget_forecast_vs_actual",
                "Comparaison Budget/Forecast/Réalisé indisponible",
            ),
        ]

        for question, comparison_type, heading in cases:
            with self.subTest(question=question):
                result = run_stategraph_multihop_workflow(question)
                self.assertIn(heading, result["answer"])
                self.assertIn("n'ont pas été trouvées", result["answer"])
                self.assertEqual(result["sources"], [])
                self.assertIsNone(result["series"])
                self.assertFalse(result["chart_choice_needed"])
                self.assertEqual(
                    [tool["name"] for tool in result["tools"]],
                    ["multi_hop_planner", "comparative_analysis_engine"],
                )
                self.assertEqual(
                    result["workflow"]["comparative_analysis"]["comparison_type"],
                    comparison_type,
                )
                self.assertEqual(
                    result["workflow"]["comparative_analysis"]["status"],
                    "not_available",
                )
        mocked_execute.assert_not_called()

    @patch("documents.services.agent.state_graph_workflow.legacy._apply_chart")
    @patch("documents.services.agent.state_graph_workflow.generate_financial_commentary")
    @patch("documents.services.agent.state_graph_workflow.legacy._execute_step")
    def test_significant_variance_runs_one_comparative_retrieval_cycle(
        self, mocked_execute, mocked_commentary, mocked_chart
    ):
        def fake_execute(step):
            if step["kind"] == "financial_series":
                return {
                    "step": step,
                    "series": [
                        {
                            "year": 2023,
                            "value": 100_000_000,
                            "scope": "consolidated",
                            "source": "Rapport Annuel 2023",
                            "document_id": 23,
                            "page": 39,
                            "quote": "Chiffre d'affaires 2023",
                            "verified": True,
                        },
                        {
                            "year": 2024,
                            "value": 130_000_000,
                            "scope": "consolidated",
                            "source": "Rapport Annuel 2024",
                            "document_id": 24,
                            "page": 70,
                            "quote": "Chiffre d'affaires 2024",
                            "verified": True,
                        },
                    ],
                    "evidence": [],
                    "sources": [],
                    "tool": {"name": "financial_series_tool", "args": step},
                    "elapsed": 0.01,
                }
            return {
                "step": step,
                "evidence": [
                    "La progression du chiffre d'affaires s'explique "
                    "principalement par le développement international."
                ],
                "sources": [{
                    "document_id": 24,
                    "page": 15,
                    "year": 2024,
                    "source": "Rapport Annuel 2024",
                    "quote": "La progression s'explique principalement...",
                }],
                "tool": {"name": "retriever_tool", "args": step},
                "elapsed": 0.02,
            }

        mocked_execute.side_effect = fake_execute
        mocked_commentary.return_value = {
            "answer": "Analyse comparative enrichie",
            "brief": {"verified_facts": []},
            "detail_level": "standard",
            "mode": "llm_grounded",
        }
        mocked_chart.return_value = {
            "answer": "Analyse comparative enrichie",
            "chart_choice_needed": False,
        }

        result = run_stategraph_multihop_workflow(
            "Analyse et explique l'évolution du chiffre d'affaires entre 2023 et 2024."
        )

        self.assertEqual(mocked_execute.call_count, 2)
        self.assertEqual(mocked_execute.call_args_list[1].args[0]["kind"], "document_search")
        comparative = result["workflow"]["comparative_analysis"]
        self.assertTrue(comparative["search_done"])
        self.assertEqual(comparative["executed_search_count"], 1)
        variance = comparative["metrics"][0]["significant_variances"][0]
        self.assertEqual(len(variance["documented_explanations"]), 1)
        engine_tool = next(
            tool for tool in result["tools"]
            if tool["name"] == "comparative_analysis_engine"
        )
        self.assertEqual(engine_tool["args"]["targeted_search_count"], 1)

    @patch("documents.services.agent.state_graph_workflow.legacy._apply_chart")
    @patch("documents.services.agent.state_graph_workflow.generate_financial_commentary")
    @patch("documents.services.agent.state_graph_workflow.legacy._execute_step")
    @patch("documents.services.agent.state_graph_workflow.legacy.build_multihop_plan")
    def test_parallel_hops_are_fused_before_one_commentary(
        self, mocked_plan, mocked_execute, mocked_commentary, mocked_chart
    ):
        mocked_plan.return_value = {
            "objective": "Comparer les preuves",
            "steps": [
                {
                    "id": f"step_{index}",
                    "kind": "document_search",
                    "query": f"recherche documentaire {index}",
                }
                for index in range(3)
            ],
            "chart": None,
        }
        lock = threading.Lock()
        active = 0
        max_active = 0

        def fake_execute(step):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return {
                "step": step,
                "evidence": [step["query"]],
                "sources": [{"document_id": step["id"], "page": 1, "quote": "preuve"}],
                "tool": {"name": "retriever_tool", "args": {}},
                "elapsed": 0.05,
            }

        mocked_execute.side_effect = fake_execute
        mocked_commentary.return_value = {
            "answer": "Réponse StateGraph",
            "brief": {"verified_facts": []},
            "detail_level": "standard",
            "mode": "llm_grounded",
        }
        mocked_chart.return_value = {
            "answer": "Réponse StateGraph",
            "chart_choice_needed": False,
        }

        result = run_stategraph_multihop_workflow("question complexe")

        self.assertGreater(max_active, 1)
        self.assertEqual(mocked_commentary.call_count, 1)
        self.assertEqual(result["answer"], "Réponse StateGraph")
        self.assertEqual(len(result["sources"]), 3)
        self.assertEqual(result["workflow"]["type"], "stategraph_multi_hop")
        self.assertEqual(
            result["workflow"]["commentary"]["mode"],
            "llm_grounded",
        )
        self.assertTrue(any(
            tool["name"] == "financial_commentary_engine"
            for tool in result["tools"]
        ))

    @patch("documents.services.agent.state_graph_workflow.legacy._apply_chart")
    @patch("documents.services.agent.state_graph_workflow.generate_financial_commentary")
    @patch("documents.services.agent.state_graph_workflow.legacy._execute_step")
    @patch("documents.services.agent.state_graph_workflow.legacy.build_multihop_plan")
    def test_missing_year_runs_targeted_retry_before_commentary(
        self, mocked_plan, mocked_execute, mocked_commentary, mocked_chart
    ):
        mocked_plan.return_value = {
            "objective": "Relier résultat net et stratégie",
            "steps": [
                {
                    "id": "financial_net_income",
                    "kind": "financial_series",
                    "metric": "net_income",
                    "years": [2023, 2024],
                },
                {
                    "id": "document_1",
                    "kind": "document_search",
                    "query": "stratégie HPS résultat net",
                    "years": [2023, 2024],
                },
            ],
            "chart": None,
        }

        def financial_result(step):
            if step["kind"] == "document_search":
                return {
                    "step": step,
                    "evidence": ["[Rapport Annuel 2024, p. 12] Stratégie HPS"],
                    "sources": [{
                        "document_id": 12,
                        "page": 12,
                        "year": 2024,
                        "source": "Rapport Annuel 2024",
                        "quote": "Stratégie HPS",
                    }],
                    "tool": {"name": "retriever_tool", "args": step},
                    "elapsed": 0.01,
                }
            years = step.get("years") or []
            available = [2024] if step["id"] == "financial_net_income" else years
            series = [{
                "year": year,
                "value": 75_300_000,
                "scope": "consolidated",
                "source": f"Rapport Annuel {year}",
                "document_id": year,
                "page": 70,
                "quote": f"Résultat net {year}",
                "verified": True,
            } for year in available]
            return {
                "step": step,
                "series": series,
                "evidence": [],
                "sources": [],
                "tool": {"name": "financial_series_tool", "args": step},
                "elapsed": 0.01,
            }

        mocked_execute.side_effect = financial_result
        mocked_commentary.return_value = {
            "answer": "Réponse après vérification",
            "brief": {"verified_facts": []},
            "detail_level": "standard",
            "mode": "llm_grounded",
        }
        mocked_chart.return_value = {
            "answer": "Réponse après vérification",
            "chart_choice_needed": False,
        }

        result = run_stategraph_multihop_workflow(
            "Analyse comment la stratégie influence le résultat net entre 2023 et 2024."
        )

        self.assertEqual(mocked_execute.call_count, 3)
        retry_step = mocked_execute.call_args_list[2].args[0]
        self.assertEqual(retry_step["years"], [2023])
        mocked_commentary.assert_called_once()
        verification = result["workflow"]["evidence_verification"]
        self.assertEqual(verification["status"], "complete")
        self.assertEqual(verification["retry_count"], 1)
        self.assertEqual(result["workflow"]["evidence_pack"]["coverage"], 1.0)
        verifier_tool = next(
            tool for tool in result["tools"] if tool["name"] == "evidence_verifier"
        )
        self.assertEqual(verifier_tool["args"]["status"], "complete")
        self.assertEqual(verifier_tool["args"]["retry_count"], 1)

    @patch(
        "documents.services.agent.state_graph_workflow.legacy.build_multihop_plan",
        return_value=None,
    )
    def test_returns_none_when_planner_has_no_plan(self, _mocked_plan):
        self.assertIsNone(run_stategraph_multihop_workflow("question simple"))


class QueryPlanningTests(SimpleTestCase):
    def test_report_exercise_wording_expands_every_year_in_range(self):
        question = (
            "Fais un rapport financier complet couvrant les exercices "
            "2022 à 2025."
        )

        self.assertEqual(normalize_query(question)["years"], [2022, 2023, 2024, 2025])

    def test_french_word_latest_year_count_is_understood(self):
        self.assertEqual(
            extract_latest_year_count("Analyse les cinq dernières années"),
            5,
        )

    def test_generic_chart_request_does_not_choose_type_or_color(self):
        parsed = parse_chart_request("Prépare un graphique")
        recovered = _chart_request_details("Prépare un graphique")

        self.assertIsNone(parsed["chart_type"])
        self.assertEqual(parsed["colors"], [])
        self.assertIsNone(recovered["chart_type"])
        self.assertIsNone(recovered["color"])

    def test_inflected_french_chart_colors_are_canonicalized(self):
        self.assertEqual(
            parse_chart_request("Fais une courbe bleue du chiffre d'affaires"),
            {"chart_type": "line", "colors": ["bleu"], "color": "bleu"},
        )
        self.assertEqual(
            parse_chart_request("Fais des barres violettes du ROE"),
            {"chart_type": "bar", "colors": ["violet"], "color": "violet"},
        )

    def test_document_table_line_does_not_trigger_a_chart(self):
        question = (
            "La comparaison porte sur les KPI communs aux deux rapports, "
            "pas sur chaque ligne de toutes les annexes."
        )

        self.assertIsNone(parse_chart_request(question))
        self.assertIsNone(_chart_request_details(question))
        self.assertFalse(normalize_query(question)["requires_chart"])

    def test_self_contained_show_evidence_request_does_not_inherit_old_chart_context(self):
        question = (
            "Affiche les preuves de l’affirmation suivante : « La croissance "
            "de HPS en 2024 a été portée par le SaaS et l’intégration de CR2. » "
            "Distingue les faits confirmés des interprétations."
        )
        resolved = _resolve_contextual_followup(
            question,
            [
                {"role": "user", "content": "Compare les rapports 2023 et 2024."},
                {
                    "role": "assistant",
                    "content": (
                        "La comparaison ne prétend pas contrôler chaque ligne de "
                        "toutes les annexes."
                    ),
                },
            ],
        )

        self.assertEqual(resolved, question)
        self.assertFalse(normalize_query(resolved)["requires_chart"])
        self.assertTrue(should_verify_management_claim(resolved))
        self.assertTrue(normalize_query(resolved)["requires_claim_verification"])

    def test_short_confirmation_inherits_previous_user_request(self):
        previous = (
            "Compare les données du rapport 2025 relatives à 2024 avec celles "
            "du rapport 2024"
        )
        resolved = _resolve_contextual_followup(
            "oui 2025 avec 2024",
            [
                {"role": "user", "content": previous},
                {"role": "assistant", "content": "Précisez la comparaison."},
            ],
        )

        self.assertIn(previous, resolved)
        self.assertIn("oui 2025 avec 2024", resolved)

    def test_followup_inherits_metric_and_period_from_multiple_turns(self):
        resolved = _resolve_contextual_followup(
            "Compare les deux et explique l'évolution",
            [
                {"role": "user", "content": "Quel est le chiffre d'affaires en 2024 ?"},
                {"role": "assistant", "content": "Le chiffre d'affaires 2024 est de 1 204,3 M MAD."},
                {"role": "user", "content": "Et en 2023 ?"},
                {"role": "assistant", "content": "Le chiffre d'affaires 2023 est de 1 191,5 M MAD."},
            ],
        )

        self.assertIn("Indicateur concerné : chiffre d'affaires", resolved)
        self.assertIn("Période concernée : entre 2023 et 2024", resolved)
        self.assertIn("Compare les deux", resolved)

    def test_chart_interpretation_followup_inherits_assistant_sources(self):
        resolved = _resolve_contextual_followup(
            "tu penses quoi de ses chiffres",
            [
                {
                    "role": "user",
                    "content": (
                        "Je veux un graphique en camembert, couleurs bleu, orange, "
                        "violet, jaune, turquoise."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Voici le graphique de Chiffre d'affaires (MAD).",
                    "sources": [
                        {"year": year, "document_id": year, "page": 30}
                        for year in range(2021, 2026)
                    ],
                },
            ],
        )

        self.assertEqual(
            resolved,
            "Analyse l'évolution de chiffre d'affaires entre 2021 et 2025. "
            "Interprète les variations observées sans inventer de causalité. "
            "Réponds par une synthèse textuelle concise sans répéter le tableau.",
        )

    def test_explicit_new_topic_is_not_polluted_by_previous_metric(self):
        question = "Quelle est la stratégie RSE de HPS en 2024 ?"
        resolved = _resolve_contextual_followup(
            question,
            [
                {"role": "user", "content": "Quel est le chiffre d'affaires en 2023 ?"},
                {"role": "assistant", "content": "1 191,5 M MAD"},
            ],
        )

        self.assertEqual(resolved, question)

    def test_complete_report_request_is_not_polluted_by_chat_history(self):
        question = (
            "Génère un rapport PDF détaillé sur HPS entre 2021 et 2025, "
            "ajoute les graphiques disponibles et analyse les perspectives."
        )
        resolved = _resolve_contextual_followup(
            question,
            [
                {"role": "user", "content": "Quel est le chiffre d'affaires 2024 ?"},
                {"role": "assistant", "content": "Ancien tableau Markdown très long."},
            ],
        )

        self.assertEqual(resolved, question)

    def test_standalone_executive_comparison_does_not_inherit_previous_kpi(self):
        question = (
            "Prépare une analyse comparative destinée au comité de direction. "
            "Compare les performances financières des cinq derniers exercices, "
            "explique les écarts significatifs et identifie les principaux risques."
        )
        resolved = _resolve_contextual_followup(
            question,
            [
                {"role": "user", "content": "Donne le ROE des cinq dernières années."},
                {"role": "assistant", "content": "Voici la série du ROE."},
            ],
        )

        self.assertEqual(resolved, question)

    def test_operating_margin_does_not_trigger_market_or_chart_requirements(self):
        normalized = normalize_query("Cherche operating margin 2021")

        self.assertEqual(normalized["metrics"], ["operating_margin"])
        self.assertFalse(normalized["requires_market_data"])
        self.assertFalse(normalized["requires_chart"])

    def test_english_operating_margin_is_a_canonical_metric(self):
        self.assertEqual(_canonical_metric("operating margin 2021"), "operating_margin")

    def test_executive_financial_performance_uses_auditable_default_kpis(self):
        normalized = normalize_query(
            "Compare les performances financières entre 2021 et 2025 "
            "et identifie les principaux risques."
        )

        self.assertEqual(
            normalized["metrics"],
            ["revenue", "net_income", "operating_margin", "roe"],
        )
        self.assertEqual(normalized["years"], [2021, 2022, 2023, 2024, 2025])
        self.assertTrue(normalized["requires_documentary_data"])
        self.assertFalse(normalized["requires_market_data"])
        self.assertFalse(normalized["requires_chart"])

    def test_old_report_words_do_not_hijack_a_metric_followup(self):
        history = [
            {"role": "user", "content": "Quel est le chiffre d'affaires en 2024 ?"},
            {"role": "assistant", "content": "Selon le Rapport Annuel 2024, p. 70..."},
        ]

        self.assertFalse(_wants_report_comparison("Compare les deux", history))

    def test_short_confirmation_keeps_explicit_report_comparison_intent(self):
        history = [{
            "role": "user",
            "content": "Compare les données du rapport 2025 relatives à 2024 avec le rapport 2024",
        }]

        self.assertTrue(_wants_report_comparison("oui 2025 avec 2024", history))

    def test_report_vintage_intent_understands_same_value_wording(self):
        self.assertTrue(_is_report_vintage_request(
            "Vérifie si le chiffre d'affaires de 2024 dans le rapport 2024 "
            "est le même dans le rapport 2025."
        ))

    def test_report_vintage_intent_understands_value_inside_newer_report(self):
        self.assertTrue(_is_report_vintage_request(
            "Donne le chiffre d'affaires de 2024 repris dans le rapport 2025."
        ))

    def test_plain_metric_lookup_is_not_a_report_vintage_request(self):
        self.assertFalse(_is_report_vintage_request(
            "Donne le chiffre d'affaires 2024 selon le rapport 2024."
        ))

    def test_budget_forecast_comparison_has_priority_over_report_vintages(self):
        question = (
            "Compare le Budget, le Forecast et le Réalisé pour les exercices 2023 "
            "et 2024. Analyse les écarts observés, explique les différences "
            "documentées dans les rapports et indique les éventuelles données manquantes."
        )

        self.assertFalse(_is_report_vintage_request(question))
        self.assertFalse(_wants_report_comparison(question, []))

    def test_narrative_comparison_has_priority_over_report_vintages(self):
        question = (
            "Compare le discours du management sur la croissance, les risques "
            "et la stratégie entre les rapports 2022, 2023, 2024 et 2025. "
            "Identifie les thèmes apparus, maintenus ou abandonnés."
        )

        self.assertFalse(_is_report_vintage_request(question))
        self.assertFalse(_wants_report_comparison(question, []))

    def test_normalizer_understands_profitability_and_inflected_chart_words(self):
        normalized = normalize_query(
            "Compare la dette nette et la rentabilité entre 2019 et 2024 "
            "avec des courbes bleues."
        )

        self.assertEqual(
            normalized["metrics"], ["net_debt", "net_margin", "roe", "roa"]
        )
        self.assertEqual(normalized["years"], list(range(2019, 2025)))
        self.assertEqual(normalized["relation_type"], "comparison")
        self.assertEqual(normalized["chart"]["chart_type"], "line")
        self.assertEqual(normalized["chart"]["colors"], ["bleu"])

    def test_current_market_relation_does_not_search_old_report_prices(self):
        normalized = normalize_query(
            "Mets en relation le chiffre d'affaires 2025 avec la valorisation "
            "boursière actuelle, sans présenter une causalité."
        )

        self.assertTrue(normalized["requires_market_data"])
        self.assertTrue(normalized["requires_financial_data"])
        self.assertFalse(normalized["requires_documentary_data"])

    def test_validator_detects_duplicates_and_missing_market_step(self):
        requirements = normalize_query(
            "Analyse la relation entre le chiffre d'affaires et la performance "
            "boursière entre 2021 et 2025."
        )
        raw_plan = {
            "objective": "Analyse mixte",
            "steps": [
                {"id": "metric_1", "kind": "financial_series", "metric": "revenue"},
                {"id": "metric_2", "kind": "financial_series", "metric": "revenue"},
            ],
        }

        validation = PlanValidator().validate(raw_plan, requirements)

        self.assertIn("duplicate_step:financial_series", validation["issues"])
        self.assertIn("missing_market_snapshot", validation["issues"])

    def test_repairer_adds_required_market_step_and_deduplicates_metric(self):
        requirements = normalize_query(
            "Analyse la relation entre le chiffre d'affaires et la performance "
            "boursière entre 2021 et 2025, puis génère des courbes bleues."
        )
        raw_plan = {
            "objective": "Analyse mixte",
            "steps": [
                {"id": "metric_1", "kind": "financial_series", "metric": "revenue"},
                {"id": "metric_2", "kind": "financial_series", "metric": "revenue"},
                {
                    "id": "doc_1",
                    "kind": "document_search",
                    "query": "Performance boursière et croissance du chiffre d'affaires",
                },
            ],
        }

        repaired = repair_plan(raw_plan, requirements)
        financial = [step for step in repaired["steps"] if step["kind"] == "financial_series"]
        market = [step for step in repaired["steps"] if step["kind"] == "market_snapshot"]

        self.assertEqual([step["metric"] for step in financial], ["revenue"])
        self.assertEqual(len(market), 1)
        self.assertEqual(repaired["chart"]["chart_type"], "line")
        self.assertEqual(repaired["chart"]["colors"], ["bleu"])


class KpiRetrievalFallbackTests(SimpleTestCase):
    def test_chart_followup_resolves_previous_financial_table(self):
        history = [
            {
                "role": "user",
                "content": "Donne-moi le chiffre d'affaires en 2022, 2023 et 2024.",
            },
            {
                "role": "assistant",
                "content": """Données disponibles pour Chiffre d'affaires (MAD) :

| Année | Valeur | Source |
| --- | ---: | --- |
| 2022 | 1 007,0 M MAD | Rapport Annuel 2022, p. 35 |
| 2023 | 1 191,5 M MAD | Rapport Annuel 2023, p. 39 |
| 2024 | 1 204,3 M MAD | Rapport Annuel 2024, p. 70 |""",
            },
        ]

        resolved = _chart_followup_query(
            "Fais-moi un graphique pour ses valeurs.", history
        )

        self.assertEqual(
            resolved,
            "Fais-moi un graphique pour ses valeurs. pour chiffre d'affaires entre 2022 et 2024",
        )

        resolved_generic = _chart_followup_query("Fais-moi un graphe.", history)
        self.assertEqual(
            resolved_generic,
            "Fais-moi un graphe. pour chiffre d'affaires entre 2022 et 2024",
        )
        self.assertIsNone(
            _chart_followup_query("Fais-moi un graphe de l'EBITDA.", history)
        )

        rendered_card_history = [
            {
                "role": "user",
                "content": "Donne-moi les chiffres d'affaires de 2020 à 2025.",
            },
            {
                "role": "assistant",
                "content": (
                    "Analyse financière vérifiée : le chiffre d'affaires est disponible "
                    "pour les exercices demandés."
                ),
            },
        ]
        self.assertEqual(
            _chart_followup_query("Fais-moi un graphe.", rendered_card_history),
            "Fais-moi un graphe. pour chiffre d'affaires",
        )

    @patch("documents.services.agent.quantitative_workflow.chart_tool")
    @patch("documents.services.agent.quantitative_workflow.financial_series_tool")
    def test_one_explicit_color_renders_every_bar(self, mocked_series, mocked_chart):
        mocked_series.return_value = [
            {"year": year, "value": value, "source": f"Rapport Annuel {year}", "page": 1}
            for year, value in zip([2023, 2024, 2025], [13.1, 9.7, 12.9])
        ]
        mocked_chart.return_value = {"path": "/api/chart-image/roe.png"}

        result = run_chart_workflow(
            "Fais des barres violettes du ROE entre 2023 et 2025."
        )

        self.assertEqual(result["tool"]["name"], "chart_tool")
        self.assertFalse(result["chart_choice_needed"])
        self.assertEqual(mocked_chart.call_args.kwargs["color"], "violet")
        self.assertIsNone(mocked_chart.call_args.kwargs["colors"])

    @patch("documents.services.agent.quantitative_workflow.chart_tool")
    def test_followup_chart_uses_previous_table_with_one_color(self, mocked_chart):
        mocked_chart.return_value = {"path": "/api/chart-image/revenue.png"}
        history = [{
            "role": "assistant",
            "content": """Données disponibles pour Chiffre d'affaires (MAD) :

| Année | Chiffre d'affaires (MAD) | Source |
| --- | --- | --- |
| 2021 | 796,7 M MAD | Rapport Annuel 2021, p. 30 |
| 2022 | 1 007,0 M MAD | Rapport Annuel 2022, p. 35 |
| 2023 | 1 191,5 M MAD | Rapport Annuel 2023, p. 39 |
| 2024 | 1 204,3 M MAD | Rapport Annuel 2024, p. 70 |
| 2025 | 1 476,3 M MAD | Rapport Annuel 2025, p. 58 |""",
        }]

        result = run_chart_workflow(
            "Je veux un graphique en aire, couleur vert.",
            history=history,
        )

        self.assertEqual(result["tool"]["name"], "chart_tool")
        self.assertFalse(result["chart_choice_needed"])
        self.assertEqual(mocked_chart.call_args.kwargs["chart_type"], "area")
        self.assertEqual(mocked_chart.call_args.kwargs["color"], "vert")
        self.assertIsNone(mocked_chart.call_args.kwargs["colors"])

    @patch("documents.services.agent.tools._extract_figure")
    @patch("documents.services.agent.tools._retriever.search")
    @patch("documents.services.agent.tools._deterministic_table_lookup", return_value=[])
    @patch("documents.services.agent.tools.kpi_lookup", return_value=[])
    def test_missing_database_year_triggers_hybrid_retrieval(
        self, _mocked_lookup, _mocked_table_lookup, mocked_search, mocked_extract
    ):
        mocked_search.return_value = [{
            "document_type": "annual_report",
            "year": 2007,
            "document_id": 50,
            "page_number": 27,
            "section": "Résultats",
            "content_text": "Bénéfice net comptable de 37 571 593 dirhams",
        }]
        mocked_extract.return_value = {
            "value": 37_571_593,
            "quote": "Bénéfice net comptable de 37 571 593 dirhams",
            "source_index": 1,
        }

        result = financial_series_tool("résultat net consolidé", [2007])

        self.assertEqual(result[0]["value"], 37_571_593)
        self.assertEqual(result[0]["source_mode"], "hybrid_retrieval")
        self.assertEqual(mocked_search.call_args.kwargs["years"], [2007, 2008])

    @patch("documents.services.agent.tools._retriever.search")
    @patch("documents.services.agent.tools._deterministic_table_lookup")
    @patch("documents.services.agent.tools.kpi_lookup", return_value=[])
    def test_missing_operating_margin_uses_deterministic_report_table(
        self, _mocked_lookup, mocked_table_lookup, mocked_search
    ):
        mocked_table_lookup.return_value = [{
            "year": 2021,
            "value": 17.3,
            "unit": "percent",
            "currency": None,
            "scope": "unknown",
            "source": "Rapport Annuel 2021",
            "document_id": 21,
            "document_type": "annual_report",
            "publication_year": 2021,
            "page": 30,
            "section": None,
            "quote": "| Marge d'exploitation | 17,3% | 16,5% | +0,8pt |",
            "extraction_method": "qdrant_table",
            "verified": True,
            "source_mode": "qdrant_table",
            "basis": "published",
        }]

        result = financial_series_tool("marge opérationnelle", [2021])

        mocked_table_lookup.assert_called_once_with("operating_margin", [2021])
        mocked_search.assert_not_called()
        self.assertEqual(result[0]["value"], 17.3)
        self.assertEqual(result[0]["page"], 30)
        self.assertEqual(result[0]["source_mode"], "qdrant_table")

    @patch("documents.services.agent.tools._retriever.search")
    @patch("documents.services.agent.tools._deterministic_table_lookup")
    @patch("documents.services.agent.tools.kpi_lookup", return_value=[])
    def test_canonical_metric_identifier_with_underscore_is_supported(
        self, _mocked_lookup, mocked_table_lookup, mocked_search
    ):
        mocked_table_lookup.return_value = [{
            "year": 2021,
            "value": 17.3,
            "source": "Rapport Annuel 2021",
            "page": 30,
            "quote": "| Marge d'exploitation | 17,3% |",
            "verified": True,
        }]

        result = financial_series_tool("operating_margin", [2021])

        mocked_table_lookup.assert_called_once_with("operating_margin", [2021])
        mocked_search.assert_not_called()
        self.assertEqual(result[0]["value"], 17.3)

    @patch("documents.views.financial_series_tool")
    def test_simple_kpi_preflight_uses_db_then_retrieval_contract(self, mocked_series):
        mocked_series.return_value = [{
            "year": 2007, "value": 37_571_593, "source": "Rapport Annuel 2007",
            "document_id": 50, "page": 27, "quote": "Bénéfice net", "verified": True,
        }]

        result = _fast_metric_preflight("Quel est le résultat net de HPS en 2007 ?")

        mocked_series.assert_called_once()
        self.assertIn("37,6 M MAD", result["answer"])
        self.assertIn("**Rapport Annuel 2007, page 27**", result["answer"])

    @patch("documents.views.financial_series_tool")
    def test_simple_kpi_preflight_uses_correct_french_article(self, mocked_series):
        mocked_series.return_value = [{
            "year": 2024, "value": 6.25, "source": "Rapport Annuel 2024",
            "document_id": 7, "page": 70, "quote": "Marge nette 6,25%", "verified": True,
        }]

        result = _fast_metric_preflight("Donne la marge nette en 2024")

        self.assertTrue(result["answer"].startswith("La marge nette"))

    @patch("documents.views.financial_series_tool")
    def test_simple_kpi_keeps_retrieval_candidates_when_value_is_missing(self, mocked_series):
        mocked_series.return_value = FinancialSeriesResult(
            candidate_sources=[{
                "year": 2021,
                "publication_year": 2021,
                "source": "Rapport Annuel 2021",
                "document_id": 21,
                "page": 30,
                "text": "Passage financier retrouvé sans chiffre validé.",
                "rank": 1,
                "candidate_for": "net_margin",
                "candidate_year": 2021,
            }]
        )

        result = _fast_metric_preflight("Donne la marge nette en 2021")

        self.assertIn("sources candidates", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["evidence_status"], "candidate")
        self.assertFalse(result["sources"][0]["used_in_answer"])

    @patch("documents.views.financial_series_tool")
    def test_simple_kpi_preflight_accepts_common_revenue_typo(self, mocked_series):
        mocked_series.return_value = [{
            "year": 2024,
            "value": 1_204_347_601,
            "source": "Rapport Annuel 2024",
            "document_id": 7,
            "page": 70,
            "quote": "CHIFFRES D'AFFAIRES 1204347601",
            "verified": True,
        }]

        result = _fast_metric_preflight("donne moi chiffre d'affairee en 2024")

        self.assertIsNotNone(result)
        mocked_series.assert_called_once_with(
            "donne moi chiffre d'affairee en 2024", [2024]
        )
        self.assertIn("1 204,3 M MAD", result["answer"])

    @patch("documents.services.agent.quantitative_workflow.financial_series_tool")
    def test_chart_workflow_uses_db_then_retrieval_contract(self, mocked_series):
        mocked_series.return_value = [{
            "year": 2007, "value": 37_571_593, "source": "Rapport Annuel 2007",
            "document_id": 50, "page": 27, "quote": "Bénéfice net", "verified": True,
        }]

        result = run_chart_workflow("Fais un graphique du résultat net en 2007")

        mocked_series.assert_called_once()
        self.assertTrue(result["chart_choice_needed"])

    @patch(
        "documents.services.agent.quantitative_workflow.resolve_years",
        side_effect=[None, [2020, 2021, 2022, 2023, 2024]],
    )
    @patch("documents.services.agent.quantitative_workflow.financial_series_tool")
    def test_chart_with_compact_metric_uses_default_five_year_window(
        self, mocked_series, mocked_resolve_years
    ):
        mocked_series.return_value = [
            {"year": year, "value": value, "source": f"Rapport Annuel {year}", "page": 1}
            for year, value in zip(
                [2020, 2021, 2022, 2023, 2024],
                [674_100_000, 796_700_000, 1_007_000_000, 1_191_500_000, 1_204_300_000],
            )
        ]

        result = run_chart_workflow("fqis moi un graphe pour le chiffredaffaires")

        self.assertTrue(result["chart_choice_needed"])
        self.assertEqual(result["series"]["labels"], ["2020", "2021", "2022", "2023", "2024"])
        self.assertEqual(mocked_resolve_years.call_count, 2)
        mocked_series.assert_called_once_with(
            "Chiffre d'affaires (MAD)", [2020, 2021, 2022, 2023, 2024]
        )

    @patch("documents.services.agent.analysis_workflow.financial_series_tool")
    def test_analysis_workflow_uses_db_then_retrieval_contract(self, mocked_series):
        mocked_series.return_value = [{
            "year": 2007, "value": 37_571_593, "source": "Rapport Annuel 2007",
            "document_id": 50, "page": 27, "quote": "Bénéfice net", "verified": True,
        }]

        result = _run_series_analysis(
            "Analyse le résultat net 2007",
            {"period": [2007], "metrics": ["net_income"]},
        )

        mocked_series.assert_called_once()
        self.assertIn("37,6 M MAD", result["answer"])

    @patch("documents.services.agent.analysis_workflow.financial_series_tool")
    def test_contextual_opinion_returns_prose_without_repeating_table(self, mocked_series):
        mocked_series.return_value = [
            {"year": 2021, "value": 796_695_604, "source": "Rapport Annuel 2021", "page": 30},
            {"year": 2022, "value": 1_006_985_000, "source": "Rapport Annuel 2022", "page": 35},
            {"year": 2023, "value": 1_191_500_000, "source": "Rapport Annuel 2023", "page": 39},
            {"year": 2024, "value": 1_204_347_601, "source": "Rapport Annuel 2024", "page": 70},
            {"year": 2025, "value": 1_476_348_064, "source": "Rapport Annuel 2025", "page": 58},
        ]

        result = _run_series_analysis(
            "Analyse l'évolution de chiffre d'affaires entre 2021 et 2025. "
            "Réponds par une synthèse textuelle concise sans répéter le tableau.",
            {"period": list(range(2021, 2026)), "metrics": ["revenue"]},
        )

        self.assertNotIn("| Année |", result["answer"])
        self.assertIn("+85,31 %", result["answer"])
        self.assertIn("progression est continue", result["answer"])
        self.assertIn("en 2024 (+1,08 %)", result["answer"])
        self.assertIn("en 2025 (+22,58 %)", result["answer"])


class ReportComparisonTests(TestCase):
    def setUp(self):
        for year in (2023, 2024, 2025):
            Document.objects.create(
                year=year,
                title=f"Rapport Financier Annuel {year}",
                document_type=Document.DocumentType.ANNUAL_REPORT,
                language=Document.Language.FRENCH,
                source_url=f"https://example.com/{year}.pdf",
                file_path=f"/tmp/{year}.pdf",
                sha256=str(year).zfill(64),
                status=Document.Status.INGESTED,
            )

    def test_report_comparison_uses_catalog_instead_of_claiming_missing_report(self):
        with patch(
            "documents.views.compare_report_vintages",
            return_value=None,
        ):
            result = _report_comparison_preflight(
                "Pour les données issues du rapport 2025 relatives à 2024, "
                "détecte les écarts avec le rapport 2024."
            )

        self.assertIsNotNone(result)
        self.assertIn("bien indexés", result["answer"])
        self.assertIn("Rapport Financier Annuel 2025", result["answer"])
        self.assertNotIn("ne dispose pas", result["answer"])

    def test_quarterly_release_does_not_replace_missing_annual_report(self):
        Document.objects.create(
            year=2026,
            title="CP - Résultats 1er trimestre 2026",
            document_type=Document.DocumentType.QUARTERLY_RELEASE,
            language=Document.Language.FRENCH,
            source_url="https://example.com/q1-2026.pdf",
            file_path="/tmp/q1-2026.pdf",
            sha256="2026".zfill(64),
            status=Document.Status.INGESTED,
        )

        result = _report_comparison_preflight(
            "Vérifie si le chiffre d'affaires de l'exercice 2025 est identique "
            "dans le rapport 2025 et le rapport 2026."
        )

        self.assertIn("aucun rapport annuel indexé", result["answer"])
        self.assertIn("2026", result["answer"])
        self.assertEqual(result["tool"]["name"], "document_catalog")

    def test_extracts_prior_year_column_from_markdown_table(self):
        chunks = [{
            "page_number": 58,
            "content_text": (
                "| | 31/12/2025 | 31/12/2024 | Var2025Vs2024 |\n"
                "|---|---:|---:|---:|\n"
                "| Chiffres d'affaires | 1 476 348 064 | 1 204 347 601 | 22,6% |\n"
                "| RÉSULTAT D'EXPLOITATION | 219 702 344 | 153 565 401 | 43,1% |"
            ),
        }]

        values = extract_comparative_values(chunks, 2024)

        self.assertEqual(values["revenue"].value, 1_204_347_601)
        self.assertEqual(values["ebit"].value, 153_565_401)
        self.assertEqual(values["revenue"].page, 58)

    def test_extracts_headerless_consolidated_comparative_table(self):
        chunks = [{
            "year": 2023,
            "page_number": 51,
            "section_type": "income_statement",
            "scope": "consolidated",
            "content_text": (
                "| Chiffres d'affaires | 1 116 805 978 | 980 722 582 | 13,9% |\n"
                "|---|---:|---:|---:|\n"
                "| Résultat d'exploitation | 196 353 611 | 163 458 408 | 20,1% |"
            ),
        }]

        values = extract_comparative_values(chunks, 2022)

        self.assertEqual(values["revenue"].value, 980_722_582)
        self.assertEqual(values["revenue"].page, 51)
        self.assertEqual(values["revenue"].source_mode, "qdrant_table")

    def test_consolidated_statement_wins_over_another_report_scope(self):
        chunks = [
            {
                "year": 2023,
                "page_number": 61,
                "section_type": "income_statement",
                "scope": "unknown",
                "content_text": (
                    "| Chiffres d'affaires | 600 000 000 | 500 000 000 |\n"
                    "|---|---:|---:|"
                ),
            },
            {
                "year": 2023,
                "page_number": 51,
                "section_type": "income_statement",
                "scope": "consolidated",
                "content_text": (
                    "| Chiffres d'affaires | 1 116 805 978 | 980 722 582 |\n"
                    "|---|---:|---:|"
                ),
            },
        ]

        values = extract_comparative_values(chunks, 2022, {"revenue"})

        self.assertEqual(values["revenue"].value, 980_722_582)
        self.assertEqual(values["revenue"].page, 51)

    def test_extracts_operating_cash_flow_ocr_alias(self):
        chunks = [{
            "year": 2024,
            "page_number": 72,
            "section_type": "cash_flow",
            "scope": "consolidated",
            "content_text": (
                "| Flux net de trésorerie lié à l'activité | 49 374 099 | 43 500 023 |\n"
                "|---|---:|---:|"
            ),
        }]

        values = extract_comparative_values(chunks, 2023, {"cash_flow"})

        self.assertEqual(values["cash_flow"].value, 43_500_023)
        self.assertEqual(values["cash_flow"].page, 72)

    def test_retains_proforma_only_when_it_is_the_available_comparative_basis(self):
        chunks = [{
            "year": 2022,
            "page_number": 34,
            "section_type": "income_statement",
            "scope": "consolidated",
            "content_text": (
                "| | 31/12/2022 | 31/12/2021 PROFORMA | Variation |\n"
                "|---|---:|---:|---:|\n"
                "| Chiffres d'affaires | 980 722 582 | 812 542 709 | 20,7% |"
            ),
        }]

        values = extract_comparative_values(chunks, 2021)

        self.assertEqual(values["revenue"].value, 812_542_709)
        self.assertEqual(values["revenue"].basis, "proforma")

    @patch("documents.services.agent.report_comparison._retrieve_missing_values")
    @patch("documents.services.agent.report_comparison._table_chunks", return_value=[])
    def test_missing_database_metric_triggers_report_scoped_retrieval(
        self, _mocked_chunks, mocked_retrieval
    ):
        document = Document.objects.get(year=2024)
        mocked_retrieval.return_value = ({
            "revenue": ComparativeValue(
                "revenue", 1_116_805_978, 70, "| CHIFFRES D'AFFAIRES | 1116805978 |",
                source_mode="hybrid_retrieval",
            ),
        }, [])

        values, audit = _values_in_report(document, 2023, {"revenue"})

        mocked_retrieval.assert_called_once_with(document, 2023, {"revenue"})
        self.assertEqual(values["revenue"].value, 1_116_805_978)
        self.assertEqual(audit["hybrid_retrieval"], ["revenue"])
        self.assertEqual(audit["retrieval_attempted"], ["revenue"])

    def test_separates_exercise_from_report_publication_years(self):
        request = parse_report_vintage_request(
            "Vérifie si le chiffre d'affaires de 2023 dans le rapport 2023 "
            "est le même dans le rapport 2024."
        )

        self.assertEqual(request.exercise_year, 2023)
        self.assertEqual(request.older_report_year, 2023)
        self.assertEqual(request.newer_report_year, 2024)

    def test_recognizes_specific_kpi_without_collapsing_to_broader_metric(self):
        metrics = report_metrics_in_question(
            "Compare la marge EBITDA et l'actif circulant de 2024 dans les "
            "rapports 2024 et 2025."
        )

        self.assertEqual(metrics, {"ebitda_margin", "current_assets"})

    def test_supports_exercise_older_than_both_report_vintages(self):
        request = parse_report_vintage_request(
            "Compare le chiffre d'affaires 2022 publié dans le rapport 2023 "
            "avec sa valeur dans le rapport 2024."
        )

        self.assertEqual(request.exercise_year, 2022)
        self.assertEqual(request.older_report_year, 2023)
        self.assertEqual(request.newer_report_year, 2024)

    @patch("documents.views.compare_report_vintages", return_value=None)
    def test_preflight_passes_same_exercise_to_both_report_vintages(self, mocked_compare):
        _report_comparison_preflight(
            "Est-ce que le chiffre d'affaires 2023 est le même dans le rapport "
            "2023 et le rapport 2024 ?"
        )

        mocked_compare.assert_called_once_with(2024, 2023, 2023, {"revenue"})

    @patch("documents.views.compare_report_vintages")
    def test_missing_requested_kpi_is_non_conclusive_not_zero_over_zero(
        self, mocked_compare
    ):
        older = Document.objects.get(year=2023)
        newer = Document.objects.get(year=2024)
        mocked_compare.return_value = {
            "newer_document": newer,
            "older_document": older,
            "exercise_year": 2023,
            "rows": [{
                "metric": "revenue",
                "label": "Chiffre d'affaires",
                "newer_value": 120.0,
                "older_value": 100.0,
                "difference": 20.0,
                "matches": False,
                "newer_page": 20,
                "older_page": 10,
            }],
            "sources": [],
        }

        result = _report_comparison_preflight(
            "Est-ce que le cashflow 2023 est le même dans le rapport 2023 "
            "et le rapport 2024 ?"
        )

        self.assertIn("non concluante", result["answer"])
        self.assertNotIn("0 indicateur", result["answer"])


class ConversationMemoryTests(TestCase):
    def test_server_history_survives_without_browser_payload(self):
        conversation = Conversation.objects.create(title="Analyse CA")
        AgentInteraction.objects.create(
            conversation=conversation,
            question="Quel est le chiffre d'affaires en 2024 ?",
            final_answer="Le chiffre d'affaires est de 1 204,3 M MAD.",
            sources=[{"document_id": 7, "page": 70}],
        )

        history = _conversation_history(conversation, payload_history=[])

        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[1]["role"], "assistant")
        self.assertIn("1 204,3 M MAD", history[1]["content"])
        self.assertEqual(history[1]["sources"][0]["page"], 70)


class SupervisorStateGraphTests(SimpleTestCase):
    @patch(
        "documents.services.agent.agents.supervisor.run_stategraph_multihop_workflow",
        side_effect=RuntimeError("graph unavailable"),
    )
    @patch("documents.services.agent.agents.supervisor.run_multihop_workflow")
    @patch("documents.services.agent.agents.supervisor.USE_STATEGRAPH_MULTIHOP", True)
    def test_legacy_multihop_is_used_when_stategraph_fails(
        self, mocked_legacy, _mocked_stategraph
    ):
        mocked_legacy.return_value = {"answer": "legacy"}

        result = _run_relationship_workflow("question relationnelle")

        self.assertEqual(result["answer"], "legacy")
        mocked_legacy.assert_called_once()

    @patch("documents.services.agent.agents.supervisor.should_use_multihop", return_value=True)
    @patch("documents.services.agent.agents.supervisor._run_relationship_workflow")
    def test_smart_router_returns_stategraph_contract(self, mocked_workflow, _mocked_route):
        mocked_workflow.return_value = {
            "answer": "Réponse StateGraph",
            "sources": [{"document_id": 1, "page": 2}],
            "tools": [{"name": "financial_series_tool", "args": {}}],
            "workflow": {"type": "stategraph_multi_hop"},
            "series": None,
            "chart_choice_needed": False,
        }

        result = SmartRouter().invoke({
            "messages": [{"role": "user", "content": "Compare la dette et la rentabilité"}]
        })

        self.assertEqual(result["messages"][-1].content, "Réponse StateGraph")
        self.assertEqual(result["workflow"]["type"], "stategraph_multi_hop")
        self.assertEqual(result["sources"][0]["page"], 2)

    @patch("documents.services.agent.agents.supervisor._run_relationship_workflow")
    def test_exact_financial_market_question_never_uses_react_agent(self, mocked_workflow):
        mocked_workflow.return_value = {
            "answer": "Réponse structurée",
            "sources": [],
            "tools": [
                {"name": "multi_hop_planner", "args": {}},
                {"name": "financial_series_tool", "args": {}},
                {"name": "market_data_tool", "args": {}},
            ],
            "workflow": {"type": "stategraph_multi_hop"},
            "series": None,
            "chart_choice_needed": False,
        }
        question = (
            "Mets en relation l'évolution du chiffre d'affaires entre 2021 et "
            "2025 avec la valorisation boursière actuelle, sans présenter la "
            "corrélation comme une causalité."
        )

        result = SmartRouter().invoke({
            "messages": [{"role": "user", "content": question}]
        })

        mocked_workflow.assert_called_once_with(question)
        self.assertEqual(result["workflow"]["type"], "stategraph_multi_hop")


class DeterministicStateGraphPlanningTests(SimpleTestCase):
    def test_chart_series_are_aligned_on_common_observed_years(self):
        aligned = _align_comparative_chart_series([
            {"metric": "revenue", "labels": ["2021", "2022", "2023"], "values": [1, 2, 3]},
            {"metric": "ebitda", "labels": ["2022", "2023"], "values": [20, 30]},
        ])

        self.assertEqual(aligned[0]["labels"], ["2022", "2023"])
        self.assertEqual(aligned[0]["values"], [2, 3])
        self.assertEqual(aligned[1]["values"], [20, 30])

    def test_chart_does_not_mix_amounts_and_ratios_on_one_axis(self):
        compatible = _compatible_comparative_chart_series([
            {"metric": "revenue"}, {"metric": "ebitda"},
            {"metric": "roe"}, {"metric": "operating_margin"},
        ])

        self.assertEqual([item["metric"] for item in compatible], ["revenue", "ebitda"])

    @patch(
        "documents.services.agent.state_graph_workflow.legacy.build_multihop_plan",
        side_effect=AssertionError("Le planner LLM ne doit pas être appelé"),
    )
    def test_financial_market_plan_is_built_without_llm(self, mocked_planner):
        question = (
            "Mets en relation l'évolution du chiffre d'affaires entre 2021 et "
            "2025 avec la valorisation boursière actuelle, sans présenter la "
            "corrélation comme une causalité."
        )

        state = _plan_node({"question": question, "results": [], "llm_calls": []})

        mocked_planner.assert_not_called()
        self.assertEqual(state["llm_calls"], [])
        self.assertEqual(
            [step["kind"] for step in state["plan"]["steps"]],
            ["financial_series", "market_snapshot"],
        )
        self.assertEqual(
            state["plan"]["steps"][0]["years"],
            list(range(2021, 2026)),
        )

    @patch(
        "documents.services.agent.state_graph_workflow.legacy.build_multihop_plan",
        side_effect=AssertionError("Le planner LLM ne doit pas être appelé"),
    )
    def test_detailed_report_keeps_kpis_and_outlook_document_steps(self, mocked_planner):
        question = (
            "Génère un rapport PDF détaillé sur HPS entre 2021 et 2025 comprenant "
            "le chiffre d'affaires, l'EBITDA, le résultat net, le ROE et la marge "
            "opérationnelle. Vérifie les perspectives annoncées dans les résultats "
            "ultérieurs et ajoute les graphiques."
        )

        state = _plan_node({"question": question, "results": [], "llm_calls": []})
        steps = state["plan"]["steps"]

        mocked_planner.assert_not_called()
        self.assertEqual(
            {step.get("metric") for step in steps if step["kind"] == "financial_series"},
            {"revenue", "ebitda", "net_income", "roe", "operating_margin"},
        )
        self.assertGreaterEqual(
            sum(step["kind"] == "document_search" for step in steps), 2
        )
        self.assertEqual(state["plan"]["chart"]["chart_type"], "line")
        self.assertEqual(len(state["plan"]["chart"]["colors"]), 5)
