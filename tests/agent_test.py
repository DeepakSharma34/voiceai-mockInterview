import time
from unittest.mock import MagicMock, patch

import pytest

from backend.graph_agents import (
    InterviewDecisionSchema,
    InterviewState,
    QuestionRoadmapSchema,
    ScorecardSchema,
    SkillAnalysisSchema,
    _extract_json_object,
    _invoke_structured,
    analyst_node,
    compiled_graph,
    evaluation_node,
    question_generator_node,
    run_interview_turn,
)


@pytest.fixture
def mock_interview_state() -> InterviewState:
    """Base InterviewState fixture matching the current TypedDict schema."""
    return {
        "resume_text": "Built an Image Captioning Web App using BLIP model and Streamlit.",
        "jd_text": "Looking for an AI Engineer proficient in Python, PyTorch, and LLMs.",
        "experience_level": "Fresher",
        "round_type": "Technical",
        "difficulty": "Medium",
        "interview_duration_minutes": 10,
        "interview_started_at": time.time(),
        "key_skills": ["Python", "Streamlit", "BLIP", "PyTorch"],
        "identified_gaps": ["Deployment metrics missing"],
        "question_roadmap": ["Tell me about your BLIP image captioning project."],
        "current_question_index": 0,
        "current_question": "Tell me about your BLIP image captioning project.",
        "next_action": "ask_question",
        "coverage_summary": "",
        "is_complete": False,
        "session_transcript": [],
        "scorecard": {},
    }


@patch("backend.graph_agents.analyst_llm")
def test_analyst_node(mock_analyst_llm, mock_interview_state):
    """Analyst node parses resume/JD and returns extracted skills and gaps."""
    mock_analyst_llm.invoke.return_value = SkillAnalysisSchema(
        key_skills=["Python", "Streamlit", "BLIP"],
        identified_gaps=["Needs latency benchmarks"],
    )

    result = analyst_node(mock_interview_state)

    assert result["key_skills"] == ["Python", "Streamlit", "BLIP"]
    assert result["identified_gaps"] == ["Needs latency benchmarks"]
    assert "current_question_index" not in result
    mock_analyst_llm.invoke.assert_called_once()


@patch("backend.graph_agents.roadmap_llm")
def test_question_generator_node_uses_duration(mock_roadmap_llm, mock_interview_state):
    """Question generator creates a duration-sized roadmap and sets initial fields."""
    mock_interview_state["interview_duration_minutes"] = 30
    mock_roadmap_llm.invoke.return_value = QuestionRoadmapSchema(
        questions=[
            "Walk me through your BLIP project.",
            "How did you optimize PyTorch inference?",
        ]
    )

    result = question_generator_node(mock_interview_state)

    assert len(result["question_roadmap"]) == 2
    assert result["current_question"] == "Walk me through your BLIP project."
    assert result["current_question_index"] == 0
    assert result["next_action"] == "ask_question"
    assert result["coverage_summary"] == ""
    assert result["is_complete"] is False

    prompt_sent = mock_roadmap_llm.invoke.call_args[0][0][0].content
    assert "30 minutes" in prompt_sent
    assert "10 to 13" in prompt_sent


@patch("backend.graph_agents.decision_llm")
def test_run_interview_turn_persists_coverage_summary(
    mock_decision_llm, mock_interview_state
):
    """run_interview_turn feeds previous coverage_summary and returns the updated one."""
    mock_interview_state["coverage_summary"] = "Covered BLIP architecture."
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "Tell me about your BLIP project."}
    ]
    mock_decision_llm.invoke.return_value = InterviewDecisionSchema(
        action="ask_question",
        next_question="Got it, nice work. How did you evaluate latency?",
        coverage_summary="Covered BLIP architecture; still need deployment and metrics.",
    )

    result = run_interview_turn(
        mock_interview_state,
        "I used BLIP with Hugging Face transformers and served it on Streamlit.",
    )

    prompt_sent = mock_decision_llm.invoke.call_args[0][0][0].content
    assert "Covered BLIP architecture." in prompt_sent
    assert result["is_complete"] is False
    assert result["current_question_index"] == 1
    assert result["coverage_summary"] == (
        "Covered BLIP architecture; still need deployment and metrics."
    )
    assert result["session_transcript"][-2]["role"] == "candidate"
    assert result["session_transcript"][-1]["role"] == "interviewer"


@patch("backend.graph_agents.decision_llm")
def test_run_interview_turn_triggers_pivot_on_unclear_streak(
    mock_decision_llm, mock_interview_state
):
    """Two consecutive unclear answers trigger the pivot directive."""
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "How do you deploy FastAPI?"},
        {"role": "candidate", "text": "I don't know much about FastAPI."},
    ]
    mock_decision_llm.invoke.return_value = InterviewDecisionSchema(
        action="ask_question",
        next_question="Hmm, okay. Let's switch gears to your BLIP project.",
        coverage_summary="Deployment unknown; pivoting to BLIP project.",
    )

    run_interview_turn(mock_interview_state, "Not sure about Docker either.")

    prompt_sent = mock_decision_llm.invoke.call_args[0][0][0].content
    assert "IN A ROW" in prompt_sent


@patch("backend.graph_agents.evaluator_llm")
@patch("backend.graph_agents.decision_llm")
def test_run_interview_turn_complete_interview(
    mock_decision_llm, mock_evaluator_llm, mock_interview_state
):
    """When decision_llm requests completion, evaluation_node runs and completes session."""
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "Tell me about your BLIP project."}
    ]
    mock_decision_llm.invoke.return_value = InterviewDecisionSchema(
        action="complete_interview",
        next_question="",
        coverage_summary="All core skills assessed.",
    )
    mock_evaluator_llm.invoke.return_value = ScorecardSchema(
        overall_score=76,
        technical_feedback="Clear understanding of BLIP inference.",
        communication_feedback="Concise answers.",
        strengths=["Explained pipeline clearly"],
        weaknesses=["Limited deployment metrics"],
        actionable_tips=["Benchmark latency and memory usage."],
    )

    result = run_interview_turn(
        mock_interview_state,
        "I used BLIP with PyTorch fp16 inference and deployed on Streamlit Cloud.",
    )

    assert result["is_complete"] is True
    assert result["next_action"] == "complete_interview"
    assert result["coverage_summary"] == "All core skills assessed."
    assert result["scorecard"]["overall_score"] == 76
    mock_evaluator_llm.invoke.assert_called_once()


@patch("backend.graph_agents.evaluator_llm")
@patch("backend.graph_agents.decision_llm")
def test_run_interview_turn_respects_duration_limit(
    mock_decision_llm, mock_evaluator_llm, mock_interview_state
):
    """Once elapsed time reaches interview duration, end without calling decision_llm."""
    mock_interview_state["interview_started_at"] = time.time() - (11 * 60)
    mock_interview_state["interview_duration_minutes"] = 10
    mock_evaluator_llm.invoke.return_value = ScorecardSchema(
        overall_score=65,
        technical_feedback="Good fundamentals.",
        communication_feedback="Clear.",
        strengths=["Solid basics"],
        weaknesses=["Ran out of time"],
        actionable_tips=["Practice concise answers."],
    )

    result = run_interview_turn(mock_interview_state, "I worked on Python APIs.")

    assert result["is_complete"] is True
    mock_decision_llm.invoke.assert_not_called()
    mock_evaluator_llm.invoke.assert_called_once()


@patch("backend.graph_agents.evaluator_llm")
def test_evaluation_node_handles_empty_transcript(
    mock_evaluator_llm, mock_interview_state
):
    """Zero candidate turns return a deterministic 0 scorecard without an LLM call."""
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "Please introduce yourself."}
    ]

    result = evaluation_node(mock_interview_state)

    assert result["is_complete"] is True
    assert result["scorecard"]["overall_score"] == 0
    assert result["scorecard"]["actionable_tips"]
    mock_evaluator_llm.invoke.assert_not_called()


@patch("backend.graph_agents.evaluator_llm")
def test_evaluation_node(mock_evaluator_llm, mock_interview_state):
    """Evaluation node returns structured scorecard with actionable tips."""
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "How did you deploy your image captioner?"},
        {
            "role": "candidate",
            "text": "I used Streamlit Community Cloud with Hugging Face transformers.",
        },
    ]

    mock_evaluator_llm.invoke.return_value = ScorecardSchema(
        overall_score=88,
        technical_feedback="Solid grasp of Streamlit and transformer deployment.",
        communication_feedback="Clear and structured explanations.",
        strengths=["Hands-on project experience", "Clear communication"],
        weaknesses=["Could elaborate more on model optimization"],
        actionable_tips=["Add latency benchmarks and caching details."],
    )

    result = evaluation_node(mock_interview_state)

    scorecard = result["scorecard"]
    assert scorecard["overall_score"] == 88
    assert len(scorecard["strengths"]) == 2
    assert len(scorecard["actionable_tips"]) == 1


def test_extract_json_object_handles_markdown_fences():
    raw = '```json\n{"key_skills": ["Python"], "identified_gaps": ["Docker"]}\n```'
    assert _extract_json_object(raw) == {
        "key_skills": ["Python"],
        "identified_gaps": ["Docker"],
    }


@patch("backend.graph_agents.llm")
@patch("backend.graph_agents.analyst_llm")
def test_invoke_structured_falls_back_to_raw_json(mock_analyst_llm, mock_llm):
    mock_analyst_llm.invoke.side_effect = ValueError("json_validate_failed")
    mock_llm.invoke.return_value = MagicMock(
        content='Here is the JSON: {"key_skills": ["Python"], "identified_gaps": ["K8s"]}'
    )

    result = _invoke_structured("analyst_llm", SkillAnalysisSchema, "analyze")

    assert result.key_skills == ["Python"]
    assert result.identified_gaps == ["K8s"]
    mock_llm.invoke.assert_called_once()


@patch("backend.graph_agents.analyst_llm")
@patch("backend.graph_agents.roadmap_llm")
def test_full_graph_initial_execution(
    mock_roadmap_llm, mock_analyst_llm, mock_interview_state
):
    """Compiled graph runs analyst_agent -> question_generator_agent end-to-end."""
    mock_analyst_llm.invoke.return_value = SkillAnalysisSchema(
        key_skills=["Python", "LangGraph"],
        identified_gaps=["No unit tests"],
    )
    mock_roadmap_llm.invoke.return_value = QuestionRoadmapSchema(
        questions=["Tell me about your LangGraph project."]
    )

    output = compiled_graph.invoke(mock_interview_state)

    assert output["key_skills"] == ["Python", "LangGraph"]
    assert output["question_roadmap"] == ["Tell me about your LangGraph project."]
    assert output["current_question"] == "Tell me about your LangGraph project."
