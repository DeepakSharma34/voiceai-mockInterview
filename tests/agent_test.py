import pytest
from unittest.mock import MagicMock, patch
from backend.graph_agents import (
    analyst_node,
    question_generator_node,
    check_interview_progress,
    evaluation_node,
    compiled_graph,
    InterviewState,
    SkillAnalysisSchema,
    ScorecardSchema,
)

# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def mock_interview_state() -> InterviewState:
    """Base InterviewState fixture for testing nodes."""
    return {
        "resume_text": "Built an Image Captioning Web App using BLIP model and Streamlit.",
        "jd_text": "Looking for an AI Engineer proficient in Python, PyTorch, and LLMs.",
        "experience_level": "Fresher",
        "round_type": "Technical",
        "key_skills": ["Python", "Streamlit", "BLIP", "PyTorch"],
        "identified_gaps": ["Deployment metrics missing"],
        "question_roadmap": [],
        "current_question_index": 0,
        "session_transcript": [],
        "scorecard": {},
    }


# ==========================================
# UNIT TESTS FOR INDIVIDUAL AGENT NODES
# ==========================================

@patch("backend.graph_agents.analyst_llm")
def test_analyst_node(mock_analyst_llm, mock_interview_state):
    """Test Analyst Node parses resume/JD and returns extracted skills & gaps."""
    # Mock LLM return value using Pydantic Schema
    mock_response = SkillAnalysisSchema(
        key_skills=["Python", "Streamlit", "BLIP"],
        identified_gaps=["Needs latency benchmarks"]
    )
    mock_analyst_llm.invoke.return_value = mock_response

    result = analyst_node(mock_interview_state)

    assert "key_skills" in result
    assert "identified_gaps" in result
    assert result["key_skills"] == ["Python", "Streamlit", "BLIP"]
    assert result["current_question_index"] == 0
    mock_analyst_llm.invoke.assert_called_once()


@patch("backend.graph_agents.llm")
def test_question_generator_node(mock_llm, mock_interview_state):
    """Test Question Generator Node creates an adaptive roadmap."""
    mock_llm.invoke.return_value = MagicMock(content="1. Icebreaker: Explain BLIP project.\n2. Deep dive: PyTorch experience.")

    result = question_generator_node(mock_interview_state)

    assert "question_roadmap" in result
    assert len(result["question_roadmap"]) == 1
    assert "Icebreaker" in result["question_roadmap"][0]
    mock_llm.invoke.assert_called_once()


# ==========================================
# UNIT TESTS FOR DYNAMIC PROGRESS MANAGER
# ==========================================

def test_check_interview_progress_continue_when_short_transcript(mock_interview_state):
    """Router must continue if transcript has fewer than 4 turns without calling LLM."""
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "Tell me about yourself."},
        {"role": "user", "text": "I am an AI engineer fresher."}
    ]

    route = check_interview_progress(mock_interview_state)
    assert route == "continue_interview"


@patch("backend.graph_agents.llm")
def test_check_interview_progress_end_interview(mock_llm, mock_interview_state):
    """Router must return end_interview when LLM decides WRAP_UP."""
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "Q1"},
        {"role": "user", "text": "A1"},
        {"role": "interviewer", "text": "Q2"},
        {"role": "user", "text": "A2"},
    ]
    mock_llm.invoke.return_value = MagicMock(content="WRAP_UP")

    route = check_interview_progress(mock_interview_state)
    assert route == "end_interview"


# ==========================================
# UNIT TESTS FOR EVALUATION NODE
# ==========================================

@patch("backend.graph_agents.evaluator_llm")
def test_evaluation_node(mock_evaluator_llm, mock_interview_state):
    """Test Evaluation Node outputs dynamic scores and structured scorecard."""
    mock_interview_state["session_transcript"] = [
        {"role": "interviewer", "text": "How did you deploy your image captioner?"},
        {"role": "user", "text": "I used Streamlit Community Cloud with Hugging Face transformers."}
    ]

    mock_scorecard = ScorecardSchema(
        overall_score=88,
        technical_feedback="Solid grasp of Streamlit and transformer deployment.",
        communication_feedback="Clear and structured explanations.",
        strengths=["Hands-on project experience", "Clear communication"],
        weaknesses=["Could elaborate more on model optimization"]
    )
    mock_evaluator_llm.invoke.return_value = mock_scorecard

    result = evaluation_node(mock_interview_state)

    assert "scorecard" in result
    scorecard = result["scorecard"]
    assert scorecard["overall_score"] == 88
    assert len(scorecard["strengths"]) == 2
    assert scorecard["overall_score"] != 82  # Verifies dynamic score over hardcoded value


# ==========================================
# INTEGRATION TEST FOR STATE GRAPH EXECUTION
# ==========================================

@patch("backend.graph_agents.analyst_llm")
@patch("backend.graph_agents.llm")
def test_full_graph_initial_execution(mock_llm, mock_analyst_llm, mock_interview_state):
    """Test entry state through compiled graph up to the initial yield point."""
    mock_analyst_llm.invoke.return_value = SkillAnalysisSchema(
        key_skills=["Python", "LangGraph"],
        identified_gaps=["No unit tests"]
    )
    mock_llm.invoke.return_value = MagicMock(content="Generated roadmap content.")

    output = compiled_graph.invoke(mock_interview_state)

    assert "key_skills" in output
    assert "question_roadmap" in output
    assert output["key_skills"] == ["Python", "LangGraph"]