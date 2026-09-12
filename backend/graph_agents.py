import os
import time
from typing import TypedDict, List, Dict, Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

load_dotenv()


class InterviewState(TypedDict):
    resume_text: str
    jd_text: str
    experience_level: str
    round_type: str
    difficulty: str
    interview_duration_minutes: int
    interview_started_at: float
    key_skills: List[str]
    identified_gaps: List[str]
    question_roadmap: List[str]
    current_question_index: int
    current_question: str
    next_action: str
    is_complete: bool
    session_transcript: List[Dict[str, str]]
    scorecard: Dict[str, Any]


# --- LLM: Groq free tier (was Gemini) ---
# openai/gpt-oss-120b: best quality currently on Groq's free tier, supports
# tool-calling (needed for with_structured_output below).
# Swap to "openai/gpt-oss-20b" here if you want faster, lighter turns.
# NOTE: Groq's model lineup changes over time — if this 404s again, run:
#   Invoke-WebRequest -Uri "https://api.groq.com/openai/v1/models" `
#     -Headers @{Authorization="Bearer YOUR_KEY"} -UseBasicParsing
# to see your account's current live list.
llm = ChatGroq(
    model=os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-120b"),
    temperature=0.3,
    api_key=os.getenv("GROQ_API_KEY"),
)


class SkillAnalysisSchema(BaseModel):
    key_skills: List[str] = Field(
        description="Technical skills found in the resume and job description."
    )
    identified_gaps: List[str] = Field(
        description="Important skills, experience, or achievements missing from the resume."
    )


class QuestionRoadmapSchema(BaseModel):
    questions: List[str] = Field(
        description="A flexible interview roadmap with individual questions."
    )


class InterviewDecisionSchema(BaseModel):
    action: Literal["ask_question", "complete_interview"] = Field(
        description="Ask another question only if further interview evidence is required."
    )
    next_question: str = Field(
        default="",
        description=(
            "MUST start with a short, varied, natural human reaction to the "
            "candidate's last answer (2-6 words, e.g. 'Got it,' / 'Hmm, "
            "okay.' / 'That's interesting —' / 'Right, understood.'), "
            "IMMEDIATELY followed by the actual next question. Never output "
            "just the question alone with no reaction. Empty only when "
            "completing the interview."
        ),
    )
    coverage_summary: str = Field(
        description="What has been assessed and what still needs to be assessed."
    )


class ScorecardSchema(BaseModel):
    overall_score: int = Field(
        ge=0,
        le=100,
        description="Fair overall interview score from 0 to 100.",
    )
    technical_feedback: str
    communication_feedback: str
    strengths: List[str]
    weaknesses: List[str]
    actionable_tips: List[str]


# ChatGroq supports .with_structured_output(). We use method="json_mode"
# instead of the default forced tool-calling — some Groq-hosted models
# (like openai/gpt-oss-120b) don't reliably format their output as a
# proper tool call, causing a "tool_use_failed" error. JSON mode just asks
# the model to write valid JSON directly, which is more broadly supported.
analyst_llm = llm.with_structured_output(SkillAnalysisSchema, method="json_mode")
roadmap_llm = llm.with_structured_output(QuestionRoadmapSchema, method="json_mode")
decision_llm = llm.with_structured_output(InterviewDecisionSchema, method="json_mode")
evaluator_llm = llm.with_structured_output(ScorecardSchema, method="json_mode")


def analyst_node(state: InterviewState) -> Dict[str, Any]:
    prompt = f"""
You are an expert recruiter and hiring manager.

Analyze the candidate resume against the job description.

Candidate experience level: {state.get("experience_level", "Fresher")}
Interview round: {state.get("round_type", "Technical")}

Resume:
{state.get("resume_text", "")}

Job description:
{state.get("jd_text", "")}

Extract important technical skills and identify important gaps between
the candidate profile and job requirements.

Respond with valid JSON only, in exactly this shape:
{{"key_skills": ["skill1", "skill2", ...], "identified_gaps": ["gap1", "gap2", ...]}}
"""

    analysis = analyst_llm.invoke([HumanMessage(content=prompt)])

    return {
        "key_skills": analysis.key_skills,
        "identified_gaps": analysis.identified_gaps,
    }


def question_generator_node(state: InterviewState) -> Dict[str, Any]:
    skills = ", ".join(state.get("key_skills", [])) or "general technical fundamentals"
    gaps = ", ".join(state.get("identified_gaps", [])) or "no major gaps identified"

    experience = state.get("experience_level", "Fresher")
    round_type = state.get("round_type", "Technical")
    difficulty = state.get("difficulty", "Medium")

    prompt = f"""
You are a professional mock interviewer.

Create an initial interview roadmap with an opening question and the most
important skills, projects, and gaps to explore. The live interviewer may
ask follow-up questions or extend the roadmap depending on the candidate's answers.

Candidate level: {experience}
Interview round: {round_type}
Difficulty: {difficulty}
Key skills: {skills}
Areas to probe: {gaps}

Rules:
- Return clear individual questions, with one complete question per item.
- Begin with a friendly background or project question.
- Include questions that assess the candidate's strongest skills and gaps.
- The roadmap is a guide, not a fixed question limit.
- The live interviewer can go deeper when an answer is vague, generic, or incomplete.
- For Technical rounds, include concepts, project decisions, debugging,
  implementation details, performance, trade-offs, or system design where appropriate.
- For HR rounds, include behavioral, situational, communication, and culture-fit questions.
- Do not include answers, headings, or explanations.

Respond with valid JSON only, in exactly this shape:
{{"questions": ["question 1", "question 2", ...]}}
"""

    roadmap_result = roadmap_llm.invoke([HumanMessage(content=prompt)])
    questions = roadmap_result.questions

    first_question = (
        questions[0]
        if questions
        else "Please introduce yourself and describe a project you are proud of."
    )

    return {
        "question_roadmap": questions,
        "current_question_index": 0,
        "current_question": first_question,
        "next_action": "ask_question",
        "is_complete": False,
    }


def evaluation_node(state: InterviewState) -> Dict[str, Any]:
    transcript = state.get("session_transcript", [])

    transcript_text = "\n".join(
        f"{item.get('role', 'candidate').upper()}: {item.get('text', '')}"
        for item in transcript
    )

    candidate_turns = [t for t in transcript if t.get("role") == "candidate"]

    prompt = f"""
You are a strict, fair senior interviewer creating a post-interview scorecard.

Candidate level: {state.get("experience_level", "Fresher")}
Interview round: {state.get("round_type", "Technical")}

Interview transcript (this is the ONLY evidence you may use):
{transcript_text}

CRITICAL RULES — read carefully:
- Base your evaluation STRICTLY and ONLY on what the candidate literally said
  in the transcript above. Do not assume, infer, or credit knowledge of any
  skill, tool, or concept the candidate did not explicitly discuss in their
  own answers, even if it appears in a "key skills" list elsewhere.
- If the candidate gave short, vague, or "I don't know" answers, this MUST
  be reflected as a low score and named explicitly as a weakness — do not
  soften this into generic positive feedback.
- If there are very few candidate turns ({len(candidate_turns)} candidate
  answer(s) here), state directly in technical_feedback that the interview
  was too short/thin to fully assess the candidate, rather than inventing
  detail to fill the gap.
- Do not mention any specific technology, pattern, or concept (e.g.
  "Pydantic", "JWT", "async handling") unless the candidate's own words in
  the transcript actually reference it.
- It is correct and expected to give a low overall_score for a short or
  weak interview. Do not default to a "generous" middle score.

Evaluate technical knowledge, practical depth, problem solving,
communication clarity, and confidence — based only on the transcript.

Respond with valid JSON only, in exactly this shape:
{{"overall_score": 0-100, "technical_feedback": "...", "communication_feedback": "...",
"strengths": ["..."], "weaknesses": ["..."], "actionable_tips": ["..."]}}
"""

    scorecard = evaluator_llm.invoke([HumanMessage(content=prompt)])

    return {
        "scorecard": {
            "overall_score": scorecard.overall_score,
            "technical_feedback": scorecard.technical_feedback,
            "communication_feedback": scorecard.communication_feedback,
            "strengths": scorecard.strengths,
            "weaknesses": scorecard.weaknesses,
            "actionable_tips": scorecard.actionable_tips,
        },
        "current_question": "",
        "next_action": "complete_interview",
        "is_complete": True,
    }


def _is_unclear_answer(text: str) -> bool:
    """
    Heuristic check for a vague, non-answer, or 'I don't know' response.
    Used to detect when the interviewer is stuck on an exhausted topic.
    """
    normalized = text.strip().lower()
    if len(normalized.split()) <= 5:
        return True
    unclear_phrases = [
        "don't know", "dont know", "do not know", "not sure",
        "no idea", "i don't", "haven't", "have not used",
        "did not use", "didn't use", "not used",
    ]
    return any(phrase in normalized for phrase in unclear_phrases)


def _consecutive_unclear_streak(transcript: List[Dict[str, str]]) -> int:
    """Count how many of the most recent candidate answers, in a row, were unclear."""
    candidate_answers = [t.get("text", "") for t in transcript if t.get("role") == "candidate"]
    streak = 0
    for answer in reversed(candidate_answers):
        if _is_unclear_answer(answer):
            streak += 1
        else:
            break
    return streak


def run_interview_turn(
    state: InterviewState,
    user_answer: str,
) -> Dict[str, Any]:
    """
    Call this after every completed candidate voice answer.

    The function decides whether to:
    - ask a deeper follow-up,
    - move naturally to another subject,
    - or complete the interview and generate the scorecard.
    """

    transcript = list(state.get("session_transcript", []))
    transcript.append({"role": "candidate", "text": user_answer})

    started_at = state.get("interview_started_at", time.time())
    duration_minutes = state.get("interview_duration_minutes", 10)
    elapsed_minutes = (time.time() - started_at) / 60

    updated_state = dict(state)
    updated_state["session_transcript"] = transcript
    updated_state["current_question_index"] = (
        state.get("current_question_index", 0) + 1
    )
    updated_state["interview_started_at"] = started_at

    # The selected duration is the final safety limit.
    if elapsed_minutes >= duration_minutes:
        evaluation_result = evaluation_node(updated_state)

        return {
            **evaluation_result,
            "session_transcript": transcript,
            "current_question_index": updated_state["current_question_index"],
            "interview_started_at": started_at,
        }

    transcript_text = "\n".join(
        f"{item.get('role', 'candidate').upper()}: {item.get('text', '')}"
        for item in transcript
    )

    roadmap = "\n".join(
        f"- {question}" for question in state.get("question_roadmap", [])
    )

    unclear_streak = _consecutive_unclear_streak(transcript)
    if unclear_streak >= 2:
        pivot_directive = f"""
CRITICAL — READ THIS FIRST:
The candidate has given {unclear_streak} unclear, vague, or "I don't know"
answers IN A ROW. This topic is exhausted — the candidate does not have
knowledge here. You MUST switch to a GENUINELY DIFFERENT project or skill
area, not just a different sub-topic of the same subject.
IMPORTANT: deployment/production topics like FastAPI serving, monitoring,
CI/CD, and Kubernetes all count as THE SAME general area — moving between
them is NOT a real pivot if the candidate already said they don't know
FastAPI. A real pivot means picking an entirely different named project
or skill from the candidate's roadmap/key skills (e.g. a different
project they built, a different core skill like computer vision or model
architecture, not another flavor of "how would you deploy/monitor this").
If every distinct project/skill area has already been thoroughly covered
or exhausted this way, set action to "complete_interview" instead of
asking anything further.
"""
    else:
        pivot_directive = ""

    prompt = f"""
You are an experienced human interviewer conducting a realistic mock interview.

Candidate level: {state.get("experience_level", "Fresher")}
Interview round: {state.get("round_type", "Technical")}
Difficulty: {state.get("difficulty", "Medium")}
Selected interview duration: {duration_minutes} minutes
Elapsed interview time: {elapsed_minutes:.1f} minutes

Candidate skills:
{", ".join(state.get("key_skills", []))}

Gaps to assess:
{", ".join(state.get("identified_gaps", []))}

Initial roadmap:
{roadmap}

Complete interview transcript:
{transcript_text}
{pivot_directive}
Decide what a skilled human interviewer should do next.

Rules:
- End the interview early if enough high-quality evidence has been gathered
  to create a fair, meaningful scorecard.
- Continue if important skills, project ownership, technical depth,
  problem-solving ability, or communication still need assessment.
- Ask one focused follow-up when an answer is vague, generic, incomplete,
  inconsistent, or lacks important technical detail — but NEVER more than
  one follow-up on the same narrow sub-topic before moving on.
- Do not keep interrogating the candidate on the same topic.
- If the candidate gave a clear, detailed, technically correct answer,
  move naturally to a new relevant skill, project, or gap.
- Do not end only because a particular number of questions was asked.
- The interview will automatically end at the selected duration.

Sound like a real human interviewer, not a question-dispensing script.
"next_question" MUST always start with a brief natural reaction before
the question itself. Examples of the exact format required:
- "Got it, that makes sense. How did you handle chunking in that pipeline?"
- "Hmm, okay. Let's shift gears — tell me about a different project you've built."
- "That's interesting — what made you choose that approach?"
- "Right, understood. What about your experience with computer vision?"
Never output a question with no reaction attached. Vary the reaction
every time — do not reuse the same one twice in a row. Match tone to the
answer's actual quality — neutral/brief for a weak or "I don't know"
answer, genuine warmth only for a strong one.

Respond with valid JSON only, in exactly this shape:
{{"action": "ask_question" or "complete_interview", "next_question": "...", "coverage_summary": "..."}}
"""

    decision = decision_llm.invoke([HumanMessage(content=prompt)])

    if decision.action == "complete_interview":
        evaluation_result = evaluation_node(updated_state)

        return {
            **evaluation_result,
            "session_transcript": transcript,
            "current_question_index": updated_state["current_question_index"],
            "interview_started_at": started_at,
        }

    next_question = decision.next_question.strip()

    if not next_question:
        next_question = (
            "Could you explain your approach in more detail with a practical example?"
        )

    transcript.append({"role": "interviewer", "text": next_question})

    return {
        "session_transcript": transcript,
        "current_question_index": updated_state["current_question_index"],
        "current_question": next_question,
        "next_action": "ask_question",
        "is_complete": False,
        "interview_started_at": started_at,
    }


workflow = StateGraph(InterviewState)

workflow.add_node("analyst_agent", analyst_node)
workflow.add_node("question_generator_agent", question_generator_node)

workflow.set_entry_point("analyst_agent")
workflow.add_edge("analyst_agent", "question_generator_agent")
workflow.add_edge("question_generator_agent", END)

compiled_graph = workflow.compile()