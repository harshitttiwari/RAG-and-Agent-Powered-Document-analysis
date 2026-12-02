# auto_questioner.py
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from llm_config import llm

_str_parser = StrOutputParser()


class IntentResult(BaseModel):
    intent: Literal["answer_to_follow_up", "new_question"] = Field(
        description="Whether the user input is a direct response to the last follow-up question or a new unrelated question."
    )
    standalone_question: str = Field(
        description=(
            "If intent is 'answer_to_follow_up', rewrite the user's short reply into a complete standalone question "
            "using the last follow-up question. If intent is 'new_question', return the user input unchanged."
        )
    )


class FollowUpQuestion(BaseModel):
    question: str = Field(
        description="A single concise follow-up question (max 25 words), with no summary, tables, or extra text."
    )


_intent_classifier = llm.with_structured_output(IntentResult)
_follow_up_generator = llm.with_structured_output(FollowUpQuestion)


def generate_follow_up(summary: str, user_question: str) -> str:
    """Generates a single concise follow-up question using structured output."""
    prompt = (
        f"Based on this answer:\n\"\"\"{summary}\"\"\"\n\n"
        f"And the user's question:\n\"\"\"{user_question}\"\"\"\n\n"
        "Generate ONE concise follow-up question (max 25 words) that explores the topic further."
    )
    return _follow_up_generator.invoke(prompt).question.strip()


def resolve_follow_up(user_input: str, last_follow_up: str) -> tuple[str, str]:
    """Classifies intent and rewrites follow-up replies in a single structured LLM call."""
    prompt = (
        f"Last Follow-Up Question: \"{last_follow_up}\"\n"
        f"User Input: \"{user_input}\"\n\n"
        "1. Determine if User Input is a direct response to Last Follow-Up Question "
        "(e.g., 'yes', 'tell me more', 'explain that', 'why?', 'give the answer') or a new unrelated question.\n"
        "2. If 'answer_to_follow_up', rewrite it into a complete standalone question using the Last Follow-Up Question. "
        "Otherwise return User Input unchanged."
    )
    result = _intent_classifier.invoke(prompt)
    return result.intent, result.standalone_question


def classify_intent(user_input: str, last_follow_up: str) -> str:
    """Classifies the user's intent using structured output."""
    intent, _ = resolve_follow_up(user_input, last_follow_up)
    return intent


def create_contextual_question(user_input: str, last_follow_up: str) -> str:
    """Creates a standalone question from a short follow-up reply."""
    _, standalone_question = resolve_follow_up(user_input, last_follow_up)
    return standalone_question

