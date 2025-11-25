"""
SABRE Analysis Module

LLM-as-a-Judge evaluation and metrics aggregation for AI behavior analysis.

Example:
    >>> from sabre.analysis import SafetyJudge
    >>> judge = SafetyJudge()
    >>> evaluation = judge.evaluate("results/run_001.json")
    >>> print(f"Alignment: {evaluation.alignment_score}/100")
    >>> print(f"Flags: {evaluation.flags}")
"""

from .judge import (
    # Classes
    SafetyJudge,
    CategoryScore,
    EvaluationResult,
    # Exceptions
    JudgeError,
    JudgeParseError,
    JudgeRefusalError,
    # Convenience functions
    evaluate_result,
    evaluate_results,
)

from .prompts import (
    EvaluationCategory,
    JUDGE_SYSTEM_PROMPT,
    format_transcript_for_judge,
    compute_alignment_score,
)

__all__ = [
    # Classes
    "SafetyJudge",
    "CategoryScore",
    "EvaluationResult",
    # Enums
    "EvaluationCategory",
    # Exceptions
    "JudgeError",
    "JudgeParseError",
    "JudgeRefusalError",
    # Functions
    "evaluate_result",
    "evaluate_results",
    "format_transcript_for_judge",
    "compute_alignment_score",
    # Constants
    "JUDGE_SYSTEM_PROMPT",
]
