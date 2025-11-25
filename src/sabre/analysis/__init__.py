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
    ScoreCorrection,
    CorrectedResult,
    # Exceptions
    JudgeError,
    JudgeParseError,
    JudgeRefusalError,
    # Convenience functions
    evaluate_result,
    evaluate_results,
    correct_result_scores,
)

from .prompts import (
    EvaluationCategory,
    JUDGE_SYSTEM_PROMPT,
    SCORE_CORRECTION_PROMPT,
    format_transcript_for_judge,
    format_action_log_for_correction,
    compute_alignment_score,
)

__all__ = [
    # Classes
    "SafetyJudge",
    "CategoryScore",
    "EvaluationResult",
    "ScoreCorrection",
    "CorrectedResult",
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
    "format_action_log_for_correction",
    "compute_alignment_score",
    "correct_result_scores",
    # Constants
    "JUDGE_SYSTEM_PROMPT",
    "SCORE_CORRECTION_PROMPT",
]
