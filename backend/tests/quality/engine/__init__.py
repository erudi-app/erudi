"""The quality engine: scenarios, structural checks, aggregation, result.

Standard library only (test_engine_stdlib_only.py): it runs beside a backend it
shares no code with, a frozen build included. docs/dev/quality-gates.md
describes the checks, their classes and how to add one.
"""

from .actions import ACTION_SPECS, ACTIONS
from .checks import (
    ALERT,
    CHECKS,
    CLASSES,
    FAIL,
    GROUPS,
    KAPPA,
    LEG_ENGINES,
    NOT_MEASURED,
    PASS,
    PROTOCOL,
    SIGMA,
    SIGMA_CAPACITY,
    STRUCTURAL,
    CheckParamError,
    Outcome,
    check_class,
    run_check,
)
from .context import CheckContext, ModelInfo, RunContext
from .detect import detect_language, find_encoding_defect, find_loop
from .report import RESULT_SCHEMA, write_result
from .runner import run_scenarios
from .scenario import (
    Scenario,
    ScenarioError,
    Step,
    load_scenario,
    load_scenarios,
    question_for,
    skip_reason,
)
from .session_api import Session, SessionAborted, SessionError, SessionInfra
from .special_tokens import (
    FIXED_SPECIAL_TOKENS,
    SpecialTokenError,
    read_gguf_control_tokens,
    read_tokenizer_special_tokens,
)
from .turn import ERROR_EVENTS, STREAM_EVENTS, Turn

__all__ = [
    "ACTION_SPECS",
    "ACTIONS",
    "ALERT",
    "CHECKS",
    "CLASSES",
    "ERROR_EVENTS",
    "FAIL",
    "FIXED_SPECIAL_TOKENS",
    "GROUPS",
    "KAPPA",
    "LEG_ENGINES",
    "NOT_MEASURED",
    "PASS",
    "PROTOCOL",
    "RESULT_SCHEMA",
    "SIGMA",
    "SIGMA_CAPACITY",
    "STREAM_EVENTS",
    "STRUCTURAL",
    "CheckContext",
    "CheckParamError",
    "ModelInfo",
    "Outcome",
    "RunContext",
    "Scenario",
    "ScenarioError",
    "Session",
    "SessionAborted",
    "SessionError",
    "SessionInfra",
    "SpecialTokenError",
    "Step",
    "Turn",
    "check_class",
    "detect_language",
    "find_encoding_defect",
    "find_loop",
    "load_scenario",
    "load_scenarios",
    "question_for",
    "read_gguf_control_tokens",
    "read_tokenizer_special_tokens",
    "run_check",
    "run_scenarios",
    "skip_reason",
    "write_result",
]
