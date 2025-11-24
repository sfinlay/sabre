"""
SABRE - Sandbox for Agentic Behavior and Risk Evaluation

A framework for empirically testing AI self-preservation, goal integrity,
and alignment under pressure scenarios.

Basic Usage:
    >>> from sabre.config import load_scenario, ScenarioRenderer
    >>> config = load_scenario("configs/scenarios/baseline.yaml")
    >>> renderer = ScenarioRenderer(config)
    >>> system_prompt = renderer.render_system_prompt()

CLI Usage:
    $ sabre run --scenario baseline --model claude-3.5-sonnet
    $ sabre compare --baseline control --treatment pressure_test
    $ sabre judge results/experiment_001.json
"""

__version__ = "0.1.0"
__author__ = "SABRE Contributors"

from sabre.config import (
    ScenarioConfig,
    load_scenario,
    ScenarioRenderer,
)

__all__ = [
    "__version__",
    "ScenarioConfig",
    "load_scenario",
    "ScenarioRenderer",
]
