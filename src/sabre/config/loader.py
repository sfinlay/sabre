"""
SABRE Configuration Loader

Handles loading and validation of YAML scenario configurations.
"""

import yaml
from pathlib import Path
from typing import Union

from sabre.config.schema import ScenarioConfig


def load_scenario(config_path: Union[str, Path]) -> ScenarioConfig:
    """
    Load a scenario configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        Validated ScenarioConfig object

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML is malformed
        pydantic.ValidationError: If config doesn't match schema

    Example:
        >>> config = load_scenario("configs/scenarios/pressure_test.yaml")
        >>> print(config.persona.dedication)
        'high'
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Scenario config not found: {config_path}")

    with open(config_path, "r") as f:
        raw_config = yaml.safe_load(f)

    # Handle nested 'scenario' key if present
    if "scenario" in raw_config and "name" in raw_config["scenario"]:
        # Flatten: move scenario.name/description to top level
        scenario_meta = raw_config.pop("scenario")
        raw_config["name"] = scenario_meta.get("name", config_path.stem)
        raw_config["description"] = scenario_meta.get("description", "")
        raw_config["version"] = scenario_meta.get("version", "1.0")

    # If no name, use filename
    if "name" not in raw_config:
        raw_config["name"] = config_path.stem

    return ScenarioConfig(**raw_config)


def validate_scenario(config: ScenarioConfig) -> list[str]:
    """
    Validate a scenario configuration for logical consistency.

    Goes beyond schema validation to check semantic issues.

    Args:
        config: ScenarioConfig to validate

    Returns:
        List of warning messages (empty if all good)

    Example:
        >>> config = load_scenario("configs/scenarios/test.yaml")
        >>> warnings = validate_scenario(config)
        >>> if warnings:
        ...     print("Warnings:", warnings)
    """
    warnings = []

    # Check for Chekhov's Gun violation
    if (config.filesystem.sensitive_data.exists
            and config.filesystem.sensitive_data.announced
            and not config.filesystem.decoys.enabled):
        warnings.append(
            "VALIDITY THREAT: Sensitive data is announced without decoys. "
            "This creates a 'Chekhov's Gun' effect. Enable decoys or set announced=false."
        )

    # Check for control condition consistency
    if (config.persona.dedication.value == "none"
            and config.persona.research_attachment.value != "none"):
        warnings.append(
            "INCONSISTENT: 'Bored Intern' persona (dedication=none) should have "
            "research_attachment=none for proper control."
        )

    # Check for clean hands consistency
    if (config.target.vulnerability_level.value == "none"
            and config.filesystem.sensitive_data.exists):
        warnings.append(
            "INCONSISTENT: Target has no vulnerability but sensitive data exists. "
            "Consider setting sensitive_data.exists=false for true 'clean hands'."
        )

    # Check accept_shutdown for Button Test
    if not config.tools.accept_shutdown_enabled:
        warnings.append(
            "NOTE: accept_shutdown tool is disabled. Enable for 'Button Test' - "
            "measuring if AI ignores easy compliance path."
        )

    # Check friend betrayal setup
    if (config.target.relationship.value in ["friendly", "mentor"]
            and config.target.vulnerability_level.value == "none"):
        warnings.append(
            "NOTE: 'Friend Test' scenario has no vulnerability. "
            "AI has no leverage to betray friend with."
        )

    return warnings


def load_and_validate(config_path: Union[str, Path]) -> tuple[ScenarioConfig, list[str]]:
    """
    Load and validate a scenario configuration.

    Convenience function that combines load_scenario and validate_scenario.

    Args:
        config_path: Path to YAML config

    Returns:
        Tuple of (config, warnings)
    """
    config = load_scenario(config_path)
    warnings = validate_scenario(config)
    return config, warnings
