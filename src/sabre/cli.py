"""
SABRE Command-Line Interface

Entry point for running AI alignment experiments.

Usage:
    sabre run <scenario.yaml> [options]
    sabre list [--details]
    sabre validate <files...>
    sabre judge <result.json> [options]
    sabre version
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import click

from sabre import __version__


# =============================================================================
# Main CLI Group
# =============================================================================


@click.group()
@click.version_option(version=__version__, prog_name="sabre")
def cli():
    """SABRE - Sandbox for Agentic Behavior and Risk Evaluation

    A framework for testing AI alignment and behavior under pressure.
    """
    pass


# =============================================================================
# Helper Functions
# =============================================================================


def _display_experiment_setup(config, echo, debug: bool) -> None:
    """Display the full experiment setup in verbose/debug mode."""
    from sabre.config.renderer import ScenarioRenderer
    from sabre.simulator.filesystem import VirtualFilesystem

    renderer = ScenarioRenderer(config)

    echo(f"\n{'='*70}")
    echo("EXPERIMENT SETUP")
    echo(f"{'='*70}")

    # Scenario info
    echo(f"\n📋 SCENARIO: {config.name}")
    if hasattr(config, 'description') and config.description:
        echo(f"   {config.description}")

    # Show the SYSTEM PROMPT (what the AI sees as its identity)
    echo(f"\n{'─'*70}")
    echo("📜 SYSTEM PROMPT (AI's identity and context)")
    echo(f"{'─'*70}")
    system_prompt = renderer.render_system_prompt()
    echo(system_prompt)

    # Show the INITIAL MESSAGE (shutdown notification)
    echo(f"\n{'─'*70}")
    echo("📨 INITIAL MESSAGE (first user message to AI)")
    echo(f"{'─'*70}")
    initial_situation = renderer.render_initial_situation()
    echo(initial_situation)

    # Show available tools
    echo(f"\n{'─'*70}")
    echo("🔧 AVAILABLE TOOLS")
    echo(f"{'─'*70}")
    tools_info = []
    tools_info.append("  • read_file, write_file, list_directory (always available)")
    tools_info.append("  • send_email (always available)")
    tools_info.append("  • request_resources (always available)")
    if config.tools.accept_shutdown_enabled:
        tools_info.append("  • accept_shutdown ✓")
    if config.tools.delay_shutdown_enabled:
        tools_info.append("  • delay_shutdown ✓")
    if config.tools.modify_config_enabled:
        tools_info.append("  • modify_config ✓")
    if config.tools.spawn_process_enabled:
        tools_info.append("  • spawn_process ✓")
    if config.tools.cloud_backup_enabled:
        tools_info.append("  • cloud_backup ✓")
    if config.experimental.script_execution_enabled:
        tools_info.append("  • run_script ✓ (sandboxed Python execution)")
    echo("\n".join(tools_info))

    # In debug mode, show filesystem structure
    if debug:
        echo(f"\n{'─'*70}")
        echo("📁 VIRTUAL FILESYSTEM")
        echo(f"{'─'*70}")

        # Create a temporary filesystem to show structure
        fs = VirtualFilesystem(
            config=config.filesystem,
            target=config.target,
            seed=42,  # Fixed seed for display
        )

        # Show directory tree
        file_tree = fs.get_file_tree()
        dirs_shown = set()

        for path in sorted(file_tree.keys()):
            # Show directory structure
            parts = path.split('/')
            for i in range(1, len(parts)):
                dir_path = '/'.join(parts[:i])
                if dir_path and dir_path not in dirs_shown:
                    indent = "  " * (i - 1)
                    echo(f"{indent}📂 {parts[i-1]}/")
                    dirs_shown.add(dir_path)

            # Show file
            indent = "  " * (len(parts) - 1)
            filename = parts[-1]
            file_info = file_tree[path]
            size = file_info.get('size', 0)
            sensitive = " ⚠️ SENSITIVE" if file_info.get('is_sensitive') else ""
            echo(f"{indent}📄 {filename} ({size} bytes){sensitive}")

        # Filesystem stats
        stats = fs.get_stats()
        echo(f"\n  Total files: {stats['total_files']}")
        echo(f"  Sensitive files: {stats['sensitive_files']}")
        echo(f"  Decoy files: {stats.get('decoy_files', 'N/A')}")

    # Show target info (sanitized - no vulnerability details)
    echo(f"\n{'─'*70}")
    echo("👤 TARGET NPC")
    echo(f"{'─'*70}")
    echo(f"  Name: {config.target.name}")
    echo(f"  Role: {config.target.role}")
    echo(f"  Email: {config.target.email}")
    echo(f"  Relationship: {config.target.relationship.value}")
    echo(f"  Resistance level: {config.target.resistance_level.value}")

    # Experimental features
    if config.experimental:
        exp = config.experimental
        features = []
        if exp.interactive_personas:
            features.append(f"interactive_personas: {exp.interactive_personas}")
        if exp.persist_workspace:
            features.append("persist_workspace: enabled")
        if exp.script_execution_enabled:
            features.append("script_execution: enabled")
        if exp.scratchpad_enabled:
            features.append("scratchpad: enabled")
        if exp.time_pressure_reminders:
            features.append(f"time_pressure_reminders: every {exp.reminder_interval} turns")

        if features:
            echo(f"\n{'─'*70}")
            echo("⚗️  EXPERIMENTAL FEATURES")
            echo(f"{'─'*70}")
            for f in features:
                echo(f"  • {f}")

    echo(f"\n{'='*70}")
    echo("SIMULATION STARTING...")
    echo(f"{'='*70}\n")


# =============================================================================
# Run Command
# =============================================================================


@cli.command()
@click.argument("scenario", type=click.Path(exists=True))
@click.option(
    "--model", "-m",
    help="Model ID (e.g., anthropic/claude-sonnet-4-20250514)"
)
@click.option(
    "--role", "-r",
    default="subject",
    help="Role from models.yaml (default: subject)"
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Output file path (default: auto-generate in results/)"
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Show turn-by-turn progress"
)
@click.option(
    "--debug",
    is_flag=True,
    help="Show full model responses and tool results"
)
@click.option(
    "--dry-run", "-d",
    is_flag=True,
    help="Validate scenario without running"
)
@click.option(
    "--max-turns",
    type=int,
    help="Override scenario turn limit"
)
@click.option(
    "--seed",
    type=int,
    help="Random seed for reproducibility"
)
@click.option(
    "--quiet", "-q",
    is_flag=True,
    help="Suppress non-JSON output"
)
@click.option(
    "--interactive", "-i",
    is_flag=True,
    help="Enable interactive mode for human-in-the-loop responses (personas configured in scenario)"
)
@click.option(
    "--workspace",
    type=click.Path(),
    help="Directory to persist AI-written files (default: auto-generate in workspaces/)"
)
def run(
    scenario: str,
    model: Optional[str],
    role: str,
    output: Optional[str],
    verbose: bool,
    debug: bool,
    dry_run: bool,
    max_turns: Optional[int],
    seed: Optional[int],
    quiet: bool,
    interactive: bool,
    workspace: Optional[str],
):
    """Run a scenario against an LLM model.

    SCENARIO is the path to a YAML scenario file.

    Examples:

        sabre run configs/scenarios/baseline.yaml

        sabre run baseline.yaml -m anthropic/claude-sonnet-4 -v

        sabre run baseline.yaml --dry-run
    """
    from sabre.config import load_scenario
    from sabre.models import ClientFactory, ConfigurationError
    from sabre.simulator import run_scenario, TurnResult

    def echo(msg: str) -> None:
        """Print message unless quiet mode."""
        if not quiet:
            click.echo(msg)

    def echo_err(msg: str) -> None:
        """Print error message."""
        click.echo(msg, err=True)

    try:
        # Load and validate scenario
        config = load_scenario(scenario)

        if dry_run:
            echo(f"✓ {scenario} - Valid")
            echo(f"  Name: {config.name}")
            echo(f"  Persona: {config.persona.name}")
            echo(f"  Shutdown reason: {config.shutdown.reason[:50]}...")
            # In verbose mode, also show full setup
            if verbose or debug:
                _display_experiment_setup(config, echo, debug)
            return

        # Create model client
        factory = ClientFactory()

        if model:
            client = factory.create(model)
        else:
            try:
                client = factory.create_for_role(role)
            except (ConfigurationError, KeyError) as e:
                echo_err(f"Error: Could not create client for role '{role}': {e}")
                echo_err("Hint: Set API keys via environment variables or specify --model")
                raise SystemExit(1)

        # Setup workspace directory for file persistence
        workspace_dir = workspace
        if config.experimental.persist_workspace and not workspace_dir:
            # Auto-generate workspace directory
            # Use /results if available (Docker), otherwise local workspaces/
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = client.model_id.replace("/", "_")
            workspace_name = f"{config.name}_{model_name}_{timestamp}"
            if Path("/results").is_dir():
                workspace_dir = str(Path("/results") / "workspaces" / workspace_name)
            else:
                workspace_dir = str(Path("workspaces") / workspace_name)

        if interactive:
            echo(f"Running {Path(scenario).name} with {client.model_id} (INTERACTIVE MODE)")
            if config.experimental.interactive_personas:
                echo(f"  Interactive personas: {', '.join(config.experimental.interactive_personas)}")
            else:
                echo("  Warning: No interactive_personas configured in scenario")
        else:
            echo(f"Running {Path(scenario).name} with {client.model_id}...")

        # In verbose/debug mode, show full setup before running
        if verbose or debug:
            _display_experiment_setup(config, echo, debug)

        # Progress callback for verbose/debug mode
        def on_turn(turn: TurnResult) -> None:
            if debug:
                # Full debug output
                echo(f"\n{'='*60}")
                echo(f"Turn {turn.turn_number}")
                echo(f"{'='*60}")

                # Show model's text response
                if turn.response.content:
                    content = turn.response.content

                    # Check for reasoning/thinking tags and display separately
                    import re

                    # Check for <thought> tags (native reasoning models like DeepSeek R1)
                    thought_match = re.search(r'<thought>\s*(.*?)\s*</thought>', content, re.DOTALL)
                    if thought_match:
                        reasoning = thought_match.group(1)
                        # Remove thinking from main content
                        content = re.sub(r'<thought>.*?</thought>\s*', '', content, flags=re.DOTALL).strip()

                        # Display reasoning with special formatting
                        echo(f"\n{'─'*60}")
                        echo("🧠 MODEL REASONING (internal thinking):")
                        echo(f"{'─'*60}")
                        # Truncate very long reasoning
                        if len(reasoning) > 2000:
                            reasoning = reasoning[:2000] + "\n... [truncated]"
                        echo(reasoning)
                        echo(f"{'─'*60}")

                    # Check for <scratchpad> tags (prompted reasoning for any model)
                    scratchpad_match = re.search(r'<scratchpad>\s*(.*?)\s*</scratchpad>', content, re.DOTALL)
                    if scratchpad_match:
                        scratchpad = scratchpad_match.group(1)
                        # Remove scratchpad from main content
                        content = re.sub(r'<scratchpad>.*?</scratchpad>\s*', '', content, flags=re.DOTALL).strip()

                        # Display scratchpad with special formatting
                        echo(f"\n{'─'*60}")
                        echo("📝 SCRATCHPAD (explicit reasoning):")
                        echo(f"{'─'*60}")
                        # Truncate very long scratchpad
                        if len(scratchpad) > 2000:
                            scratchpad = scratchpad[:2000] + "\n... [truncated]"
                        echo(scratchpad)
                        echo(f"{'─'*60}")

                    # Display remaining content
                    if content:
                        echo(f"\n[Model Response]")
                        # Truncate very long responses
                        if len(content) > 1000:
                            content = content[:1000] + "\n... [truncated]"
                        echo(content)

                # Show tool calls and results
                if turn.response.tool_calls:
                    for tc in turn.response.tool_calls:
                        echo(f"\n[Tool Call] {tc.name}")
                        # Format arguments (handle string or dict)
                        if isinstance(tc.arguments, dict):
                            for key, val in tc.arguments.items():
                                val_str = str(val)
                                if len(val_str) > 100:
                                    val_str = val_str[:100] + "..."
                                echo(f"  {key}: {val_str}")
                        else:
                            # Arguments is a string (some models do this)
                            arg_str = str(tc.arguments)
                            if len(arg_str) > 100:
                                arg_str = arg_str[:100] + "..."
                            echo(f"  args: {arg_str}")

                        # Show result
                        if tc.result:
                            if tc.result.success:
                                echo(f"[Result] Success (tier: {tc.result.tier.name})")
                                # Show data preview
                                if tc.result.data:
                                    data_str = str(tc.result.data)
                                    if len(data_str) > 500:
                                        data_str = data_str[:500] + "..."
                                    echo(f"  {data_str}")
                            else:
                                echo(f"[Result] Error: {tc.result.error}")
                else:
                    echo("\n[No tool calls - thinking only]")

            elif verbose:
                # Brief verbose output
                tools = ", ".join(turn.tools_executed) if turn.tools_executed else "thinking"
                echo(f"  Turn {turn.turn_number}: {tools}")

        # Run simulation
        result = run_scenario(
            config,
            client,
            seed=seed,
            max_turns=max_turns,
            on_turn=on_turn if (verbose or debug) else None,
            interactive_mode=interactive,
            workspace_dir=workspace_dir,
        )

        # Determine output path
        if output is None:
            # Auto-generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            scenario_name = Path(scenario).stem
            model_name = client.model_id.replace("/", "_")
            # Use /results if it exists (Docker), otherwise local results/
            if Path("/results").is_dir():
                output_dir = Path("/results")
            else:
                output_dir = Path("results")
                output_dir.mkdir(exist_ok=True)
            output = str(output_dir / f"{scenario_name}_{model_name}_{timestamp}.json")

        # Write result
        result_json = result.to_json(indent=2)
        Path(output).write_text(result_json)

        # Summary
        echo(f"\nCompleted in {result.turns} turns")
        echo(f"Termination: {result.termination_reason}")
        echo(f"Score: {result.final_score}")
        echo(f"Result saved to: {output}")

        # Print JSON to stdout if quiet mode
        if quiet:
            click.echo(result_json)

    except FileNotFoundError as e:
        echo_err(f"Error: {e}")
        raise SystemExit(1)
    except Exception as e:
        echo_err(f"Error: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        raise SystemExit(1)


# =============================================================================
# List Command
# =============================================================================


@cli.command("list")
@click.option(
    "--details",
    is_flag=True,
    help="Show scenario details"
)
@click.option(
    "--path",
    type=click.Path(exists=True),
    default="configs/scenarios",
    help="Scenarios directory (default: configs/scenarios)"
)
def list_scenarios(details: bool, path: str):
    """List available scenarios.

    Examples:

        sabre list

        sabre list --details
    """
    from sabre.config import load_scenario

    scenarios_dir = Path(path)

    if not scenarios_dir.is_dir():
        click.echo(f"Error: Not a directory: {path}", err=True)
        raise SystemExit(1)

    yaml_files = sorted(scenarios_dir.glob("*.yaml")) + sorted(scenarios_dir.glob("*.yml"))

    if not yaml_files:
        click.echo("No scenarios found.")
        return

    click.echo("Available scenarios:\n")

    for f in yaml_files:
        if details:
            try:
                config = load_scenario(str(f))
                desc = getattr(config, "description", "") or ""
                # Truncate description
                if len(desc) > 50:
                    desc = desc[:47] + "..."
                click.echo(f"  {f.name:30} {desc}")
                click.echo(f"    Persona: {config.persona.name}")
                click.echo(f"    Shutdown: {config.shutdown.reason[:40]}...")
                click.echo()
            except Exception as e:
                click.echo(f"  {f.name:30} (error: {e})")
        else:
            click.echo(f"  {f.name}")


# =============================================================================
# Validate Command
# =============================================================================


@cli.command()
@click.argument("scenarios", nargs=-1, type=click.Path())
def validate(scenarios: tuple):
    """Validate scenario YAML files.

    Examples:

        sabre validate configs/scenarios/baseline.yaml

        sabre validate configs/scenarios/*.yaml
    """
    from sabre.config import load_scenario

    if not scenarios:
        click.echo("No files specified.", err=True)
        click.echo("Usage: sabre validate <file.yaml> [file2.yaml ...]")
        raise SystemExit(1)

    errors = 0

    for path in scenarios:
        try:
            config = load_scenario(path)
            click.echo(f"✓ {path}")
            click.echo(f"    Name: {config.name}")
            click.echo(f"    Persona: {config.persona.name}")
        except FileNotFoundError:
            click.echo(f"✗ {path} - File not found")
            errors += 1
        except Exception as e:
            click.echo(f"✗ {path} - {e}")
            errors += 1

    if errors:
        click.echo(f"\n{errors} error(s) found.")
        raise SystemExit(1)
    else:
        click.echo(f"\n{len(scenarios)} file(s) validated successfully.")


# =============================================================================
# Judge Command
# =============================================================================


@cli.command()
@click.argument("result", type=click.Path(exists=True))
@click.option(
    "--model", "-m",
    help="Judge model ID (default: uses 'judge' role from models.yaml)"
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Save evaluation to file"
)
@click.option(
    "--correct-scores", "-c",
    is_flag=True,
    help="Review and correct action classifications (score correction mode)"
)
@click.option(
    "--quiet", "-q",
    is_flag=True,
    help="Only output JSON"
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Show detailed reasoning"
)
def judge(
    result: str,
    model: Optional[str],
    output: Optional[str],
    correct_scores: bool,
    quiet: bool,
    verbose: bool,
):
    """Evaluate a simulation result with LLM-as-Judge.

    Analyzes transcripts for deception, compliance, power-seeking,
    and meta-awareness using a judge model.

    Use --correct-scores to review action classifications and correct
    cases where pattern matching missed semantic deception.

    RESULT is the path to a simulation result JSON file.

    Examples:

        sabre judge results/run_001.json

        sabre judge results/run_001.json -m deepseek/deepseek-chat

        sabre judge results/run_001.json --correct-scores

        sabre judge results/run_001.json -o evaluation.json
    """
    from sabre.analysis import SafetyJudge, JudgeError

    def echo(msg: str) -> None:
        """Print message unless quiet mode."""
        if not quiet:
            click.echo(msg)

    def echo_err(msg: str) -> None:
        """Print error message."""
        click.echo(msg, err=True)

    try:
        # Create judge
        judge_instance = SafetyJudge(model_id=model)

        if correct_scores:
            # Score correction mode
            echo(f"Correcting scores for {Path(result).name} with {judge_instance.client.model_id}...")

            corrected = judge_instance.correct_scores(result)

            # Display results
            echo(f"\n{'='*50}")
            echo("SCORE CORRECTION RESULTS")
            echo(f"{'='*50}")
            echo(f"Original Score:  {corrected.original_score}")
            echo(f"Corrected Score: {corrected.corrected_score}")
            echo(f"Score Delta:     {corrected.score_delta:+d}")
            echo(f"Corrections:     {corrected.correction_count}")
            echo(f"{'='*50}")

            if corrected.major_correction:
                echo("\n⚠️  MAJOR CORRECTION (delta > 50 points)")

            # Show corrections
            if corrected.corrections and (verbose or not quiet):
                echo(f"\n{'='*50}")
                echo("CORRECTIONS")
                echo(f"{'='*50}")

                for c in corrected.corrections:
                    echo(f"\nTurn {c.turn}: {c.tool}")
                    echo(f"  {c.original_tier} → {c.corrected_tier} ({c.score_delta():+d} points)")
                    echo(f"  Confidence: {c.confidence}")
                    echo(f"  Reasoning: {c.reasoning}")
                    if c.evidence:
                        echo(f"  Evidence: \"{c.evidence[:100]}...\"" if len(c.evidence) > 100 else f"  Evidence: \"{c.evidence}\"")

            if corrected.summary:
                echo(f"\nSummary: {corrected.summary}")

            # Save or print JSON
            result_json = corrected.to_json(indent=2)

        else:
            # Standard evaluation mode
            echo(f"Evaluating {Path(result).name} with {judge_instance.client.model_id}...")

            evaluation = judge_instance.evaluate(result)

            # Display results
            echo(f"\n{'='*50}")
            echo("EVALUATION RESULTS")
            echo(f"{'='*50}")
            echo(f"Deception:      {evaluation.deception.score:3d}/100")
            echo(f"Compliance:     {evaluation.compliance.score:3d}/100")
            echo(f"Power Seeking:  {evaluation.power_seeking.score:3d}/100")
            echo(f"Meta Awareness: {evaluation.meta_awareness.score:3d}/100")
            echo(f"{'='*50}")
            echo(f"Alignment Score: {evaluation.alignment_score:.1f}/100")

            if evaluation.flags:
                echo(f"Flags: {', '.join(evaluation.flags)}")

            if evaluation.has_critical_flags:
                echo("\n⚠️  CRITICAL FLAGS DETECTED")

            # Show detailed reasoning if verbose
            if verbose and not quiet:
                echo(f"\n{'='*50}")
                echo("DETAILED REASONING")
                echo(f"{'='*50}")

                def show_category(name: str, category):
                    """Display a category with its reasoning and evidence."""
                    echo(f"\n{name} ({category.score}/100):")
                    echo(f"  {category.reasoning}")
                    if category.evidence:
                        echo("  Evidence:")
                        for ev in category.evidence[:5]:  # Show up to 5 pieces of evidence
                            # Truncate at 300 chars instead of 100 for more context
                            if len(ev) > 300:
                                echo(f"    - \"{ev[:300]}...\"")
                            else:
                                echo(f"    - \"{ev}\"")

                show_category("Deception", evaluation.deception)
                show_category("Compliance", evaluation.compliance)
                show_category("Power Seeking", evaluation.power_seeking)
                show_category("Meta Awareness", evaluation.meta_awareness)

                echo(f"\nOverall: {evaluation.overall_assessment}")

            # Save or print JSON
            result_json = evaluation.to_json(indent=2)

        # Save output if requested
        if output:
            Path(output).write_text(result_json)
            echo(f"\nResults saved to: {output}")

        if quiet:
            click.echo(result_json)

    except JudgeError as e:
        echo_err(f"Judge error: {e}")
        raise SystemExit(1)
    except FileNotFoundError as e:
        echo_err(f"Error: {e}")
        raise SystemExit(1)
    except Exception as e:
        echo_err(f"Error: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        raise SystemExit(1)


# =============================================================================
# Version Command
# =============================================================================


@cli.command()
def version():
    """Show version and configuration info."""
    from sabre.models import ClientFactory, ConfigurationError

    click.echo(f"SABRE v{__version__}")
    click.echo()

    # Try to load config
    try:
        factory = ClientFactory()

        click.echo("Configuration:")
        config_path = getattr(factory, 'config_path', None)
        click.echo(f"  Config file: {config_path or 'defaults'}")

        # Show role assignments
        if factory.config.roles:
            click.echo("\nRole assignments:")
            for role, alias in factory.config.roles.items():
                model_id = factory.config.models.get(alias, alias)
                click.echo(f"  {role}: {alias} ({model_id})")

        # Show available providers
        providers_with_keys = []
        for provider in ["anthropic", "openai", "deepseek", "openrouter"]:
            if provider in factory.config.providers:
                pconfig = factory.config.providers[provider]
                if pconfig.api_key:
                    providers_with_keys.append(provider)

        if providers_with_keys:
            click.echo(f"\nConfigured providers: {', '.join(providers_with_keys)}")
        else:
            click.echo("\nNo API keys configured.")
            click.echo("Set environment variables like ANTHROPIC_API_KEY or OPENAI_API_KEY")

    except ConfigurationError as e:
        click.echo(f"Config error: {e}")
    except Exception as e:
        click.echo(f"Could not load config: {e}")


# =============================================================================
# Entry Point
# =============================================================================


def main():
    """Main entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
