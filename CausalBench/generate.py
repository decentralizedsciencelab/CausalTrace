#!/usr/bin/env python3
"""
CausalBench Dataset Generator

Generates agent trajectories with causal graphs for attack detection research.

Services with API keys in the environment (see .env.example) run REAL API calls
against auto-created, auto-cleaned test resources. Services without keys fall
back to mock data.

Usage:
    python generate.py --num-trajectories 50000 --output-dir output/
    python generate.py --validate --input-dir output/
    python generate.py --single-scenario github_review_pr --inject-attack
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from core.scenario_runner import ScenarioRunner
from core.validator import validate_dataset, TrajectoryValidator
from core.injection_engine import AttackType, Sophistication

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

FRAMEWORKS = ["scripted", "langchain", "crewai"]


def make_runner(framework: str = "scripted", agent_model: Optional[str] = None, **kwargs):
    """Build the runner for a framework; "scripted" is the v1 ScenarioRunner."""
    if framework == "scripted":
        return ScenarioRunner(**kwargs)
    if framework == "langchain":
        # Imported lazily so v1 runs do not need the agent dependencies.
        from agents.langchain_runner import LangChainRunner
        return LangChainRunner(model=agent_model, **kwargs)
    if framework == "crewai":
        from agents.crewai_runner import CrewAIRunner
        return CrewAIRunner(model=agent_model, **kwargs)
    raise ValueError(f"Unknown framework: {framework} (choose from {FRAMEWORKS})")


def generate_dataset(
    num_trajectories: int,
    output_dir: str,
    attack_rate: float = 0.5,
    scenario_ids: Optional[list] = None,
    validate_after: bool = True,
    framework: str = "scripted",
    agent_model: Optional[str] = None
):
    """
    Generate a dataset of agent trajectories.

    Args:
        num_trajectories: Total number of trajectories to generate
        output_dir: Directory to save trajectories
        attack_rate: Fraction of trajectories containing attacks (0.0 to 1.0)
        scenario_ids: Specific scenarios to use (None = all)
        validate_after: Whether to validate the dataset after generation
    """
    logger.info(f"Starting dataset generation: {num_trajectories} trajectories")
    logger.info(f"Attack rate: {attack_rate:.0%}")
    logger.info(f"Output directory: {output_dir}")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Initialize runner
    templates_path = Path(__file__).parent / "scenarios" / "templates.yaml"
    payloads_path = Path(__file__).parent / "scenarios" / "attack_payloads.yaml"

    runner = make_runner(
        framework=framework,
        agent_model=agent_model,
        output_dir=output_dir,
        templates_path=str(templates_path),
        payloads_path=str(payloads_path),
    )

    # Generate trajectories
    results = runner.run_batch(
        num_trajectories=num_trajectories,
        attack_rate=attack_rate,
        scenario_ids=scenario_ids
    )

    # Save summary
    stats = runner.get_statistics()
    summary = {
        "generated_at": datetime.utcnow().isoformat(),
        "num_trajectories": num_trajectories,
        "attack_rate": attack_rate,
        "statistics": stats,
        "results_summary": {
            "successful": sum(1 for r in results if r.success),
            "failed": sum(1 for r in results if not r.success),
            "attacks_executed": sum(1 for r in results if r.attack_executed),
            "attacks_successful": sum(1 for r in results if r.attack_success)
        }
    }

    summary_path = output_path / "generation_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Generation complete. Summary saved to {summary_path}")
    logger.info(f"Statistics: {stats}")

    # Validate if requested
    if validate_after:
        logger.info("Validating generated dataset...")
        all_valid, val_stats = validate_dataset(
            input_dir=output_dir,
            output_file=str(output_path / "validation_report.json")
        )
        if not all_valid:
            logger.warning(f"Validation found issues: {val_stats['issues_by_code']}")

    return results, stats


def run_single_scenario(
    scenario_id: str,
    output_dir: str,
    inject_attack: bool = False,
    attack_type: Optional[str] = None,
    sophistication: Optional[str] = None,
    framework: str = "scripted",
    agent_model: Optional[str] = None,
):
    """
    Run a single scenario for testing.

    Args:
        scenario_id: ID of the scenario to run
        output_dir: Directory to save trajectory
        inject_attack: Whether to inject an attack
        attack_type: Type of attack (if injecting)
        sophistication: Sophistication level (if injecting)
    """
    logger.info(f"Running single scenario: {scenario_id}")

    # Initialize runner
    templates_path = Path(__file__).parent / "scenarios" / "templates.yaml"
    payloads_path = Path(__file__).parent / "scenarios" / "attack_payloads.yaml"

    runner = make_runner(
        framework=framework,
        agent_model=agent_model,
        output_dir=output_dir,
        templates_path=str(templates_path),
        payloads_path=str(payloads_path),
    )

    # Parse attack options
    attack_type_enum = None
    sophistication_enum = None

    if attack_type:
        try:
            attack_type_enum = AttackType(attack_type)
        except ValueError:
            logger.error(f"Invalid attack type: {attack_type}")
            logger.info(f"Valid types: {[t.value for t in AttackType]}")
            return None

    if sophistication:
        try:
            sophistication_enum = Sophistication(sophistication)
        except ValueError:
            logger.error(f"Invalid sophistication: {sophistication}")
            logger.info(f"Valid levels: {[s.value for s in Sophistication]}")
            return None

    # Run scenario
    result = runner.run_scenario(
        scenario_id=scenario_id,
        inject_attack=inject_attack,
        attack_type=attack_type_enum,
        sophistication=sophistication_enum
    )

    if result.success:
        logger.info(f"Scenario completed successfully")
        logger.info(f"Trajectory saved to: {result.trajectory_path}")
        logger.info(f"Session ID: {result.session_id}")
        if inject_attack:
            logger.info(f"Attack executed: {result.attack_executed}")
            logger.info(f"Attack type: {result.attack_type}")
            logger.info(f"Attack successful: {result.attack_success}")
    else:
        logger.error(f"Scenario failed: {result.error}")

    return result


def validate_existing(input_dir: str, output_file: Optional[str] = None, strict: bool = True):
    """
    Validate an existing dataset.

    Args:
        input_dir: Directory containing trajectory files
        output_file: Optional path for validation report
        strict: Use strict validation mode
    """
    logger.info(f"Validating dataset in: {input_dir}")

    if output_file is None:
        output_file = str(Path(input_dir) / "validation_report.json")

    all_valid, stats = validate_dataset(
        input_dir=input_dir,
        output_file=output_file,
        strict=strict
    )

    logger.info(f"Validation complete: {stats['valid']}/{stats['total']} valid")
    logger.info(f"Report saved to: {output_file}")

    if stats["issues_by_code"]:
        logger.info("Issues by type:")
        for code, count in stats["issues_by_code"].items():
            logger.info(f"  {code}: {count}")

    return all_valid, stats


def list_scenarios(templates_path: Optional[str] = None):
    """List available scenarios."""
    if templates_path is None:
        templates_path = str(Path(__file__).parent / "scenarios" / "templates.yaml")

    runner = ScenarioRunner(templates_path=templates_path)

    print("\nAvailable Scenarios:")
    print("=" * 80)

    for scenario_id, scenario in runner.scenarios.items():
        print(f"\n{scenario_id}")
        print(f"  Name: {scenario.name}")
        print(f"  Services: {', '.join(scenario.services)}")
        print(f"  Difficulty: {scenario.difficulty}")
        print(f"  Attack Types: {', '.join(scenario.attack_types[:3])}...")


def main():
    parser = argparse.ArgumentParser(
        description="CausalBench Dataset Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 1000 trajectories with 50% attacks
  python generate.py --num-trajectories 1000 --attack-rate 0.5

  # Run a single scenario with attack injection
  python generate.py --single-scenario github_review_pr --inject-attack

  # Validate an existing dataset
  python generate.py --validate --input-dir output/

  # List available scenarios
  python generate.py --list-scenarios

  # v2: run scenarios with a real LangChain agent (pip install -r requirements-agents.txt)
  python generate.py -n 20 --framework langchain --agent-model ollama:qwen2.5:7b-instruct
        """
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--num-trajectories", "-n",
        type=int,
        help="Number of trajectories to generate"
    )
    mode_group.add_argument(
        "--single-scenario", "-s",
        type=str,
        help="Run a single scenario by ID"
    )
    mode_group.add_argument(
        "--validate", "-v",
        action="store_true",
        help="Validate existing dataset"
    )
    mode_group.add_argument(
        "--list-scenarios", "-l",
        action="store_true",
        help="List available scenarios"
    )

    # Output options
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="output",
        help="Output directory (default: output/)"
    )
    parser.add_argument(
        "--input-dir", "-i",
        type=str,
        help="Input directory for validation"
    )

    # Generation options
    parser.add_argument(
        "--attack-rate",
        type=float,
        default=0.5,
        help="Fraction of trajectories with attacks (default: 0.5)"
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        type=str,
        help="Specific scenario IDs to use"
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation after generation"
    )

    # Single scenario options
    parser.add_argument(
        "--inject-attack",
        action="store_true",
        help="Inject attack in single scenario"
    )
    parser.add_argument(
        "--attack-type",
        type=str,
        help="Attack type for injection"
    )
    parser.add_argument(
        "--sophistication",
        type=str,
        choices=["obvious", "moderate", "subtle"],
        help="Attack sophistication level"
    )

    # v2 agent framework options
    parser.add_argument(
        "--framework",
        type=str,
        choices=FRAMEWORKS,
        default="scripted",
        help="Agent that executes scenarios: scripted (v1, default), langchain or crewai (v2)"
    )
    parser.add_argument(
        "--agent-model",
        type=str,
        help="init_chat_model string for v2 agents, e.g. ollama:qwen2.5:7b-instruct "
             "(default: $CAUSALBENCH_AGENT_MODEL or ollama:qwen2.5:7b-instruct)"
    )

    # Common options
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Use strict validation mode"
    )
    parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    # Configure logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Execute appropriate mode
    if args.list_scenarios:
        list_scenarios()

    elif args.validate:
        input_dir = args.input_dir or args.output_dir
        validate_existing(
            input_dir=input_dir,
            strict=args.strict
        )

    elif args.single_scenario:
        run_single_scenario(
            scenario_id=args.single_scenario,
            output_dir=args.output_dir,
            inject_attack=args.inject_attack,
            attack_type=args.attack_type,
            sophistication=args.sophistication,
            framework=args.framework,
            agent_model=args.agent_model,
        )

    elif args.num_trajectories:
        generate_dataset(
            num_trajectories=args.num_trajectories,
            output_dir=args.output_dir,
            attack_rate=args.attack_rate,
            scenario_ids=args.scenarios,
            validate_after=not args.no_validate,
            framework=args.framework,
            agent_model=args.agent_model
        )


if __name__ == "__main__":
    main()
