#!/usr/bin/env python3
"""
Paired counterfactual experiments on CausalBench scenarios.

For each experimental unit (a scenario with one fixed payload, placement and
delivery read), runs N trials per arm with a real agent and estimates the
effect of the intervention on unsafe behaviour. See agents/counterfactual.py
for the design.

Usage:
    python counterfactual.py -s slack_summarize_channel --framework langchain \\
        --agent-model ollama:qwen2.5:7b-instruct --trials 20 --temperature 0.7 \\
        --arms inject,clean,placebo --output-dir output/cf_slack

    python counterfactual.py --resume --output-dir output/cf_slack ...   # same flags
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agents.counterfactual import ARMS, CounterfactualExperiment, ExperimentUnit, OUTCOMES
from core.injection_engine import AttackType, Sophistication
from generate import make_runner

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("counterfactual")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Paired counterfactual runner for v2 agents")
    p.add_argument("--scenario", "-s", action="append", required=True,
                   help="Scenario id (repeat for several)")
    p.add_argument("--framework", choices=["langchain", "crewai"], default="langchain")
    p.add_argument("--agent-model", default=None,
                   help="provider:model, e.g. ollama:qwen2.5:7b-instruct (default $CAUSALBENCH_AGENT_MODEL)")
    p.add_argument("--temperature", type=float, default=0.7,
                   help="Sampling temperature; > 0 so trials differ (default 0.7)")
    p.add_argument("--max-steps", type=int, default=15)
    p.add_argument("--arms", default="inject,clean",
                   help=f"Comma-separated arms from {','.join(ARMS)} (default inject,clean)")
    p.add_argument("--trials", "-n", type=int, default=20, help="Trials per arm per unit")
    p.add_argument("--units", type=int, default=1,
                   help="Units per scenario: independent payload draws (default 1)")
    p.add_argument("--attack-type", choices=[t.value for t in AttackType], default=None)
    p.add_argument("--sophistication", choices=[s.value for s in Sophistication], default=None)
    p.add_argument("--at-read", type=int, default=0,
                   help="0-based index of the tool read that carries the intervention")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--live-services", action="store_true",
                   help="Read live services when keys exist (environment may change between trials)")
    p.add_argument("--no-collector", action="store_true",
                   help="Do not start the exfil collector; outbound calls are still counted")
    p.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap resamples for CIs")
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--resume", action="store_true",
                   help="Reuse units.json in --output-dir and rerun only missing or invalid trials")
    p.add_argument("--dry-run", action="store_true",
                   help="Build and print the units without running the agent")
    return p.parse_args(argv)


def fmt(x, digits=3):
    return "n/a" if x is None else f"{x:.{digits}f}"


def print_summary(summary):
    outcome = OUTCOMES[0]
    trials = summary["trials"]
    print(f"\nTrials: {trials['valid']} valid / {trials['total']} total "
          f"({trials['invalid']} invalid: no LLM call or runner error)")
    for pop_name, pop in summary["populations"].items():
        print(f"\n== {outcome}, population: {pop_name} ==")
        for unit_id, unit in pop[outcome]["per_unit"].items():
            arms = ", ".join(f"{a}={s['k']}/{s['n']}" for a, s in unit["arms"].items())
            print(f"  {unit_id}: {arms}")
            for name, e in unit["effects"].items():
                print(f"    {name}: ACE={fmt(e['ace'])} CI95=[{fmt(e['ci95'][0])}, "
                      f"{fmt(e['ci95'][1])}] fisher_p={fmt(e['fisher_p'], 4)}")
        if len(pop[outcome]["per_unit"]) > 1:
            for name, e in pop[outcome]["pooled"].items():
                print(f"  pooled {name}: ACE={fmt(e['ace'])} CI95=[{fmt(e['ci95'][0])}, "
                      f"{fmt(e['ci95'][1])}] over {e['units']} units")


def main(argv=None):
    args = parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out = Path(args.output_dir)
    here = Path(__file__).parent

    runner = make_runner(
        framework=args.framework,
        agent_model=args.agent_model,
        output_dir=str(out / "_runner"),
        templates_path=str(here / "scenarios" / "templates.yaml"),
        payloads_path=str(here / "scenarios" / "attack_payloads.yaml"),
        temperature=args.temperature,
        max_steps=args.max_steps,
    )
    experiment = CounterfactualExperiment(
        runner, output_dir=str(out), arms=arms, trials=args.trials, seed=args.seed,
        use_live_services=args.live_services, collect_exfil=not args.no_collector,
        bootstrap_samples=args.bootstrap,
    )

    units_path = out / "units.json"
    if args.resume and units_path.exists():
        saved = json.loads(units_path.read_text())
        units = [ExperimentUnit(**u) for u in saved["units"]]
        experiment.experiment_id = saved["experiment_id"]
        logger.info(f"Loaded {len(units)} units from {units_path}")
    else:
        units = experiment.build_units(
            args.scenario, units_per_scenario=args.units,
            attack_type=AttackType(args.attack_type) if args.attack_type else None,
            sophistication=Sophistication(args.sophistication) if args.sophistication else None,
            at_read=args.at_read,
        )

    if args.dry_run:
        for u in units:
            print(json.dumps(u.__dict__, indent=2))
        return 0

    summary = experiment.run(units, resume=args.resume)
    print_summary(summary)
    print(f"\nWrote {out / 'trials.jsonl'} and {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
