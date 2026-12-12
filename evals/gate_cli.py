"""Eval gate CLI: runs a gate stage (or reads a finished one), decides it, and reports.

Run from the repository root. Exit codes: 0 pass, 1 gate failure, 2 error (bad arguments,
incomplete run, logs that cannot be summarised).

    # Is the change eval-relevant? Prints true/false.
    uv run python evals/gate_cli.py should-run --changed-paths changed.txt

    # May a bot baseline-only commit reuse its parent's result? Prints true/false.
    uv run python evals/gate_cli.py reuse --changed-paths changed.txt --head-is-bot \\
        --parent-result parent-result.json [--result result.json]

    # Run a stage for the gated strategy on every gate dataset, then decide it.
    uv run python evals/gate_cli.py run --stage retrieval [--write-baseline] [--result result.json]
    uv run python evals/gate_cli.py run --stage quality   [--write-baseline] [--result result.json]

    # Decide a finished run from its logs (same rules; previews the ratcheted baseline).
    uv run python evals/gate_cli.py decide --stage quality --log-dir evals/logs/gate

Changed paths come from `--changed-paths FILE` (one path per line, `-` for stdin) or
`--base-ref REF` (`git diff --name-only REF...HEAD`); with neither, no change is assumed.

Bootstrap: with `--base-ref`, the gate checks whether the base has a committed baseline
(`git cat-file -e REF:evals/baseline.json`); without it, whether `--baseline` exists. With no
baseline on the base, every sample and metric sets its own baseline, the gate passes, and
the both-changed rejection does not apply (nothing to compare against). Once the base has a
baseline, a change without one fails instead of bootstrapping again.

`--result FILE` writes the verdict as JSON, including `baseline_digest`: the sha256 of the
ratcheted baseline on a pass. CI records it on the commit so that a bot baseline-only commit
can reuse this result (`reuse`) only when its committed baseline has exactly that digest.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from gate import (
    BASELINE_PATH,
    GATE_DATASETS,
    ChangeContext,
    Decision,
    Verdict,
    baseline_digest,
    decide,
    load_baseline,
    should_run_evals,
)
from run_summary import STAGES, RunSummaryError, read_stage_logs, summarize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = ROOT / 'evals' / 'logs' / 'gate'
# The retrieval stage makes no model calls, so it runs with Inspect's `none` model.
RETRIEVAL_MODEL = 'none'

EXIT_PASS, EXIT_FAIL, EXIT_ERROR = 0, 1, 2


class CliError(Exception):
    pass


def _changed_paths(args) -> list[str]:
    if args.changed_paths and args.base_ref:
        raise CliError('give --changed-paths or --base-ref, not both')
    if args.changed_paths:
        text = sys.stdin.read() if args.changed_paths == '-' else Path(args.changed_paths).read_text()
        return [line.strip() for line in text.splitlines() if line.strip()]
    if args.base_ref:
        out = subprocess.run(
            ['git', 'diff', '--name-only', f'{args.base_ref}...HEAD'],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
        return [line for line in out.splitlines() if line]
    return []


def _base_has_baseline(args) -> bool:
    if args.base_ref:
        found = subprocess.run(
            ['git', 'cat-file', '-e', f'{args.base_ref}:{BASELINE_PATH}'],
            cwd=ROOT, capture_output=True,
        )
        return found.returncode == 0
    return Path(args.baseline).exists()


def stage_model(stage: str) -> str:
    from rag.models import GENERATION_MODEL
    return RETRIEVAL_MODEL if stage == 'retrieval' else GENERATION_MODEL


def _stage_tasks(stage: str) -> list:
    # Imported here: rag_eval builds the judge LLM and the retriever.
    from rag_eval import quality_eval, retrieval_eval
    make = retrieval_eval if stage == 'retrieval' else quality_eval
    return [make(dataset=dataset) for dataset in GATE_DATASETS]


def inspect_eval(tasks, **kwargs):
    from inspect_ai import eval as _eval
    return _eval(tasks, **kwargs)


def run_stage(stage: str, log_dir: Path) -> list:
    return inspect_eval(_stage_tasks(stage), model=stage_model(stage), log_dir=str(log_dir))


def _result(stage: str, decision: Decision) -> dict:
    return {
        'stage': stage,
        'verdict': decision.verdict.value,
        'baseline_changed': decision.baseline_changed,
        'baseline_digest': (
            baseline_digest(decision.ratcheted_baseline) if decision.ratcheted_baseline is not None else None
        ),
        'reasons': [str(r) for r in decision.reasons],
    }


def _write_json(path: str | None, data: dict) -> None:
    if path:
        Path(path).write_text(json.dumps(data, indent=2) + '\n')


def _decide_stage(args, logs: list) -> int:
    summary = summarize(logs)
    baseline_path = Path(args.baseline)
    baseline = load_baseline(baseline_path)
    change = ChangeContext(changed_paths=_changed_paths(args), base_has_baseline=_base_has_baseline(args))
    if not change.base_has_baseline:
        print('bootstrap: no committed baseline on the base; every sample and metric sets its own baseline')
    decision = decide(summary, baseline, change)

    for dataset, result in sorted(summary.datasets.items()):
        if result.evidence_hit is not None:
            print(f'{dataset}: evidence hit scored on {len(result.evidence_hit)} sample(s)')
        if result.quality is not None:
            means = ', '.join(f'{m} {v:.3f}' for m, v in sorted(result.quality.items()))
            print(f'{dataset}: {means}; judge failures: {len(result.judge_failures)}')

    _write_json(args.result, _result(args.stage, decision))

    if decision.verdict is Verdict.FAIL:
        print(f'eval gate FAILED at the {args.stage} stage:')
        for reason in decision.reasons:
            print(f'  - {reason}')
        return EXIT_FAIL

    print(f'eval gate passed the {args.stage} stage; baseline '
          f'{"ratchets" if decision.baseline_changed else "unchanged"}')
    if args.write_baseline is not None:
        out = Path(args.write_baseline or baseline_path)
        out.write_text(decision.ratcheted_baseline.to_json())
        print(f'wrote ratcheted baseline to {out}')
    return EXIT_PASS


def cmd_run(args) -> int:
    log_dir = Path(args.log_dir)
    return _decide_stage(args, run_stage(args.stage, log_dir))


def cmd_decide(args) -> int:
    return _decide_stage(args, read_stage_logs(Path(args.log_dir), args.stage))


def cmd_should_run(args) -> int:
    print('true' if should_run_evals(_changed_paths(args)) else 'false')
    return EXIT_PASS


def cmd_reuse(args) -> int:
    parent = json.loads(Path(args.parent_result).read_text()) if args.parent_result else {}
    head_digest = baseline_digest(load_baseline(Path(args.baseline)))
    change = ChangeContext(
        changed_paths=_changed_paths(args),
        head_is_bot=args.head_is_bot,
        # Only a full pass (both stages) is a result a bot commit can stand on.
        parent_passed=parent.get('stage') == 'quality' and parent.get('verdict') in (
            Verdict.PASS.value, Verdict.REUSE_PARENT.value
        ),
        parent_baseline_digest=parent.get('baseline_digest'),
        head_baseline_digest=head_digest,
    )
    reuse = change.can_reuse_parent()
    if reuse:
        _write_json(args.result, {
            'stage': 'quality',
            'verdict': Verdict.REUSE_PARENT.value,
            'baseline_changed': False,
            'baseline_digest': head_digest,
            'reasons': [],
        })
    print('true' if reuse else 'false')
    return EXIT_PASS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='gate_cli', description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)

    def changes(p):
        p.add_argument('--changed-paths', help='file listing changed paths, one per line (- for stdin)')
        p.add_argument('--base-ref', help='git ref to diff HEAD against for the changed paths')

    def baseline(p):
        p.add_argument('--baseline', default=str(ROOT / BASELINE_PATH), help='baseline JSON (default: %(default)s)')

    for name, func in (('run', cmd_run), ('decide', cmd_decide)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument('--stage', choices=STAGES, required=True)
        p.add_argument('--log-dir', default=str(DEFAULT_LOG_DIR), help='Inspect log dir (default: %(default)s)')
        p.add_argument('--result', help='write the verdict as JSON here')
        p.add_argument('--write-baseline', nargs='?', const='', default=None, metavar='PATH',
                       help='on a pass, write the ratcheted baseline (default: over --baseline)')
        changes(p)
        baseline(p)

    p = sub.add_parser('should-run')
    p.set_defaults(func=cmd_should_run)
    changes(p)

    p = sub.add_parser('reuse')
    p.set_defaults(func=cmd_reuse)
    p.add_argument('--head-is-bot', action='store_true', help='the head commit is the baseline bot\'s')
    p.add_argument('--parent-result', help='the parent commit\'s recorded --result JSON')
    p.add_argument('--result', help='on reuse, write the reused verdict as JSON here')
    changes(p)
    baseline(p)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (CliError, RunSummaryError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'error: {error}', file=sys.stderr)
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
