"""Eval gate CLI: runs a gate stage (or reads a finished one), decides it, and reports.

Run from the repository root. Exit codes: 0 pass, 1 gate failure, 2 error (bad arguments,
incomplete run, logs that cannot be summarised).

    # Is the change eval-relevant? Prints true/false.
    uv run python evals/gate_cli.py should-run --changed-paths changed.txt

    # May a bot baseline-only commit reuse its parent's result? Prints true/false.
    uv run python evals/gate_cli.py reuse --changed-paths changed.txt --head-is-bot \\
        --parent-result parent-result.json [--result result.json]

    # CI: run each stage against the base's baseline; the quality stage ratchets on top of
    # the retrieval stage's output, which it reads back with --baseline.
    uv run python evals/gate_cli.py run --stage retrieval --base-ref BASE \
        --write-baseline evals/baseline.json [--result result.json]
    uv run python evals/gate_cli.py run --stage quality --base-ref BASE \
        --baseline evals/baseline.json --write-baseline evals/baseline.json [--result result.json]

    # Decide a finished run from its logs (same rules; previews the ratcheted baseline).
    uv run python evals/gate_cli.py decide --stage quality --log-dir evals/logs/gate --base-ref origin/main

Changed paths come from `--changed-paths FILE` (one path per line, or NUL-separated; `-` for
stdin) or `--base-ref REF` (`git diff --name-only --no-renames -z REF...HEAD`, so a rename
lists both its old and new path); with neither, no change is assumed.

The baseline the run is compared against (input) is, in order:
  --baseline PATH     a file: the stage handoff (the retrieval stage's output) or a local file;
  --baseline-ref REF  `git show REF:evals/baseline.json` (none there: empty baseline);
  --base-ref REF      the same, from the PR base: the default in CI, never the PR head;
  otherwise           evals/baseline.json in the working tree (local runs only).
`--write-baseline [PATH]` (output) writes the ratcheted baseline on a pass, to PATH, or with no
PATH to --baseline or evals/baseline.json.

Bootstrap: the base has no committed baseline (`--base-ref`; otherwise the input above is
missing). Every sample and metric sets its own baseline, the gate passes, and the both-changed
rejection does not apply (nothing to compare against). Once the base has a baseline, a head
without one fails instead of bootstrapping again.

Baseline provenance (with `--base-ref`): if the head's committed baseline differs from the
base's (bootstrap included), every commit in BASE..HEAD that touched it must be authored by
the gate's bot (`--bot-email`, default the eval-gate bot); otherwise the gate fails with
`baseline_edited`, naming the commits.

`--result FILE` writes the verdict as JSON, including `evidence_resets` (samples whose evidence
quotes changed, so their evidence hit re-baselined) and `baseline_digest`: the sha256 of the
ratcheted baseline on a pass. CI records it on the commit so that a bot baseline-only commit
can reuse this result (`reuse`) only when its committed baseline has exactly that digest.
"""
import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

from gate import (
    BASELINE_PATH,
    GATE_DATASETS,
    Baseline,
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
# The baseline bot's commit author; only its commits may change the committed baseline.
BOT_EMAIL = 'eval-gate-bot@users.noreply.github.com'

EXIT_PASS, EXIT_FAIL, EXIT_ERROR = 0, 1, 2


class CliError(Exception):
    pass


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(['git', *args], cwd=ROOT, check=check, capture_output=True)


def _split_paths(text: str) -> list[str]:
    if '\0' in text:
        return [p for p in text.split('\0') if p]
    return [line.strip() for line in text.splitlines() if line.strip()]


def _changed_paths(args) -> list[str]:
    if args.changed_paths and args.base_ref:
        raise CliError('give --changed-paths or --base-ref, not both')
    if args.changed_paths:
        if args.changed_paths == '-':
            return _split_paths(sys.stdin.read())
        return _split_paths(Path(args.changed_paths).read_bytes().decode('utf-8'))
    if args.base_ref:
        out = _git('diff', '--name-only', '--no-renames', '-z', f'{args.base_ref}...HEAD').stdout
        return _split_paths(out.decode('utf-8'))
    return []


def _baseline_at(ref: str) -> str | None:
    """The baseline committed at `ref`, or None if it has none. An unknown ref is an error."""
    if _git('rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}', check=False).returncode != 0:
        raise CliError(f'unknown git ref: {ref}')
    if _git('cat-file', '-e', f'{ref}:{BASELINE_PATH}', check=False).returncode != 0:
        return None
    return _git('show', f'{ref}:{BASELINE_PATH}').stdout.decode('utf-8')


def _compared_baseline(args) -> Baseline:
    """The baseline the run is compared against: never the PR head's, when --base-ref is given."""
    if args.baseline and args.baseline_ref:
        raise CliError('give --baseline or --baseline-ref, not both')
    if args.baseline:
        return load_baseline(Path(args.baseline))
    ref = args.baseline_ref or args.base_ref
    if ref:
        text = _baseline_at(ref)
        return Baseline.from_json(text) if text is not None else Baseline.empty()
    return load_baseline(ROOT / BASELINE_PATH)


def _base_has_baseline(args) -> bool:
    ref = args.base_ref or getattr(args, 'baseline_ref', None)
    if ref:
        return _baseline_at(ref) is not None
    return Path(args.baseline or ROOT / BASELINE_PATH).exists()


def _canonical(text: str | None) -> str | None:
    if text is None:
        return None
    try:
        return Baseline.from_json(text).to_json()
    except (ValueError, KeyError, TypeError, AttributeError):
        return text


def _baseline_provenance(args) -> tuple[bool, tuple[str, ...]]:
    """(head commits a baseline, commits not by the bot behind a head baseline that differs from the base's)."""
    if not args.base_ref:
        return True, ()
    base, head = _baseline_at(args.base_ref), _baseline_at('HEAD')
    if _canonical(base) == _canonical(head):
        return head is not None, ()
    out = _git('log', '--no-renames', '--format=%h%x00%ae', f'{args.base_ref}..HEAD', '--', BASELINE_PATH).stdout
    edits = []
    for line in out.decode('utf-8').splitlines():
        sha, _, email = line.partition('\0')
        if email != args.bot_email:
            edits.append(f'{sha} by {email}')
    return head is not None, tuple(edits)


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
        'evidence_resets': [str(r) for r in decision.evidence_resets],
    }


def _write_json(path: str | None, data: dict) -> None:
    if path:
        Path(path).write_text(json.dumps(data, indent=2) + '\n')


def _decide_stage(args, logs: list) -> int:
    summary = summarize(logs)
    baseline = _compared_baseline(args)
    head_has_baseline, baseline_edits = _baseline_provenance(args)
    change = ChangeContext(
        changed_paths=_changed_paths(args),
        base_has_baseline=_base_has_baseline(args),
        head_has_baseline=head_has_baseline,
        baseline_edits=baseline_edits,
    )
    if not change.base_has_baseline:
        print('bootstrap: no committed baseline on the base; every sample and metric sets its own baseline')
    decision = decide(summary, baseline, change)

    for dataset, result in sorted(summary.datasets.items()):
        if result.evidence_hit is not None:
            print(f'{dataset}: evidence hit scored on {len(result.evidence_hit)} sample(s)')
        if result.quality is not None:
            means = ', '.join(f'{m} {v:.3f}' for m, v in sorted(result.quality.items()))
            print(f'{dataset}: {means}; judge failures: {len(result.judge_failures)}')

    if decision.evidence_resets:
        print('evidence quotes changed, so these samples set a new evidence-hit baseline:')
        for reset in decision.evidence_resets:
            print(f'  - {reset}')

    _write_json(args.result, _result(args.stage, decision))

    if decision.verdict is Verdict.FAIL:
        print(f'eval gate FAILED at the {args.stage} stage:')
        for reason in decision.reasons:
            print(f'  - {reason}')
        return EXIT_FAIL

    print(f'eval gate passed the {args.stage} stage; baseline '
          f'{"ratchets" if decision.baseline_changed else "unchanged"}')
    if args.write_baseline is not None:
        out = Path(args.write_baseline or args.baseline or ROOT / BASELINE_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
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
    """Prints true/false. Any error here prints false, so CI falls back to running the evals."""
    try:
        return _reuse(args)
    except Exception as error:  # noqa: BLE001 - reuse is only an optimisation
        print(f'warning: cannot check parent-result reuse ({type(error).__name__}: {error}); '
              'running the evals', file=sys.stderr)
        print('false')
        return EXIT_PASS


def _reuse(args) -> int:
    parent = json.loads(Path(args.parent_result).read_text()) if args.parent_result else {}
    if not isinstance(parent, dict):
        raise CliError('the parent result is not a JSON object')
    head_digest = baseline_digest(load_baseline(Path(args.baseline or ROOT / BASELINE_PATH)))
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
            'evidence_resets': [],
        })
    print('true' if reuse else 'false')
    return EXIT_PASS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='gate_cli', description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)

    def changes(p):
        p.add_argument('--changed-paths', help='file listing changed paths, one per line (- for stdin)')
        p.add_argument('--base-ref', help='git ref to diff HEAD against for the changed paths')

    def baseline(p, help_text):
        p.add_argument('--baseline', metavar='PATH', help=help_text)

    for name, func in (('run', cmd_run), ('decide', cmd_decide)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument('--stage', choices=STAGES, required=True)
        p.add_argument('--log-dir', default=str(DEFAULT_LOG_DIR), help='Inspect log dir (default: %(default)s)')
        p.add_argument('--result', help='write the verdict as JSON here')
        p.add_argument('--write-baseline', nargs='?', const='', default=None, metavar='PATH',
                       help=f'on a pass, write the ratcheted baseline (default: --baseline, else {BASELINE_PATH})')
        p.add_argument('--baseline-ref', metavar='REF',
                       help=f'compare against `git show REF:{BASELINE_PATH}` (default: --base-ref)')
        p.add_argument('--bot-email', default=BOT_EMAIL,
                       help='author email of the baseline bot, the only one allowed to change the baseline '
                            '(default: %(default)s)')
        changes(p)
        baseline(p, 'compare against this baseline file instead of the base\'s (the stage handoff)')

    p = sub.add_parser('should-run')
    p.set_defaults(func=cmd_should_run)
    changes(p)

    p = sub.add_parser('reuse')
    p.set_defaults(func=cmd_reuse)
    p.add_argument('--head-is-bot', action='store_true', help='the head commit is the baseline bot\'s')
    p.add_argument('--parent-result', help='the parent commit\'s recorded --result JSON')
    p.add_argument('--result', help='on reuse, write the reused verdict as JSON here')
    changes(p)
    baseline(p, f'the head\'s committed baseline (default: {BASELINE_PATH})')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (CliError, RunSummaryError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'error: {error}', file=sys.stderr)
        return EXIT_ERROR
    except Exception as error:  # noqa: BLE001 - anything unexpected is an error, not a gate failure
        traceback.print_exc()
        print(f'error: unexpected {type(error).__name__}: {error}', file=sys.stderr)
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
