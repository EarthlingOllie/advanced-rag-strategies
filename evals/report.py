import sys
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

COMPARE_LOG_DIR = Path(__file__).resolve().parent / 'logs' / 'compare'

METRICS = ['evidence_hit', 'context_recall', 'context_precision', 'faithfulness', 'factual_correctness']

def latest_run() -> Path:
    runs = [path for path in COMPARE_LOG_DIR.glob('*') if path.is_dir()]
    if not runs:
        sys.exit(f'No runs found in {COMPARE_LOG_DIR}. Run evals/compare.py first.')
    return max(runs)

def main() -> None:
    run_dir: Path = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
    rows: dict[str, list[tuple[str, dict]]] = {}

    print(str(run_dir))

    for info in list_eval_logs(str(run_dir)):
        log = read_eval_log(info, header_only=True)
        if log.status != 'success' or not log.results:
            continue

        args = log.eval.task_args
        scores = { score.name: score for score in log.results.scores }
        rows.setdefault(args['dataset'], []).append((args['strategy'], scores))

    for dataset, results in sorted(rows.items()):
        print(f'\n{dataset}')
        print(f'{"strategy":<16}' + ''.join(f'{name:>22}' for name in METRICS))
        for strategy, scores in sorted(results):
            cells = []
            for name in METRICS:
                score = scores.get(name)
                if score is None or 'mean' not in score.metrics:
                    cells.append(f'{"-":>22}')
                    continue
                mean = score.metrics['mean'].value
                stderr = score.metrics['stderr'].value
                cells.append(f'{mean:>9.3f} ± {stderr:<5.3f} n={score.scored_samples:<3}')
            print(f'{strategy:<16}' + ''.join(cells))

if __name__ == '__main__':
    main()