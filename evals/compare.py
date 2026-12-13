from datetime import datetime
from pathlib import Path

from inspect_ai import eval_set
from rag.models import GENERATION_MODEL
from rag_eval import rag_eval
from strategies import STRATEGIES

LOG_DIR = Path(__file__).resolve().parent / 'logs' / 'compare' / datetime.now().strftime('%Y-%m-%dT%H-%M')

if __name__ == '__main__':
    success, logs = eval_set(
        tasks=[rag_eval(strategy=strategy, dataset=dataset) for strategy in STRATEGIES for dataset in ('handbook_qa', 'generated_qa')],
        log_dir=str(LOG_DIR),
        model=GENERATION_MODEL
    )

    for log in logs:
        print(log.eval.task_args['strategy'], log.status)