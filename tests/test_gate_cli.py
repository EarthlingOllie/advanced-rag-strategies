"""Gate CLI (WU7) against the saved fixture logs. No eval is run: `run` has Inspect mocked."""
import json
from pathlib import Path

import pytest

import gate_cli
from gate import (
    BASELINE_PATH,
    GATED_STRATEGY,
    Baseline,
    DatasetBaseline,
    SampleEvidence,
    baseline_digest,
    evidence_digest,
    load_baseline,
)
from rag.models import GENERATION_MODEL
from run_summary import read_stage_logs

LOGS = Path(__file__).resolve().parent / 'fixtures' / 'logs'


def cli(*argv):
    return gate_cli.main([str(a) for a in argv])


def paths_file(tmp_path, *paths):
    f = tmp_path / 'changed.txt'
    f.write_text('\n'.join(paths) + '\n')
    return f


def test_retrieval_pass_writes_ratcheted_baseline_and_records_its_digest(tmp_path, capsys):
    baseline, result = tmp_path / 'baseline.json', tmp_path / 'result.json'
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', baseline,
               '--write-baseline', '--result', result)
    assert code == 0
    written = load_baseline(baseline)
    assert written.strategies[GATED_STRATEGY]['handbook_qa'].evidence_hit['s2'].value == 0.5
    recorded = json.loads(result.read_text())
    assert recorded['verdict'] == 'pass' and recorded['baseline_changed'] is True
    assert recorded['baseline_digest'] == baseline_digest(written)
    assert 'passed the retrieval stage' in capsys.readouterr().out


def test_retrieval_regression_fails_naming_sample_baseline_and_new_value(tmp_path, capsys):
    baseline = tmp_path / 'baseline.json'
    evidence = ['28 days of annual leave', 'capped at 40 EUR per day']
    baseline.write_text(Baseline(strategies={GATED_STRATEGY: {'handbook_qa': DatasetBaseline(
        evidence_hit={'s2': SampleEvidence(1.0, evidence_digest(evidence))},
    )}}).to_json())
    before = baseline.read_text()
    result = tmp_path / 'result.json'
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', baseline,
               '--write-baseline', '--result', result)
    assert code == 1
    out = capsys.readouterr().out
    assert 'handbook_qa/s2 evidence_hit: baseline 1, new 0.5' in out
    assert baseline.read_text() == before  # never written on a failure
    assert json.loads(result.read_text())['baseline_digest'] is None


def test_quality_judge_failure_fails_the_gate(tmp_path, capsys):
    code = cli('decide', '--stage', 'quality', '--log-dir', LOGS, '--baseline', tmp_path / 'none.json')
    assert code == 1
    out = capsys.readouterr().out
    assert 'handbook_qa: ' in out and 'judge failures: 1' in out
    assert 'handbook_qa/s2 faithfulness: judge failed to score, grader_failed' in out


def _committed_baseline(tmp_path):
    baseline = tmp_path / 'b.json'
    baseline.write_text(Baseline(strategies={GATED_STRATEGY: {'handbook_qa': DatasetBaseline()}}).to_json())
    return baseline


def test_datasets_and_retrieval_code_together_are_rejected(tmp_path, capsys):
    changed = paths_file(tmp_path, 'evals/data/handbook_qa.jsonl', 'rag/retriever.py')
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', _committed_baseline(tmp_path),
               '--changed-paths', changed)
    assert code == 1
    assert 'change_scope' in capsys.readouterr().out


def test_bootstrap_without_a_baseline_allows_datasets_and_code_and_writes_it(tmp_path, capsys):
    changed = paths_file(tmp_path, 'evals/data/handbook_qa.jsonl', 'rag/retriever.py')
    baseline = tmp_path / 'baseline.json'
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', baseline,
               '--changed-paths', changed, '--write-baseline')
    assert code == 0
    assert 'bootstrap' in capsys.readouterr().out
    assert load_baseline(baseline).strategies[GATED_STRATEGY]['handbook_qa'].evidence_hit


def _git(repo, *args):
    import subprocess
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
                   check=True, capture_output=True)


@pytest.mark.parametrize('base_has_baseline, expected', [(False, 0), (True, 1)])
def test_base_ref_decides_bootstrap_from_the_base_commit(tmp_path, monkeypatch, capsys, base_has_baseline, expected):
    repo = tmp_path / 'repo'
    (repo / 'evals').mkdir(parents=True)
    if base_has_baseline:
        _committed_baseline(tmp_path).replace(repo / BASELINE_PATH)
    (repo / 'README.md').write_text('base\n')
    _git(repo, 'init', '-q', '-b', 'main')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', 'base')
    _git(repo, 'branch', 'base')
    for path in ('evals/data/handbook_qa.jsonl', 'rag/retriever.py'):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text('x\n')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', 'both')
    monkeypatch.setattr(gate_cli, 'ROOT', repo)
    # The working-tree baseline exists in both cases (in CI the retrieval stage writes it);
    # only the base commit decides whether this is a bootstrap.
    baseline = repo / BASELINE_PATH
    if not baseline.exists():
        _committed_baseline(tmp_path).replace(baseline)
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', baseline, '--base-ref', 'base')
    assert code == expected


def test_unreadable_run_is_an_error(tmp_path, capsys):
    assert cli('decide', '--stage', 'quality', '--log-dir', tmp_path, '--baseline', tmp_path / 'b.json') == 2
    assert 'error:' in capsys.readouterr().err


@pytest.mark.parametrize('stage, model', [('retrieval', 'none'), ('quality', GENERATION_MODEL)])
def test_run_evaluates_the_stage_with_its_model_then_decides(tmp_path, monkeypatch, stage, model):
    calls = []
    monkeypatch.setattr(gate_cli, '_stage_tasks', lambda s: [f'{s}-task'])

    def fake_eval(tasks, **kwargs):
        calls.append((tasks, kwargs))
        return read_stage_logs(LOGS, stage)

    monkeypatch.setattr(gate_cli, 'inspect_eval', fake_eval)
    code = cli('run', '--stage', stage, '--log-dir', tmp_path / 'logs', '--baseline', tmp_path / 'b.json')
    assert calls == [([f'{stage}-task'], {'model': model, 'log_dir': str(tmp_path / 'logs')})]
    assert code == (0 if stage == 'retrieval' else 1)


@pytest.mark.parametrize('paths, expected', [(['README.md'], 'false'), (['rag/retriever.py'], 'true')])
def test_should_run(tmp_path, capsys, paths, expected):
    assert cli('should-run', '--changed-paths', paths_file(tmp_path, *paths)) == 0
    assert capsys.readouterr().out.strip() == expected


def _reuse_setup(tmp_path, parent_overrides=()):
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(Baseline(generation_model='g', judge_model='j').to_json())
    parent = {'stage': 'quality', 'verdict': 'pass', 'baseline_changed': True,
              'baseline_digest': baseline_digest(load_baseline(baseline)), 'reasons': []}
    parent.update(dict(parent_overrides))
    parent_file = tmp_path / 'parent.json'
    parent_file.write_text(json.dumps(parent))
    return baseline, parent_file


def test_reuse_when_bot_baseline_only_commit_matches_passing_parent(tmp_path, capsys):
    baseline, parent = _reuse_setup(tmp_path)
    result = tmp_path / 'result.json'
    code = cli('reuse', '--changed-paths', paths_file(tmp_path, BASELINE_PATH), '--head-is-bot',
               '--parent-result', parent, '--baseline', baseline, '--result', result)
    assert code == 0 and capsys.readouterr().out.strip() == 'true'
    assert json.loads(result.read_text())['verdict'] == 'reuse-parent'


@pytest.mark.parametrize('overrides, paths, bot', [
    ({'baseline_digest': 'other'}, [BASELINE_PATH], True),
    ({'verdict': 'fail'}, [BASELINE_PATH], True),
    ({'stage': 'retrieval'}, [BASELINE_PATH], True),
    ({}, [BASELINE_PATH, 'rag/retriever.py'], True),
    ({}, [BASELINE_PATH], False),
])
def test_no_reuse_otherwise(tmp_path, capsys, overrides, paths, bot):
    baseline, parent = _reuse_setup(tmp_path, overrides)
    argv = ['reuse', '--changed-paths', paths_file(tmp_path, *paths), '--parent-result', parent,
            '--baseline', baseline] + (['--head-is-bot'] if bot else [])
    assert cli(*argv) == 0
    assert capsys.readouterr().out.strip() == 'false'


# --- review fixes: baseline from the base, renames, resets, error handling ----------

S2_EVIDENCE = ['28 days of annual leave', 'capped at 40 EUR per day']


def _s2_baseline(value, evidence=S2_EVIDENCE):
    return Baseline(strategies={GATED_STRATEGY: {'handbook_qa': DatasetBaseline(
        evidence_hit={'s2': SampleEvidence(value, evidence_digest(evidence))},
    )}}).to_json()


def _commit(repo, files, email='dev@example.com', message='change'):
    for path, text in files.items():
        target = repo / path
        if text is None:
            target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    import subprocess
    subprocess.run(['git', '-C', str(repo), 'add', '-A'], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=n', '-c', f'user.email={email}',
                    'commit', '-q', '-m', message], check=True, capture_output=True)


def _repo(tmp_path, monkeypatch, base_files):
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git(repo, 'init', '-q', '-b', 'main')
    _commit(repo, {'README.md': 'base\n', **base_files}, message='base')
    _git(repo, 'branch', 'base')
    monkeypatch.setattr(gate_cli, 'ROOT', repo)
    return repo


def test_base_ref_lists_both_sides_of_a_rename_and_unquoted_paths(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path, monkeypatch, {'rag/x.py': 'x = 1\n' * 20})
    (repo / 'lib').mkdir()
    _git(repo, 'mv', 'rag/x.py', 'lib/x.py')
    _commit(repo, {'docs/été.md': 'y\n'}, message='move')
    assert gate_cli._changed_paths(gate_cli.build_parser().parse_args(['should-run', '--base-ref', 'base'])) == [
        'docs/été.md', 'lib/x.py', 'rag/x.py',
    ]
    assert cli('should-run', '--base-ref', 'base') == 0
    assert capsys.readouterr().out.strip() == 'true'


def test_changed_paths_file_may_be_nul_separated(tmp_path, capsys):
    f = tmp_path / 'changed.bin'
    f.write_bytes(b'README.md\0rag/\xc3\xa9.py\0')
    assert cli('should-run', '--changed-paths', f) == 0
    assert capsys.readouterr().out.strip() == 'true'


def test_base_ref_compares_against_the_base_baseline_not_the_head(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path, monkeypatch, {BASELINE_PATH: _s2_baseline(1.0)})
    # The bot's commit may change the head baseline; the run is still compared against the base.
    _commit(repo, {BASELINE_PATH: _s2_baseline(0.0)}, email=gate_cli.BOT_EMAIL)
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--base-ref', 'base')
    assert code == 1
    assert 'handbook_qa/s2 evidence_hit: baseline 1, new 0.5' in capsys.readouterr().out


def test_head_baseline_edited_by_a_non_bot_commit_fails(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path, monkeypatch, {BASELINE_PATH: _s2_baseline(1.0)})
    _commit(repo, {BASELINE_PATH: _s2_baseline(0.0), 'rag/retriever.py': 'x\n'})
    result = tmp_path / 'result.json'
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--base-ref', 'base', '--result', result)
    assert code == 1
    out = capsys.readouterr().out
    assert 'baseline_edited' in out and 'dev@example.com' in out
    assert any('baseline_edited' in r for r in json.loads(result.read_text())['reasons'])


def test_non_bot_edit_that_is_reverted_is_fine(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, {BASELINE_PATH: _s2_baseline(0.5)})
    _commit(repo, {BASELINE_PATH: _s2_baseline(0.0)})
    _commit(repo, {BASELINE_PATH: _s2_baseline(0.5)})
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--base-ref', 'base') == 0


@pytest.mark.parametrize('email, expected', [('dev@example.com', 1), (gate_cli.BOT_EMAIL, 0)])
def test_bootstrap_with_a_head_baseline_is_only_allowed_from_the_bot(tmp_path, monkeypatch, capsys, email, expected):
    repo = _repo(tmp_path, monkeypatch, {})
    _commit(repo, {BASELINE_PATH: _s2_baseline(0.0)}, email=email)
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--base-ref', 'base') == expected
    if expected:
        assert 'baseline_edited' in capsys.readouterr().out


def test_bot_email_is_configurable(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, {})
    _commit(repo, {BASELINE_PATH: _s2_baseline(0.0)}, email='other-bot@example.com')
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--base-ref', 'base',
               '--bot-email', 'other-bot@example.com') == 0


def test_bootstrap_write_baseline_defaults_to_the_repo_baseline(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, {})
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--base-ref', 'base', '--write-baseline') == 0
    assert load_baseline(repo / BASELINE_PATH).strategies[GATED_STRATEGY]['handbook_qa'].evidence_hit


def test_baseline_ref_overrides_the_ref_the_baseline_is_read_from(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path, monkeypatch, {})
    _commit(repo, {BASELINE_PATH: _s2_baseline(1.0)}, email=gate_cli.BOT_EMAIL)
    _git(repo, 'branch', 'other')
    code = cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline-ref', 'other')
    assert code == 1
    assert 'baseline 1, new 0.5' in capsys.readouterr().out


def test_baseline_path_is_the_stage_handoff_and_overrides_the_base(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {BASELINE_PATH: _s2_baseline(0.5)})
    handoff = tmp_path / 'retrieval-baseline.json'
    handoff.write_text(_s2_baseline(1.0))
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--base-ref', 'base',
               '--baseline', handoff) == 1


def test_baseline_path_and_baseline_ref_together_are_an_error(tmp_path, capsys):
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', tmp_path / 'b.json',
               '--baseline-ref', 'main') == 2


def test_evidence_resets_are_printed_and_recorded(tmp_path, capsys):
    baseline, result = tmp_path / 'baseline.json', tmp_path / 'result.json'
    baseline.write_text(_s2_baseline(1.0, evidence=['an older quote']))
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', baseline, '--result', result) == 0
    assert 'handbook_qa/s2 evidence re-baselined: 1 -> 0.5' in capsys.readouterr().out
    assert json.loads(result.read_text())['evidence_resets'] == ['handbook_qa/s2 evidence re-baselined: 1 -> 0.5']


def test_unexpected_exception_is_an_error_not_a_gate_failure(tmp_path, monkeypatch, capsys):
    def boom(*_):
        raise KeyError('evidence_hash')
    monkeypatch.setattr(gate_cli, 'summarize', boom)
    assert cli('decide', '--stage', 'retrieval', '--log-dir', LOGS, '--baseline', tmp_path / 'b.json') == 2
    assert 'KeyError' in capsys.readouterr().err


def test_reuse_error_falls_back_to_running_the_evals(tmp_path, capsys):
    baseline, parent = _reuse_setup(tmp_path)
    parent.write_text('{not json')
    code = cli('reuse', '--changed-paths', paths_file(tmp_path, BASELINE_PATH), '--head-is-bot',
               '--parent-result', parent, '--baseline', baseline)
    captured = capsys.readouterr()
    assert code == 0 and captured.out.strip() == 'false'
    assert 'running the evals' in captured.err
