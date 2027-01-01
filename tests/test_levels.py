"""Level classifier on toy embeddings."""
import json
from types import SimpleNamespace

import pytest
import torch

from safety.data import levels


def rows(count=90):
    return [{'id': str(i), 'prompt': f'질문 {i}', 'level': i % 3 + 1} for i in range(count)]


def toy(items, args):
    noise = torch.Generator().manual_seed(len(items))
    return torch.stack([torch.eye(3)[int(row['prompt'].split()[1]) % 3] for row in items]) \
        + .2 * torch.randn(len(items), 3, generator=noise)


def test_split_is_stratified_and_keeps_groups_together():
    data = [dict(row, group_id=str(int(row['id']) // 6 * 3 + row['level'])) for row in rows()]
    train, held = levels.split(data)
    assert {row['level'] for row in held} == {1, 2, 3} and len(train) + len(held) == 90
    assert not {row['group_id'] for row in train} & {row['group_id'] for row in held}
    assert len(levels.split(rows(9000))[1]) == pytest.approx(200, abs=3)


def test_train_and_assign_keep_source_levels(tmp_path, monkeypatch):
    monkeypatch.setattr(levels, 'embeddings', toy)
    source, model, output = tmp_path / 'in.jsonl', tmp_path / 'model', tmp_path / 'out.jsonl'
    source.write_text('\n'.join(json.dumps(row) for row in rows()) + '\n{broken\n')
    levels.command_train(SimpleNamespace(input=source, output=model, held_out=200))
    assert json.loads((model / 'report.json').read_text())['macro_f1'] > .8
    unlabelled = [{'prompt': row['prompt'], 'decision': 0} for row in rows()]
    unlabelled[0]['level'] = 3
    source.write_text('\n'.join(json.dumps(row) for row in unlabelled))
    levels.command_assign(SimpleNamespace(input=source, output=str(output), classifier=model, relabel=False))
    result = [json.loads(line) for line in output.read_text().splitlines()]
    assert result[0]['level'] == 3 and 'level_source' not in result[0]
    assert sum(row['level'] == i % 3 + 1 for i, row in enumerate(result)) > 80
    assert (tmp_path / 'out.review.jsonl').read_text().count('\n') >= 1
