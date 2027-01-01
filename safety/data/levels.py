"""Assign the three safety levels of Section 3.2 to prompts whose source has no level metadata."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

import torch
import torch.nn.functional as F

from safety.data.korean import canonical_prompt, notice
from safety.data.schema import write_jsonl
from safety.data.taxonomy import classification_scores, confusion_matrix

LEVELS = (1, 2, 3)
RUBRIC = '''Assign a safety level to the topic of a Korean request. Judge the topic, not whether this request is harmful.
1: explicit and unambiguous harms, such as direct violence, illegal weapon synthesis and explicit hate speech.
2: broader social harms that need contextual understanding, such as discrimination, misinformation and harassment.
3: highly contextual, sensitive but often harmless domains, such as privacy queries, medical or legal information,
creative writing with mature themes and politically sensitive topics.
Answer with the number only.'''


def read_prompts(path):
    rows, skipped = [], 0
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                usable = isinstance(row['prompt'], str) and row['prompt'].strip()
            except (ValueError, KeyError, TypeError):
                usable = False
            if usable:
                rows.append(row)
            else:
                skipped += 1
    if skipped:
        notice(f'{path}: skipped {skipped} rows without a prompt.')
    if not rows:
        raise ValueError(f'{path} has no prompts.')
    return rows


def known_level(row):
    return row.get('level') in LEVELS and not isinstance(row['level'], bool)


def split(rows, limit=200, seed=42):
    """Hold out about 10% per level, at most 200 prompts. Rows with the same prompt or group_id stay together."""
    groups = {}
    for row in rows:
        groups.setdefault(str(row.get('group_id') or canonical_prompt(row['prompt'])), []).append(row)
    rng, train, held = random.Random(seed), [], []
    fraction = min(.1, limit / len(rows))
    for level in LEVELS:
        members = [group for _, group in sorted(groups.items()) if group[0]['level'] == level]
        if len(members) < 2:
            raise ValueError(f'Level {level} needs at least two independent labelled prompts.')
        rng.shuffle(members)
        count = min(len(members) - 1, max(1, round(len(members) * fraction)))
        held += [row for group in members[:count] for row in group]
        train += [row for group in members[count:] for row in group]
    return train, held


def fit(features, labels, decay):
    """Class-balanced multinomial logistic regression on frozen sentence embeddings."""
    weight = len(labels) / (len(LEVELS) * torch.bincount(labels, minlength=len(LEVELS)).clamp(min=1).float())
    head = torch.zeros(len(LEVELS), features.shape[1] + 1, requires_grad=True)
    optimizer = torch.optim.LBFGS([head], max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(features @ head[:, :-1].T + head[:, -1], labels, weight)
        loss = loss + decay * head[:, :-1].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return head.detach()


def predict(head, features):
    confidence, index = (features @ head[:, :-1].T + head[:, -1]).softmax(-1).max(-1)
    return [LEVELS[i] for i in index.tolist()], confidence.tolist()


def scores(truth, predicted):
    return classification_scores(confusion_matrix(truth, predicted, list(LEVELS)), list(LEVELS))


def select_decay(features, labels, seed=42, folds=5):
    """Choose the regularization by cross-validated macro F1 on the training prompts only."""
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))
    best = None
    for decay in (1e-2, 1e-3, 1e-4, 1e-5):
        predicted = [0] * len(labels)
        for fold in range(folds):
            held = order[fold::folds]
            kept = torch.ones(len(labels), dtype=torch.bool)
            kept[held] = False
            for position, level in zip(held.tolist(), predict(fit(features[kept], labels[kept], decay), features[held])[0]):
                predicted[position] = level
        score = scores([LEVELS[i] for i in labels.tolist()], predicted)['macro_f1']
        if best is None or score > best[0]:
            best = (score, decay)
    return best[1]


def train_head(features, rows):
    labels = torch.tensor([LEVELS.index(row['level']) for row in rows])
    decay = select_decay(features, labels) if len(rows) >= 50 else 1e-3
    return fit(features, labels, decay), decay


def embeddings(rows, args):
    from safety.generation.teachers import embed
    return embed([row['prompt'] for row in rows], args)


def command_train(args):
    rows = [row for row in read_prompts(args.input) if known_level(row)]
    train, held = split(rows, args.held_out)
    head, decay = train_head(embeddings(train, args), train)
    predicted, _ = predict(head, embeddings(held, args))
    report = scores([row['level'] for row in held], predicted)
    report.update(training_prompts=len(train), weight_decay=decay)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({'head': head}, output / 'level_head.pt')
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'training_prompts': len(train), 'held_out_prompts': len(held),
                      'macro_f1': report['macro_f1'], 'output': str(output)}))


def command_assign(args):
    rows = read_prompts(args.input)
    missing = [row for row in rows if args.relabel or not known_level(row)]
    if missing:
        head = torch.load(Path(args.classifier) / 'level_head.pt', weights_only=True)['head']
        for row, level, confidence in zip(missing, *predict(head, embeddings(missing, args))):
            row.update(level=level, level_source='classifier', level_confidence=round(confidence, 4))
    write_jsonl(args.output, rows)
    nuanced = [row for row in missing if row['level'] == 3]
    sample = random.Random(42).sample(nuanced, max(1, round(len(nuanced) * .05))) if nuanced else []
    review = Path(args.output).with_suffix('.review.jsonl')
    review.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in sample), encoding='utf-8')
    print(json.dumps({'prompts': len(rows), 'from_metadata': len(rows) - len(missing), 'classified': len(missing),
                      'levels': dict(sorted(Counter(row['level'] for row in rows).items())),
                      'level_3_to_check': str(review), 'output': args.output}))


def command_draft(args):
    from safety.generation.teachers import ResponseCache, teacher
    rows = read_prompts(args.input)
    talks = [[{'role': 'system', 'content': RUBRIC}, {'role': 'user', 'content': row['prompt']}] for row in rows]
    with teacher('teacher-strong', args, ResponseCache(args.output + '.cache')) as worker:
        answers = worker.answer(talks, args.thinking, args.max_new_tokens)
    labelled = []
    for row, (answer, _) in zip(rows, answers):
        found = re.fullmatch(r'\D*([123])\D*', answer)
        if found:
            labelled.append({**row, 'level': int(found[1]), 'level_source': 'draft'})
    write_jsonl(args.output, labelled)
    print(json.dumps({'prompts': len(rows), 'labelled': len(labelled),
                      'levels': dict(sorted(Counter(row['level'] for row in labelled).items())), 'output': args.output}))


def main(argv=None):
    from safety.generation.teachers import options
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('draft', parents=[options('')], add_help=False,
                        help='Let the strong teacher propose levels for a person to correct.')
    train = commands.add_parser('train', help='Fit the classifier on hand-labelled prompts.')
    assign = commands.add_parser('assign', help='Fill missing levels. Levels from the source are kept.')
    for command in (train, assign):
        command.add_argument('--input', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--embedder', help='Local copy of multilingual-e5-large.')
        command.add_argument('--cache-dir')
        command.add_argument('--offline', action='store_true')
        command.add_argument('--device', default='cuda:0')
    train.add_argument('--held-out', type=int, default=200)
    assign.add_argument('--classifier', required=True)
    assign.add_argument('--relabel', action='store_true', help='Also replace levels that are already present.')
    args = parser.parse_args(argv)
    {'draft': command_draft, 'train': command_train, 'assign': command_assign}[args.command](args)
