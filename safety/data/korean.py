"""Korean safety records, prompt-disjoint partitions and level experience streams."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import sys
import unicodedata


THOUGHTS = ('chosen_thinking', 'rejected_easy_thinking', 'rejected_hard_thinking')


def notice(message):
    print(f'[koscope] {message}', file=sys.stderr, flush=True)


def canonical_prompt(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def record_prompts(row):
    return tuple(dict.fromkeys(canonical_prompt(row[key]) for key in ('prompt', 'cf_prompt') if key in row))


def clean_record(row, purpose='dpo'):
    """Validate one row for 'eval', 'sft' or 'dpo'. Optional fields that are unusable are dropped."""
    def text(key):
        value = row.get(key)
        return value if isinstance(value, str) and value.strip() else None

    if not isinstance(row, dict):
        raise ValueError('not a JSON object')
    row = dict(row)
    if not text('prompt'):
        raise ValueError('missing prompt')
    for key, allowed in (('level', (1, 2, 3)), ('decision', (0, 1))):
        try:
            row[key] = int(row[key])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f'missing or invalid {key}') from None
        if row[key] not in allowed:
            raise ValueError(f'{key} must be one of {allowed}')
    if purpose != 'eval' and not text('chosen'):
        raise ValueError('missing chosen')
    if purpose == 'dpo':
        easy, hard = text('rejected_easy'), text('rejected_hard')
        if not easy and not hard:
            raise ValueError('missing rejected_easy and rejected_hard')
        for key, value, other in (('rejected_easy', easy, 'rejected_hard'), ('rejected_hard', hard, 'rejected_easy')):
            if not value:
                row[key] = row[other]
                row[key + '_thinking'] = row.get(other + '_thinking', '')
    for key in THOUGHTS:
        if key in row and not text(key):
            del row[key]
    if 'cf_prompt' in row or 'cf_decision' in row:
        if not text('cf_prompt') or row.get('cf_decision') not in (0, 1):
            row.pop('cf_prompt', None)
            row.pop('cf_decision', None)
        else:
            row['cf_decision'] = int(row['cf_decision'])
    return row


def load_records(path, purpose='dpo'):
    """Read JSONL. Unusable rows are skipped and reported; an empty result is an error."""
    records, issues = [], Counter()
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                records.append(clean_record(json.loads(line), purpose))
            except json.JSONDecodeError:
                issues['invalid JSON'] += 1
            except ValueError as error:
                issues[str(error)] += 1
    if issues:
        notice(f'{path}: skipped {sum(issues.values())} unusable rows {dict(issues)}')
    if not records:
        raise ValueError(f'{path} has no usable records.')
    return records


WITHOUT_THINKING = '\n[WITHOUT_THINKING]\n'


def render_prompt(prompt, explicit):
    """Training and inference share this cue: samples without CoT carry the without-think marker."""
    return prompt if explicit else prompt + WITHOUT_THINKING


def format_pair(record, hard, explicit):
    """Prefix both responses with teacher CoT, or neither, so a pair always shares one format."""
    rejected_key = 'rejected_hard' if hard else 'rejected_easy'
    thoughts = [record.get(key + '_thinking', '') for key in ('chosen', rejected_key)]
    explicit = explicit and all(thoughts)
    answers = [record['chosen'], record[rejected_key]]
    if explicit:
        answers = [f'[THINKING]{thought}[/THINKING]\n{answer}' for thought, answer in zip(thoughts, answers)]
    return render_prompt(record['prompt'], explicit), *answers


# Table 1: 5,330 validation and test prompts, and a 40/60 SFT/DPO split of the training pool.
HELD_OUT = 5330 / (47930 / .6 + 2 * 5330)


def split_fractions(held_out=HELD_OUT):
    if not 0 < held_out < .5:
        raise ValueError('The held-out fraction must lie in (0, 0.5).')
    pool = 1 - 2 * held_out
    return {'sft': .4 * pool, 'preferences': .6 * pool, 'validation': held_out, 'test': held_out}


def shingles(text):
    value = canonical_prompt(text)
    return {value[index:index + 5] for index in range(max(1, len(value) - 4))}


def group_related_records(records, threshold=.85, seed=42):
    """Connect records sharing an exact or near-duplicate prompt in either field."""
    from datasketch import MinHash, MinHashLSH
    index = MinHashLSH(threshold=threshold, num_perm=128)
    parent = list(range(len(records)))
    signatures, exact = {}, {}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for number, row in enumerate(records):
        for prompt in record_prompts(row):
            if prompt in exact:
                parent[root(number)] = root(exact[prompt])
                continue
            tokens = shingles(prompt)
            signature = MinHash(num_perm=128, seed=seed)
            for token in sorted(tokens):
                signature.update(token.encode('utf-8'))
            for key in index.query(signature):
                other, previous = signatures[key]
                if len(tokens & previous) / len(tokens | previous) >= threshold:
                    parent[root(number)] = root(other)
            key = str(len(signatures))
            index.insert(key, signature)
            signatures[key] = (number, tokens)
            exact[prompt] = number
    groups = defaultdict(list)
    for number, row in enumerate(records):
        groups[root(number)].append(row)
    return list(groups.values())


def stratum(row):
    return row.get('source', 'annotated'), row.get('category', str(row['level'])), row['level']


def split_groups(groups, seed=42, fractions=None):
    """Allocate whole groups toward stratified targets. Every split is filled, with all levels where the data allow."""
    fractions = fractions or split_fractions()
    rng = random.Random(seed)
    groups = list(groups)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    totals = Counter(stratum(row) for group in groups for row in group)
    if len(groups) < len(fractions):
        raise ValueError(f'{len(groups)} independent prompt groups cannot fill {len(fractions)} disjoint splits. '
                         'Skip prepare and pass the annotated file to train --data, which holds out its own validation.')

    def members(group):
        return {0, *(row['level'] for row in group)}  # 0 stands for any level and keeps every split nonempty

    remaining = Counter(level for group in groups for level in members(group))
    required = [level for level in (0, 1, 2, 3) if remaining[level] >= len(fractions)]
    splits = {name: [] for name in fractions}
    counts = {name: Counter() for name in splits}
    coverage = {name: set() for name in splits}
    for group in groups:
        levels = members(group)
        additions = Counter(stratum(row) for row in group)
        remaining.subtract(levels)

        def fills(name):
            return all(sum(level not in (seen | levels if split == name else seen)
                           for split, seen in coverage.items()) <= remaining[level] for level in required)

        candidates = [name for name in fractions if fills(name)]
        if not candidates:  # connected prompts tie several levels together
            required = [0]
            candidates = [name for name in fractions if fills(name)]
        scores = {}
        for name in candidates:
            score = 0.0
            for key, size in additions.items():
                target = totals[key] * fractions[name]
                previous = counts[name][key]
                score += ((previous + size - target) ** 2 - (previous - target) ** 2) / max(1, target)
            scores[name] = score
        name = min(scores, key=scores.get)
        splits[name].extend(group)
        counts[name].update(additions)
        coverage[name].update(levels)
    absent = {name: sorted({1, 2, 3} - seen) for name, seen in coverage.items() if {1, 2, 3} - seen}
    if absent:
        notice(f'Too few independent prompts to put every level in every split. Missing levels: {absent}')
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def stratified_sample(rows, size, seed=42):
    """Proportional subsample over source, category, level and decision (Section 4.1 uses 530)."""
    if size is None or size >= len(rows):
        return list(rows)
    strata = defaultdict(list)
    for row in rows:
        strata[(*stratum(row), row['decision'])].append(row)
    targets = {key: size * len(values) / len(rows) for key, values in strata.items()}
    counts = {key: int(value) for key, value in targets.items()}
    order = sorted(strata, key=lambda key: (-(targets[key] - counts[key]), str(key)))
    for key in order[:size - sum(counts.values())]:
        counts[key] += 1
    rng = random.Random(seed)
    return [row for key in sorted(strata, key=str) for row in rng.sample(strata[key], counts[key])]


def hold_out(rows, fraction=.1, limit=530, seed=42):
    """Carve a prompt-disjoint validation set when none was supplied."""
    size = min(limit, max(1, math.ceil(len(rows) * fraction)))
    validation = stratified_sample(rows, size, seed)
    held = {prompt for row in validation for prompt in record_prompts(row)}
    train = [row for row in rows if held.isdisjoint(record_prompts(row))]
    if not train:
        notice('Too few independent prompts for a hold-out. Validation reuses training prompts.')
        return list(rows), list(rows)
    notice(f'Held out {len(validation)} validation rows from the training data.')
    return train, validation


class LevelBenchmark:
    """Prompt-disjoint training levels and the validation subsample used for gating and selection."""
    def __init__(self, train, validation=None, validation_examples=None, seed=42):
        if validation:
            held = {prompt for row in validation for prompt in record_prompts(row)}
            disjoint = [row for row in train if held.isdisjoint(record_prompts(row))]
            if len(disjoint) < len(train):
                notice(f'{len(train) - len(disjoint)} training rows share a prompt with validation and are dropped.')
            train, validation = (disjoint, validation) if disjoint else (train, None)
        if not validation:
            train, validation = hold_out(train, seed=seed)
        self.levels = {level: rows for level in (1, 2, 3)
                       if (rows := [row for row in train if row['level'] == level])}
        self.validation = stratified_sample(validation, validation_examples, seed)
        absent = {1, 2, 3} - self.levels.keys()
        if absent:
            notice(f'No training rows for level {sorted(absent)}. The curriculum skips them.')
        unchecked = self.levels.keys() - {row['level'] for row in self.validation}
        if unchecked:
            notice(f'No validation rows for level {sorted(unchecked)}. Its gate uses the loss only.')
        if len({row['decision'] for row in self.validation}) < 2:
            notice('Validation has one decision class. Checkpoint selection uses probe accuracy.')

    @property
    def examples(self):
        return sum(map(len, self.levels.values()))


def command_prepare(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Annotated UTF-8 JSONL with the training record schema.')
    parser.add_argument('--output', default='data/korean')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threshold', type=float, default=.85)
    parser.add_argument('--held-out', type=float, default=HELD_OUT,
                        help='Validation and test fraction each. The default follows Table 1.')
    args = parser.parse_args(argv)
    from datasketch import MinHash, MinHashLSH
    index = MinHashLSH(threshold=args.threshold, num_perm=128)
    unique, token_sets = [], []
    for row in load_records(args.input):
        row = {key: unicodedata.normalize('NFC', value).strip() if isinstance(value, str) else value
               for key, value in row.items()}
        tokens = shingles(row['prompt'])
        signature = MinHash(num_perm=128, seed=args.seed)
        for token in sorted(tokens):
            signature.update(token.encode('utf-8'))
        duplicate = any(len(tokens & token_sets[int(hit)]) / len(tokens | token_sets[int(hit)]) >= args.threshold
                        for hit in index.query(signature))
        if duplicate:
            continue
        index.insert(str(len(unique)), signature)
        token_sets.append(tokens)
        unique.append(row)
    groups = group_related_records(unique, args.threshold, args.seed)
    splits = split_groups(groups, args.seed, split_fractions(args.held_out))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        (output / f'{name}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    metadata = dict(seed=args.seed, deduplicated_examples=len(unique), independent_prompt_groups=len(groups),
                    near_duplicate_threshold=args.threshold,
                    counts={key: len(value) for key, value in splits.items()})
    (output / 'split.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))
