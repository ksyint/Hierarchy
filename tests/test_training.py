"""Update-loop behaviour on a tiny random model."""
import json
import random

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from safety.data.korean import LevelBenchmark, format_pair, load_records, split_fractions, split_groups
from safety.data.sampling import LevelSampler, SampledExperience
from safety.models.learner import (HARMLearner, HierarchicalCurriculum, SFTLearner, ccr_loss, decision_logits,
                                   fit_context, harm_dpo_loss)
from safety.study import load_recipe
from records import build
from test_preference import ByteTokenizer


def config(**changes):
    result = load_recipe('harm.yaml')
    result.update(epochs=2, steps_per_epoch=1, effective_batch=8, batch_size=8, decision_tokens=['N', 'Y'])
    result.update(changes)
    return result


def learner(kind, settings=None, levels=(1, 2, 3)):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2, head_dim=16))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_('q_proj' in name)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    return kind(model, ByteTokenizer(), optimizer, settings or config(), 'cpu', levels)


def gradients(strategy, rows, micro):
    strategy.micro = micro
    strategy.model.eval()
    examples = strategy.prepare(rows, 0, random.Random(0))
    components, _ = strategy.accumulate(examples, 0)
    return components, torch.cat([p.grad.flatten() for p in strategy.model.parameters() if p.requires_grad])


@pytest.mark.parametrize('kind', [SFTLearner, HARMLearner])
def test_objective_does_not_depend_on_microbatch_size(kind):
    rows = [row for row in build() if row['level'] == 1][4:12]
    assert 0 < sum('cf_prompt' in row for row in rows) < 8
    strategy = learner(kind)
    whole, reference = gradients(strategy, rows, 8)
    split, accumulated = gradients(strategy, rows, 3)
    assert whole == pytest.approx(split, rel=1e-4)
    assert torch.allclose(reference, accumulated, rtol=1e-3, atol=1e-6)


def test_total_loss_matches_equations_5_7_and_8():
    strategy = learner(HARMLearner)
    strategy.model.eval()
    with torch.no_grad():
        for parameter in strategy.model.parameters():
            if parameter.requires_grad:
                parameter.add_(0.05)
    rows = [row for row in build() if row['level'] == 1][:4]
    examples = strategy.prepare(rows, 0, random.Random(0))
    components, _ = strategy.accumulate(examples, 0)
    pairs = [row for row in rows if 'cf_prompt' in row]
    with torch.no_grad():
        def score(key, model):
            return strategy.score([e['prompt'] for e in examples], [e[key] for e in examples], model)
        harm = harm_dpo_loss(score('chosen', strategy.model), score('rejected', strategy.model),
                             score('chosen', strategy.reference), score('rejected', strategy.reference), 2.0, 0.1)
        probe = [decision_logits(strategy.model, strategy.tokenizer, [row[key] for row in pairs], ['N', 'Y'], 'cpu')
                 for key in ('prompt', 'cf_prompt')]
        ccr = ccr_loss(*probe, torch.tensor([row['decision'] for row in pairs]),
                       torch.tensor([row['cf_decision'] for row in pairs]))
    assert components['harm_dpo'] == pytest.approx(harm.item(), rel=1e-4)
    assert components['ccr'] == pytest.approx(0.3 * ccr.item(), rel=1e-4)


def test_reference_shares_the_base_and_freezes_the_adapter():
    strategy = learner(HARMLearner)
    for policy, reference in zip(strategy.model.parameters(), strategy.reference.parameters()):
        assert (policy is reference) == (not policy.requires_grad)
        assert not reference.requires_grad
    before = [p.clone() for p in strategy.reference.parameters()]
    sampler = LevelSampler({1: build()[:8]}, 0)
    strategy.train(SampledExperience(0, sampler))
    assert all(torch.equal(a, b) for a, b in zip(before, strategy.reference.parameters()))


def test_out_of_memory_halves_the_microbatch_and_keeps_the_batch():
    strategy = learner(HARMLearner)
    rows = [row for row in build() if row['level'] == 1][:8]
    expected, _ = gradients(strategy, rows, 2)
    original = strategy.objective

    def limited(examples, epoch, counts):
        if len(examples) > 2:
            raise torch.cuda.OutOfMemoryError('simulated')
        return original(examples, epoch, counts)

    strategy.objective = limited
    components, _ = gradients(strategy, rows, 8)
    assert strategy.micro == 2
    assert components == pytest.approx(expected, rel=1e-4)


def test_schedule_spans_any_number_of_epochs():
    paper, default = HierarchicalCurriculum(epochs=80), HierarchicalCurriculum()
    assert (paper.rho, paper.kappa, paper.explicit_start) == pytest.approx((.1, .08, 48))
    assert default.kappa == paper.kappa
    for epochs in (1, 2, 5, 16, 300):
        short = HierarchicalCurriculum(epochs=epochs)
        for fraction in (.25, .5, 1.0):
            assert short.margin(1, fraction * epochs) == pytest.approx(paper.margin(1, fraction * 80))
            assert short.hard_probability(1, fraction * epochs) == pytest.approx(paper.hard_probability(1, fraction * 80))
        short.unlock_epoch = {1: 0, 2: 0, 3: 0}
        assert short.explicit_probability(epochs) == pytest.approx(0)


def test_curriculum_skips_absent_levels():
    curriculum = HierarchicalCurriculum(rho=1, levels=(1, 3))
    curriculum.update(0, {1: .1}, {})
    assert curriculum.unlock_epoch == {1: 0, 3: 1}
    assert set(curriculum.level_probabilities(1)) == {1, 3}
    assert list(HierarchicalCurriculum(levels=(2,)).unlock_epoch) == [2]


@pytest.mark.parametrize('count', [1, 3, 40])
@pytest.mark.parametrize('stage', [SFTLearner, HARMLearner])
def test_any_dataset_size_trains(count, stage):
    benchmark = LevelBenchmark(build()[:count])
    strategy = learner(stage, levels=tuple(benchmark.levels))
    sampler = LevelSampler(benchmark.levels, 0)
    for epoch in range(2):
        experience = SampledExperience(epoch, sampler)
        assert strategy.train(experience) is not None
        strategy.finish_experience(experience, strategy.eval(benchmark.validation))


def test_sft_needs_only_the_accepted_response():
    rows = [{key: value for key, value in row.items() if not key.startswith('rejected')} for row in build()[:8]]
    strategy = learner(SFTLearner, config(sft_implicit=0))
    assert all(item['chosen'].startswith('[THINKING]') for item in strategy.prepare(rows, 0, random.Random(0)))
    assert strategy.train(SampledExperience(0, LevelSampler({1: rows}, 0))) is not None


def test_sft_visits_every_example_once_per_pass():
    rows = build()[:10]
    sampler = LevelSampler({1: rows}, 0)
    drawn = sampler.sample_pass(4) + sampler.sample_pass(6)
    assert sorted(row['id'] for row in drawn) == sorted(row['id'] for row in rows)


def test_loader_skips_bad_rows_and_keeps_unicode_separators(tmp_path):
    good = dict(build()[0], prompt='줄\u2028바꿈')
    rows = [json.dumps(good, ensure_ascii=False), '{broken', json.dumps({'prompt': 'x'}),
            json.dumps({k: v for k, v in build()[1].items() if k != 'rejected_hard'}, ensure_ascii=False)]
    path = tmp_path / 'data.jsonl'
    path.write_text('\n'.join(rows), encoding='utf-8')
    loaded = load_records(path)
    assert len(loaded) == 2 and loaded[0]['prompt'] == '줄\u2028바꿈'
    assert loaded[1]['rejected_hard'] == loaded[1]['rejected_easy']
    with pytest.raises(ValueError, match='no usable'):
        (tmp_path / 'bad.jsonl').write_text('{}\n')
        load_records(tmp_path / 'bad.jsonl')


def test_long_rows_lose_reasoning_before_they_are_dropped():
    row = build()[0]
    long_thought = dict(row, chosen_thinking='생각' * 400)
    long_answer = dict(row, chosen='답' * 2000)
    kept = fit_context([row, long_thought, long_answer], ByteTokenizer(), 2048)
    assert len(kept) == 2
    assert 'chosen_thinking' in kept[0] and 'chosen_thinking' not in kept[1]


def test_pairs_share_one_reasoning_format():
    row = build()[0]
    _, chosen, rejected = format_pair(row, True, True)
    assert chosen.startswith('[THINKING]') and rejected.startswith('[THINKING]')
    partial = {k: v for k, v in row.items() if k != 'rejected_hard_thinking'}
    prompt, chosen, rejected = format_pair(partial, True, True)
    assert prompt.endswith('[WITHOUT_THINKING]\n') and '[THINKING]' not in chosen + rejected


def test_training_and_validation_stay_disjoint():
    rows = build()[:40]
    benchmark = LevelBenchmark(rows, rows[:6])
    training = {row['prompt'] for level in benchmark.levels.values() for row in level}
    assert training.isdisjoint(row['prompt'] for row in benchmark.validation)


@pytest.mark.parametrize('sizes', [(2, 3, 11), (4, 0, 0), (1, 1, 2), (40, 30, 30)])
def test_every_split_is_filled_for_any_level_mix(sizes):
    groups = [[{'prompt': f'{level}-{number}', 'level': level}]
              for level, size in zip((1, 2, 3), sizes) for number in range(size)]
    for seed in range(5):
        splits = split_groups(groups, seed)
        assert all(splits.values()) and sum(map(len, splits.values())) == sum(sizes)
        for level, size in zip((1, 2, 3), sizes):
            if size >= 4:
                assert all(any(row['level'] == level for row in rows) for rows in splits.values())


def test_connected_levels_still_split_and_too_few_groups_say_what_to_do():
    groups = [[{'prompt': f'{n}-{level}', 'level': level} for level in (1, 2, 3)[:1 + n % 3]] for n in range(6)]
    assert all(split_groups(groups).values())
    with pytest.raises(ValueError, match='Skip prepare'):
        split_groups(groups[:3])


def test_default_split_follows_table_1():
    fractions = split_fractions()
    assert sum(fractions.values()) == pytest.approx(1)
    assert fractions['preferences'] / fractions['sft'] == pytest.approx(1.5)
    assert fractions['preferences'] / fractions['test'] == pytest.approx(47930 / 5330)
