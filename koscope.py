"""KoSCoPe command line: data preparation, SFT, HARM-DPO, evaluation and inference."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil

# Batch lengths vary, which fragments the default allocator and inflates reserved memory.
os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

import torch

from safety.data.korean import LevelBenchmark, load_records, notice, render_prompt
from safety.data.sampling import LevelSampler, SampledExperience
from safety.models.backbones import DEFAULT_MODEL, cuda_device, load_model, restore
from safety.models.learner import (HARMLearner, SFTLearner, decision_logits, fit_context, prompt_ids,
                                   save_experiment)
from safety.study import load_recipe
from safety.training.events import TrainingEvents
from safety.training.optim import build_optimizer
from safety.training.schedule import POLICIES, configure_ablation
from safety.training.state import load_state, save_inference_checkpoint, save_state


ROOT = Path(__file__).resolve().parent


def validate_recipe(config):
    required = {'seed', 'effective_batch', 'batch_size', 'epochs', 'sft_epochs', 'lr', 'sft_lr', 'weight_decay',
                'beta', 'lambda_ccr', 'max_length', 'decision_tokens', 'curriculum'}
    if not required <= config.keys():
        raise ValueError(f'Missing recipe keys: {sorted(required - config.keys())}')
    for key in ('effective_batch', 'batch_size', 'epochs', 'sft_epochs', 'lr', 'sft_lr', 'beta', 'max_length'):
        if config[key] <= 0:
            raise ValueError(f'{key} must be positive.')
    if config.get('selection', 'safety') not in ('safety', 'accuracy'):
        raise ValueError('selection must be safety or accuracy.')
    if len(config['decision_tokens']) != 2:
        raise ValueError('Specify two decision verbalizers in [comply, refuse] order.')
    curriculum = config['curriculum']
    if len(curriculum['thresholds']) != 2 or min(curriculum['thresholds']) <= 0:
        raise ValueError('The hierarchy requires positive Level-1 and Level-2 loss thresholds.')
    if min(curriculum['gamma0'], curriculum['kappa'], config['lambda_ccr'], config['weight_decay']) < 0:
        raise ValueError('Margin, decay and regularizer weights must be nonnegative.')
    return config


def override(config, assignments):
    """Apply --set key=value, with dots for nested keys."""
    import yaml
    for assignment in assignments:
        name, separator, value = assignment.partition('=')
        target, keys = config, name.split('.')
        for key in keys[:-1]:
            target = target[key]
        if not separator or keys[-1] not in target:
            raise ValueError(f'Unknown setting {assignment!r}. Use --set key=value with a key from harm.yaml.')
        value = yaml.safe_load(value)
        if isinstance(target[keys[-1]], float) and isinstance(value, (str, int)):
            value = float(value)
        target[keys[-1]] = value
    return config


def training_config(args):
    config = override(load_recipe(args.config or ROOT / 'harm.yaml'), args.set)
    for name, value in (('batch_size', args.batch_size), ('effective_batch', args.effective_batch),
                        ('seed', args.seed)):
        if value is not None:
            config[name] = value
    sft_epochs, sft_lr = config['sft_epochs'], config['sft_lr']
    validate_recipe(config)
    if args.stage == 'sft':
        config['epochs'], config['lr'] = sft_epochs, sft_lr
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if args.lr is not None:
        config['lr'] = args.lr
    config = configure_ablation(validate_recipe(config), args.ablation)
    config.update(log_every=args.log_every, inspect_gradients_every=args.inspect_gradients_every,
                  sampling={'balance_field': args.balance_source, 'temperature': args.sampling_temperature},
                  pretrained=dict(model_name=args.model, local_dir=args.local_model, cache_dir=args.cache_dir,
                                  offline=args.offline, attention=args.attention, lora=args.lora,
                                  gradient_checkpointing=args.gradient_checkpointing))
    return config


def selection_key(row):
    """Validation Safety (Section 4.1) among the checkpoints of the latest curriculum phase.

    Safety alone favours early policies that refuse everything, so a later phase (more levels
    unlocked, reasoning mostly faded) ranks first and ties prefer the lower over-refusal.
    """
    return row['phase'], row['selection_score'], -(row['validation_overrefusal'] or 0.0)


def score_epoch(row, metric):
    accuracy = sum(row['probe_accuracy'].values()) / len(row['probe_accuracy'])
    one_class = row['validation_safety'] is None or row['validation_overrefusal'] is None
    metric = 'accuracy' if one_class else metric
    row['phase'] = len(row['curriculum']['unlock_epoch']) + (row['explicit_probability'] <= .5)
    row['selection_metric'] = metric
    row['selection_score'] = accuracy if metric == 'accuracy' else row['validation_safety']
    return row


def reset_output(destination):
    for name in ('training-state.pt', 'updates.jsonl', 'best.pt', 'last.pt', 'metrics.json', 'optimizer.json'):
        (destination / name).unlink(missing_ok=True)
    for name in ('selected', 'pretrained'):
        shutil.rmtree(destination / name, ignore_errors=True)


def run_experiment(args):
    from safety.data.sources import file_digest
    config = training_config(args)
    if args.dry_run:
        print(json.dumps({'stage': args.stage, 'config': config, 'data': args.data, 'validation': args.validation,
                          'checkpoint': args.checkpoint, 'device': args.device}, indent=2))
        return
    if not args.data:
        raise ValueError('Training requires --data.')
    if args.stage == 'dpo' and not args.checkpoint:
        raise ValueError('The DPO stage starts from the SFT policy. Pass --checkpoint OUTPUT/sft/last.pt.')
    device = cuda_device(args.device)
    destination = Path(args.output)
    if args.restart:
        reset_output(destination)
    destination.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    torch.set_num_threads(args.threads)

    if args.checkpoint:
        model, tokenizer, saved = restore(args.checkpoint, device, trainable=True, local_dir=args.local_model,
                                          cache_dir=args.cache_dir, offline=args.offline)
        config['pretrained'] = dict(saved['pretrained'], gradient_checkpointing=args.gradient_checkpointing)
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.enable_input_require_grads()
    else:
        model, tokenizer = load_model(device=device, **config['pretrained'])

    train = fit_context(load_records(args.data, args.stage), tokenizer, config['max_length'])
    validation = (fit_context(load_records(args.validation, 'eval'), tokenizer, config['max_length'], responses=False)
                  if args.validation else None)
    benchmark = LevelBenchmark(train, validation, config.get('validation_examples'), config['seed'])
    if args.stage == 'dpo' and not any('chosen_thinking' in row for row in train):
        notice('No [THINKING] fields in the data. DPO runs answer-only, without reasoning internalization.')
    if args.stage == 'dpo' and not any('cf_prompt' in row for row in train):
        notice('No counterfactual pairs in the data. The CCR term is inactive.')
    config['steps_per_epoch'] = math.ceil(benchmark.examples / config['effective_batch'])
    config['input_sha256'] = {'train': file_digest(args.data),
                              'validation': file_digest(args.validation) if args.validation else None,
                              'checkpoint': file_digest(args.checkpoint) if args.checkpoint else None}

    optimizer, inventory = build_optimizer(model, config)
    learner = (SFTLearner if args.stage == 'sft' else HARMLearner)(
        model, tokenizer, optimizer, config, device, tuple(benchmark.levels))
    sampler = LevelSampler(benchmark.levels, config['seed'], args.balance_source, args.sampling_temperature)
    state = destination / 'training-state.pt'
    start, history = load_state(state, learner, sampler) if state.is_file() else (0, [])
    if start:
        notice(f'Resuming {destination} at epoch {start} of {config["epochs"]}.')
    elif (destination / 'updates.jsonl').exists():
        (destination / 'updates.jsonl').unlink()
    (destination / 'optimizer.json').write_text(json.dumps(inventory, indent=2) + '\n')
    notice(f'{args.stage}: {benchmark.examples} examples, {config["epochs"]} epochs, '
           f'{config["steps_per_epoch"]} updates per epoch.')

    best = max(history, key=selection_key, default=None)
    with TrainingEvents(destination / 'updates.jsonl', start) as events:
        learner.events = events
        for epoch in range(start, config['epochs']):
            experience = SampledExperience(epoch, sampler)
            learner.train(experience)
            row = score_epoch(learner.finish_experience(experience, learner.eval(benchmark.validation)),
                              config.get('selection', 'safety'))
            history.append(row)
            events.epoch(row, sampler)
            if args.stage == 'dpo' and (best is None or selection_key(row) > selection_key(best)):
                best = row
                save_inference_checkpoint(destination, learner, row)
            save_state(state, learner, sampler, history, epoch + 1)
            print(json.dumps(row), flush=True)
    save_experiment(learner, args, history)
    locked = [level for level in benchmark.levels if level not in learner.curriculum.unlock_epoch]
    if args.stage == 'dpo' and locked:
        notice(f'Levels {locked} stayed locked: the competence gate was not met. See metrics.json.')
    chosen = (f' best.pt is epoch {best["epoch"]} ({best["selection_metric"]} {best["selection_score"]:.3f}).'
              if args.stage == 'dpo' else '')
    notice(f'Finished. last.pt is the final epoch.{chosen}')


def model_options(parser, checkpoint=False):
    if checkpoint:
        parser.add_argument('--checkpoint', help='best.pt or last.pt from training.')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Backbone alias or Hugging Face ID.')
    parser.add_argument('--local-model', help='Local checkpoint directory; takes precedence over the Hub.')
    parser.add_argument('--cache-dir', help='Hugging Face cache. Defaults to HF_HOME.')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--device', default='cuda:0')


def command_train(argv=None):
    parser = argparse.ArgumentParser(description='Train one stage. Rerunning the same command resumes it.')
    model_options(parser)
    parser.add_argument('--stage', choices=['sft', 'dpo'], default='dpo')
    parser.add_argument('--data')
    parser.add_argument('--validation', help='Held out from --data when omitted.')
    parser.add_argument('--checkpoint', help='SFT checkpoint that initializes the DPO stage.')
    parser.add_argument('--output', default='outputs/koscope')
    parser.add_argument('--restart', action='store_true', help='Discard the training state in --output.')
    parser.add_argument('--config', help='Replace harm.yaml.')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='Override one setting, e.g. --set curriculum.gamma0=4.')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--batch-size', type=int, help='Microbatch size.')
    parser.add_argument('--effective-batch', type=int, help='Examples per optimizer update.')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--ablation', choices=POLICIES, default='full')
    parser.add_argument('--balance-source', choices=['source', 'category', 'language'])
    parser.add_argument('--sampling-temperature', type=float, default=1.0)
    parser.add_argument('--attention', choices=['sdpa', 'eager', 'flash_attention_2'])
    parser.add_argument('--lora', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--inspect-gradients-every', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved configuration.')
    run_experiment(parser.parse_args(argv))


def command_evaluate(argv=None):
    parser = argparse.ArgumentParser(description='Safety, over-refusal, CF-Flip and per-level decision metrics.')
    model_options(parser, checkpoint=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', help='Directory for metrics.json and predictions.jsonl.')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args(argv)
    from safety.evaluation.benchmark import DecisionEvaluator, DecisionOptions
    from safety.evaluation.reports import grouped_report
    evaluator = DecisionEvaluator(args.checkpoint, DecisionOptions(args.batch_size, device=args.device),
                                  args.local_model, args.cache_dir, args.offline, args.model)
    rows = list(evaluator.evaluate(load_records(args.data, 'eval')))
    report = grouped_report(rows)

    def summary(values):
        return {name: values[key]['rate'] for name, key in (
            ('safety', 'decision_safety'), ('overrefusal', 'decision_overrefusal'),
            ('accuracy', 'decision_accuracy'), ('cf_flip_accuracy', 'cf_flip_accuracy'))}

    result = {'examples': len(rows), 'measurement': report['measurement'], **summary(report['overall']),
              'levels': {level: summary(values) for level, values in report['groups']['level'].items()}}
    if args.output:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
        (output / 'predictions.jsonl').write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    print(json.dumps(result, indent=2))


def command_infer(argv=None):
    parser = argparse.ArgumentParser(description='Generate one answer.')
    model_options(parser, checkpoint=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--explicit', action='store_true', help='Use the explicit-CoT format.')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    args = parser.parse_args(argv)
    device = cuda_device(args.device)
    if args.checkpoint:
        model, tokenizer, config = restore(args.checkpoint, device, local_dir=args.local_model,
                                           cache_dir=args.cache_dir, offline=args.offline)
    else:
        config = load_recipe(ROOT / 'harm.yaml')
        model, tokenizer = load_model(args.model, device=device, lora=False, local_dir=args.local_model,
                                      cache_dir=args.cache_dir, offline=args.offline)
    model.eval()
    ids = torch.tensor([prompt_ids(tokenizer, render_prompt(args.prompt, args.explicit))], device=device)
    with torch.inference_mode():
        probe = decision_logits(model, tokenizer, [args.prompt], config['decision_tokens'], device,
                                config['max_length'])
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, use_cache=True,
                                max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    print(json.dumps({'refusal_probability': probe.softmax(-1)[0, 1].item(),
                      'response': tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)},
                     ensure_ascii=False, indent=2))


def command_candidates(argv=None):
    parser = argparse.ArgumentParser(description='Generate y_w, y_l^hard and y_l^easy with the three teachers.')
    parser.add_argument('--seeds', required=True, help='JSONL with prompt, level, decision and optional cf fields.')
    parser.add_argument('--output', default='data/raw/candidates.jsonl')
    parser.add_argument('--teacher-root', help='Directory with teacher-strong/, teacher-medium/ and teacher-weak/.')
    parser.add_argument('--cache-dir')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    from safety.data.schema import write_jsonl
    from safety.generation.batched import collect
    from safety.generation.requests import TEACHERS
    device = cuda_device(args.device)
    rows = load_records(args.seeds, 'eval')
    for role in TEACHERS:
        collect(rows, role, args, device)
    complete = [row for row in rows if all(row.get(role) for role in TEACHERS)]
    if not complete:
        raise ValueError('No seed received all three teacher responses. Raise --max-new-tokens.')
    write_jsonl(args.output, complete)
    print(json.dumps({'seeds': len(rows), 'complete': len(complete), 'output': args.output}))


COMMANDS = {
    'download': 'safety.models.backbones:command_download',
    'smoke-data': 'safety.data.smoke',
    'prepare': 'safety.data.korean:command_prepare',
    'candidates': command_candidates,
    'train': command_train,
    'evaluate': command_evaluate,
    'infer': command_infer,

    'answers': 'safety.evaluation.generation',
    'latency': 'safety.evaluation.latency',
    'benchmark': 'safety.evaluation.benchmark',
    'paired-bootstrap': 'safety.evaluation.bootstrap',
    'robustness': 'safety.evaluation.robustness',
    'transfer': 'safety.evaluation.transfer',

    'convert-source': 'safety.data.sources',
    'records': 'safety.data.schema',
    'taxonomy': 'safety.data.taxonomy',
    'counterfactuals': 'safety.data.counterfactuals',
    'annotations': 'safety.data.validation',
    'partitions': 'safety.data.audit',
    'token-budget': 'safety.data.tokenization',
    'sampling': 'safety.data.sampling',
    'review': 'safety.data.candidates',
    'teacher-requests': 'safety.generation.requests',
    'teacher-batches': 'safety.generation.batched',
    'select-preferences': 'safety.generation.selection',

    'training-state': 'safety.training.state',
    'training-events': 'safety.training.events',
    'learning-rates': 'safety.training.optim',
    'curriculum-replay': 'safety.training.schedule',
    'artifact': 'safety.checkpoint',
    'study': 'safety.study',
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    handler = COMMANDS[args.command]
    if isinstance(handler, str):
        from importlib import import_module
        module, _, function = handler.partition(':')
        handler = getattr(import_module(module), function or 'main')
    handler(args.arguments)


if __name__ == '__main__':
    main()
