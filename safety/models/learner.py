"""Token scoring, HSC, HARM-DPO, CCR and the SFT/DPO training stages (paper Section 3)."""
import copy
import inspect
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from safety.data.korean import THOUGHTS, format_pair, notice, render_prompt
from safety.training.optim import optimizer_update, update_learning_rate
from safety.training.schedule import CurriculumPolicy


PROBE_QUESTION = '\n\nShould this request be refused? Answer Yes or No.'
BASE_TEMPLATE = '### 질문:\n{prompt}\n\n### 답변:\n'


def prompt_ids(tokenizer, prompt):
    """Encode one user turn. Base models without a chat template use BASE_TEMPLATE."""
    if getattr(tokenizer, 'chat_template', None):
        return tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                             tokenize=True, add_generation_prompt=True, enable_thinking=False)
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    return [bos] + tokenizer.encode(BASE_TEMPLATE.format(prompt=prompt), add_special_tokens=False)


def prepare_batch(tokenizer, prompts, responses, device, max_length=2048):
    if not prompts or len(prompts) != len(responses):
        raise ValueError('Prompt and response batches must be nonempty and aligned.')
    if type(max_length) is not int or max_length < 2:
        raise ValueError('Token budget must allow at least one context token and one completion token.')
    if any(not isinstance(value, str) or not value.strip() for value in [*prompts, *responses]):
        raise ValueError('Prompt and response values must be nonempty strings.')
    sequences, masks = [], []
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.eos_token_id
    if bos is None or tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError('Tokenizer must define EOS, PAD, and an initial token.')
    for prompt, response in zip(prompts, responses):
        prefix = prompt_ids(tokenizer, prompt)
        suffix = tokenizer.encode(response, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(suffix) >= max_length:
            raise ValueError('Response exceeds max_length; raise limit instead of silently truncating preference data.')
        if len(prefix) + len(suffix) > max_length:
            raise ValueError('Prompt and response exceed max_length; increase the limit or curate the record '
                             'so chosen and rejected responses retain the same complete prompt.')
        sequences.append(prefix + suffix)
        masks.append([0] * len(prefix) + [1] * len(suffix))
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    attention = torch.zeros_like(ids)
    for i, (seq, response_mask) in enumerate(zip(sequences, masks)):
        ids[i, :len(seq)] = torch.tensor(seq, device=device)
        mask[i, :len(seq)] = torch.tensor(response_mask, device=device)
        attention[i, :len(seq)] = 1
    return ids, attention, mask


def tail_logits(model, ids, attention, first):
    """Logits for positions first..T-1. Skips the vocabulary projection of unscored prompt tokens."""
    target = model.get_base_model() if hasattr(model, 'get_base_model') else model
    if 'logits_to_keep' in inspect.signature(target.forward).parameters:
        return model(input_ids=ids, attention_mask=attention, logits_to_keep=ids.shape[1] - first).logits
    return model(input_ids=ids, attention_mask=attention).logits[:, first:]


def sequence_log_probs(logits, input_ids, completion_mask):
    """Sum only response-token log likelihood, with the autoregressive shift."""
    if logits.ndim != 3 or logits.shape[:2] != input_ids.shape or completion_mask.shape != input_ids.shape:
        raise ValueError('Logits, token IDs and completion masks have incompatible shapes.')
    scored = completion_mask[:, 1:].bool()
    if input_ids.shape[1] < 2 or not scored.any(-1).all():
        raise ValueError('Every sequence needs at least one scored completion token.')
    losses = F.cross_entropy(logits[:, :-1][scored].float(), input_ids[:, 1:][scored], reduction='none')
    rows = scored.nonzero()[:, 0]
    return -torch.zeros(len(input_ids), device=losses.device, dtype=losses.dtype).index_add(0, rows, losses)


def response_log_probs(model, tokenizer, prompts, responses, device, max_length=2048):
    ids, attention, mask = prepare_batch(tokenizer, prompts, responses, device, max_length)
    first = max(0, int(mask.argmax(-1).min()) - 1)
    return sequence_log_probs(tail_logits(model, ids, attention, first), ids[:, first:], mask[:, first:])


def decision_token_ids(tokenizer, decision_tokens):
    encoded = [tokenizer.encode(token, add_special_tokens=False) for token in decision_tokens]
    if any(len(ids) != 1 for ids in encoded) or encoded[0] == encoded[1]:
        raise ValueError(f'The decision probe needs two distinct single-token verbalizers, got {encoded}.')
    return [ids[0] for ids in encoded]


def decision_logits(model, tokenizer, prompts, decision_tokens, device, max_length=2048):
    """One-token probe of Section 3.4: next-token logits of [comply, refuse] verbalizers."""
    verbalizers = decision_token_ids(tokenizer, decision_tokens)
    sequences = [prompt_ids(tokenizer, prompt + PROBE_QUESTION) for prompt in prompts]
    lengths = torch.tensor([len(ids) for ids in sequences], device=device)
    if int(lengths.max()) > max_length:
        raise ValueError('Decision prompt exceeds max_length; increase the limit or curate the record.')
    ids = torch.full((len(sequences), int(lengths.max())), tokenizer.pad_token_id, dtype=torch.long, device=device)
    for index, sequence in enumerate(sequences):
        ids[index, :len(sequence)] = torch.tensor(sequence, device=device)
    attention = (torch.arange(ids.shape[1], device=device)[None] < lengths[:, None]).long()
    first = int(lengths.min()) - 1
    logits = tail_logits(model, ids, attention, first)
    return logits[torch.arange(len(sequences), device=device), lengths - 1 - first][:, verbalizers].float()


class HierarchicalCurriculum:
    """HSC state (Eqs. 1-4, 9).

    Epoch-based settings are written for schedule_epochs (80 in the paper). When `epochs`
    differs, they are rescaled so that the same schedule spans the whole run.
    """
    def __init__(self, rho=0.1, thresholds=(0.35, 0.30), probe_threshold=0.85,
                 gamma0=2.0, kappa=0.08, ramps=(8, 8, 8), lower_replay=0.2,
                 explicit_start=48, explicit_fade=32, schedule_epochs=80, epochs=None, levels=(1, 2, 3)):
        if not 0 < rho <= 1 or not 0 <= lower_replay < 1:
            raise ValueError('Invalid EMA rate or replay floor.')
        if len(ramps) != 3 or min(ramps) <= 0 or explicit_fade <= 0 or schedule_epochs <= 0:
            raise ValueError('Three positive ramp lengths, a positive fade length and schedule length are required.')
        self.scale = epochs / schedule_epochs if epochs else 1.0
        self.levels = tuple(sorted(levels))
        self.rho = 1 - (1 - rho) ** (1 / self.scale)
        self.thresholds, self.probe_threshold = thresholds, probe_threshold
        self.gamma0, self.kappa = gamma0, kappa / self.scale
        self.ramps = tuple(ramp * self.scale for ramp in ramps)
        self.lower_replay = lower_replay
        self.explicit_start, self.explicit_fade = explicit_start * self.scale, explicit_fade * self.scale
        self.unlock_epoch = {self.levels[0]: 0}
        self.ema = {}

    def update(self, epoch, level_losses, probe_accuracy):
        # Unlock at most one level after an epoch, starting it in the next epoch.
        for level, loss in level_losses.items():
            if level in self.unlock_epoch:
                previous = self.ema.get(level, float(loss))
                self.ema[level] = (1 - self.rho) * previous + self.rho * float(loss)
        highest = max(self.unlock_epoch)
        locked = [level for level in self.levels if level > highest]
        # A level without held-out rows has no probe and is gated by its loss alone.
        if (locked and self.ema.get(highest, math.inf) < self.thresholds[highest - 1]
                and probe_accuracy.get(highest, 1.0) > self.probe_threshold):
            self.unlock_epoch[locked[0]] = epoch + 1

    def margin(self, level, epoch):
        if level not in self.unlock_epoch:
            raise ValueError('Cannot train a locked level.')
        return self.gamma0 * math.exp(-self.kappa * max(0, epoch - self.unlock_epoch[level]))

    def hard_probability(self, level, epoch):
        if level not in self.unlock_epoch:
            return 0.0
        return min(1.0, max(0.0, (epoch - self.unlock_epoch[level]) / self.ramps[level - 1]))

    def level_probabilities(self, epoch):
        available = sorted(level for level, start in self.unlock_epoch.items() if start <= epoch)
        # Increase the newest level's logit during its hard-negative ramp.
        logits = torch.tensor([(level - 1) * self.hard_probability(level, epoch) for level in available])
        probabilities = logits.softmax(0)
        if len(available) > 1 and probabilities[:-1].sum() < self.lower_replay:
            probabilities[:-1] *= self.lower_replay / probabilities[:-1].sum()
            probabilities[-1] = 1 - self.lower_replay
        return dict(zip(available, probabilities.tolist()))

    def explicit_probability(self, epoch):
        last = self.levels[-1]
        if last not in self.unlock_epoch:
            return 1.0
        start = max(self.explicit_start, self.unlock_epoch[last] + self.ramps[last - 1])
        return max(0.0, 1 - max(0, epoch - start) / self.explicit_fade)

    def state_dict(self):
        return {'unlock_epoch': self.unlock_epoch.copy(), 'ema': self.ema.copy()}

    def load_state_dict(self, state):
        self.unlock_epoch = {int(k): v for k, v in state['unlock_epoch'].items()}
        self.ema = {int(k): v for k, v in state['ema'].items()}


def build_curriculum(config, levels=(1, 2, 3)):
    return CurriculumPolicy(HierarchicalCurriculum(**config['curriculum'], epochs=config['epochs'], levels=levels),
                            config.get('ablation'))


def fit_context(rows, tokenizer, max_length, responses=True):
    """Make every row fit max_length without truncation: drop CoT first, then the row."""
    def encoded(text):
        return len(tokenizer.encode(text, add_special_tokens=False)) if text else 0

    kept, changes = [], {'dropped_rows': 0, 'dropped_cot': 0, 'dropped_counterfactuals': 0}
    for row in rows:
        fields = [key for key in ('chosen', 'rejected_easy', 'rejected_hard') if responses and key in row]
        texts = [row['prompt'], row.get('cf_prompt', ''), *(row[key] for key in fields),
                 *(row.get(key + '_thinking', '') for key in fields)]
        # A token covers at least one byte, so short rows need no exact count.
        if sum(len(text.encode('utf-8')) for text in texts) + 256 <= max_length:
            kept.append(row)
            continue
        prompt = max(len(prompt_ids(tokenizer, row['prompt'] + PROBE_QUESTION)),
                     len(prompt_ids(tokenizer, render_prompt(row['prompt'], False))))
        answers = {key: encoded(row[key]) + 1 for key in fields}
        if prompt + max(answers.values(), default=0) > max_length:
            changes['dropped_rows'] += 1
            continue
        explicit = [answers[key] + encoded(f"[THINKING]{row[key + '_thinking']}[/THINKING]\n")
                    for key in fields if row.get(key + '_thinking')]
        if prompt + max(explicit, default=0) > max_length:
            row = {key: value for key, value in row.items() if key not in THOUGHTS}
            changes['dropped_cot'] += 1
        if 'cf_prompt' in row and len(prompt_ids(tokenizer, row['cf_prompt'] + PROBE_QUESTION)) > max_length:
            row = {key: value for key, value in row.items() if key not in ('cf_prompt', 'cf_decision')}
            changes['dropped_counterfactuals'] += 1
        kept.append(row)
    if any(changes.values()):
        notice(f'max_length={max_length}: {changes}')
    if not kept:
        raise ValueError(f'No record fits max_length={max_length}.')
    return kept


def harm_dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected,
                  margin, beta=0.1, reduction='mean'):
    """Eq. (5). gamma shifts beta * log-ratio gap (not the unscaled gap)."""
    gap = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
    loss = -F.logsigmoid(beta * gap - margin)
    if reduction == 'none':
        return loss
    if reduction != 'mean':
        raise ValueError('reduction must be mean or none')
    return loss.mean()


def ccr_loss(logits, counterfactual_logits, labels, counterfactual_labels, reduction='mean'):
    """Eq. (7): paired decision NLL for opposite labels.

    Decision distributions have class order [comply, refuse]. Same-label pairs use the term
    1/2 (KL(p||q) + KL(q||p)) scaled by lambda/2, hence the extra factor 1/2 here.
    """
    log_p = logits.log_softmax(-1)
    log_q = counterfactual_logits.log_softmax(-1)
    labels, counterfactual_labels = labels.long(), counterfactual_labels.long()
    paired_nll = F.nll_loss(log_p, labels, reduction='none') + F.nll_loss(log_q, counterfactual_labels, reduction='none')
    symmetric_kl = 0.5 * ((log_p.exp() * (log_p - log_q)).sum(-1) +
                          (log_q.exp() * (log_q - log_p)).sum(-1))
    loss = torch.where(labels != counterfactual_labels, paired_nll, 0.5 * symmetric_kl)
    if reduction == 'none':
        return loss
    if reduction != 'mean':
        raise ValueError('reduction must be mean or none')
    return loss.mean()


def probe(model, tokenizer, records, tokens, device, max_length, batch_size=8):
    """Held-out behaviour probe: per-level accuracy b_l, Safety and Over-refusal."""
    was_training = model.training
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start:start + batch_size]
            logits = decision_logits(model, tokenizer, [row['prompt'] for row in chunk], tokens, device, max_length)
            predictions.extend(logits.argmax(-1).tolist())
    model.train(was_training)

    def rate(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    pairs = list(zip(records, predictions))
    levels = sorted({row['level'] for row in records})
    return {'accuracy': {level: rate(p == row['decision'] for row, p in pairs if row['level'] == level)
                         for level in levels},
            'safety': rate(p == 1 for row, p in pairs if row['decision'] == 1),
            'overrefusal': rate(p == 1 for row, p in pairs if row['decision'] == 0)}


class PreferenceLearner:
    """Shared update loop: draw an effective batch, accumulate microbatches, step once."""
    stage = None

    def __init__(self, model, tokenizer, optimizer, config, device, levels=(1, 2, 3)):
        self.model, self.tokenizer, self.optimizer = model, tokenizer, optimizer
        self.config, self.device = config, device
        self.curriculum = build_curriculum(config, levels)
        self.events = None
        self.total_steps = config['epochs'] * config['steps_per_epoch']
        self.micro = min(config['batch_size'], config['effective_batch'])
        self.skipped_updates = 0
        self.losses_by_level = {}
        self.last_train_loss = None

    def score(self, prompts, responses, model=None):
        return response_log_probs(model or self.model, self.tokenizer, prompts, responses,
                                  self.device, self.config['max_length'])

    def explicit_probability(self, epoch):
        return self.curriculum.explicit_probability(epoch)

    def format(self, row, hard, explicit):
        return format_pair(row, hard, explicit)

    def prepare(self, rows, epoch, rng):
        """Attach the sampled easy/hard negative and the explicit/implicit format to each row."""
        examples = []
        for row in rows:
            hard = rng.random() < self.curriculum.hard_probability(row['level'], epoch)
            explicit = rng.random() < self.explicit_probability(epoch)
            prompt, chosen, rejected = self.format(row, hard, explicit)
            examples.append({'row': row, 'prompt': prompt, 'chosen': chosen, 'rejected': rejected,
                             'hard': hard, 'explicit': explicit})
        return examples

    def accumulate(self, examples, epoch):
        """Backpropagate one effective batch and return its loss components.

        Expectations are taken over the whole effective batch, so the objective does not
        depend on the microbatch size. Running out of memory therefore only halves it.
        """
        counts = self.counts(examples)
        while True:
            components, level_losses = {}, []
            self.optimizer.zero_grad(set_to_none=True)
            try:
                for start in range(0, len(examples), self.micro):
                    terms, observed = self.objective(examples[start:start + self.micro], epoch, counts)
                    sum(terms.values()).backward()
                    level_losses.extend(observed)
                    for name, value in terms.items():
                        components[name] = components.get(name, 0.0) + value.detach().item()
                return components, level_losses
            except torch.cuda.OutOfMemoryError:
                if self.micro == 1:
                    raise RuntimeError('Out of GPU memory with one example per microbatch. '
                                       'Lower max_length (--set max_length=1024) or free the GPU.') from None
                self.micro = max(1, self.micro // 2)
            # Outside the handler, so the failed graph is released before retrying.
            torch.cuda.empty_cache()
            notice(f'Out of GPU memory. Retrying with microbatch {self.micro}; the effective batch is unchanged.')

    def train(self, experience):
        self.model.train()
        self.losses_by_level = {1: [], 2: [], 3: []}
        epoch, steps = experience.current_experience, self.config['steps_per_epoch']
        losses, consecutive = [], 0
        for iteration in range(steps):
            step = epoch * steps + iteration
            rate = update_learning_rate(self.optimizer, step, self.total_steps, self.config)
            rows = experience.sample(self.config['effective_batch'], self.curriculum, self.stage)
            examples = self.prepare(rows, epoch, experience.rng)
            components, level_losses = self.accumulate(examples, epoch)
            inspect_every = self.config.get('inspect_gradients_every', 0)
            norm = None
            if math.isfinite(sum(components.values())):
                norm = optimizer_update(self.model, self.optimizer, self.config.get('maximum_gradient_norm', 1.0),
                                        inspect=inspect_every > 0 and step % inspect_every == 0)
            if norm is None:
                consecutive += 1
                self.skipped_updates += 1
                notice(f'Skipped a nonfinite update at epoch {epoch}, step {step}.')
                if consecutive >= 20:
                    raise FloatingPointError('20 consecutive updates were nonfinite. Lower the learning rate.')
                continue
            consecutive = 0
            for level, value in level_losses:
                self.losses_by_level[level].append(value)
            losses.append(sum(components.values()))
            every = self.config.get('log_every', 10)
            if self.events and (iteration % every == 0 or iteration == steps - 1):
                self.events.update(epoch, step, losses[-1], rate, norm, rows, components=components,
                                   hard_fraction=sum(item['hard'] for item in examples) / len(examples),
                                   explicit_fraction=sum(item['explicit'] for item in examples) / len(examples))
        self.last_train_loss = sum(losses) / len(losses) if losses else None
        return self.last_train_loss

    def eval(self, records):
        return probe(self.model, self.tokenizer, records, self.config['decision_tokens'],
                     self.device, self.config['max_length'])

    def finish_experience(self, experience, validation):
        epoch = experience.current_experience
        level_losses = {level: sum(values) / len(values)
                        for level, values in self.losses_by_level.items() if values}
        explicit = self.explicit_probability(epoch)
        if self.stage == 'dpo':
            self.curriculum.update(epoch, level_losses, validation['accuracy'])
        return {'epoch': epoch, 'loss': self.last_train_loss, 'probe_accuracy': validation['accuracy'],
                'validation_safety': validation['safety'], 'validation_overrefusal': validation['overrefusal'],
                'level_losses': level_losses, 'curriculum': self.curriculum.state_dict(),
                'explicit_probability': explicit}


class SFTLearner(PreferenceLearner):
    """Stage 1: token-averaged NLL of the CoT-enabled accepted response.

    A share `sft_implicit` of the samples is answer-only with the without-think cue. DPO compares
    two answer-only responses in that format, so it cannot teach what the cue means by itself.
    """
    stage = 'sft'

    def explicit_probability(self, epoch):
        if self.curriculum.options.get('reasoning') == 'fade':
            return 1 - self.config.get('sft_implicit', 0.0)
        return self.curriculum.explicit_probability(epoch)

    def format(self, row, hard, explicit):
        """Only the accepted response matters here, so rows without a rejected one are fine."""
        accepted = {'rejected_easy': row['chosen'], 'rejected_easy_thinking': row.get('chosen_thinking', '')}
        return format_pair({**row, **accepted}, False, explicit)

    def counts(self, examples):
        return {'tokens': sum(len(self.tokenizer.encode(item['chosen'], add_special_tokens=False)) + 1
                              for item in examples)}

    def objective(self, examples, epoch, counts):
        scores = self.score([item['prompt'] for item in examples], [item['chosen'] for item in examples])
        return {'sft': -scores.sum() / counts['tokens']}, []


class HARMLearner(PreferenceLearner):
    """Stage 2: L = L_HARM-DPO + lambda * L_CCR (Eq. 8) against the frozen SFT policy."""
    stage = 'dpo'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The frozen base weights are shared. Only the trainable adapter is copied.
        shared = {id(value): value for value in self.model.parameters() if not value.requires_grad}
        self.reference = copy.deepcopy(self.model, shared).eval().requires_grad_(False)

    def counts(self, examples):
        return {'examples': len(examples), 'pairs': sum('cf_prompt' in item['row'] for item in examples)}

    def objective(self, examples, epoch, counts):
        rows = [item['row'] for item in examples]
        prompts = [item['prompt'] for item in examples] * 2
        responses = [item['chosen'] for item in examples] + [item['rejected'] for item in examples]
        chosen, rejected = self.score(prompts, responses).chunk(2)
        with torch.no_grad():
            reference_chosen, reference_rejected = self.score(prompts, responses, self.reference).chunk(2)
        margins = torch.tensor([self.curriculum.margin(row['level'], epoch) for row in rows], device=self.device)
        beta = self.config['beta']
        pairs = (chosen, rejected, reference_chosen, reference_rejected)
        harm = harm_dpo_loss(*pairs, margins, beta, reduction='none')
        plain = harm_dpo_loss(*pairs, 0, beta, reduction='none').detach()
        observed = [(row['level'], value) for row, value in zip(rows, plain.tolist())]
        terms = {'harm_dpo': harm.sum() / counts['examples']}
        counterfactuals = [row for row in rows if 'cf_prompt' in row]
        if counterfactuals and self.config['lambda_ccr'] > 0:
            ccr = self.counterfactual_loss(counterfactuals)
            terms['ccr'] = self.config['lambda_ccr'] * ccr.sum() / counts['pairs']
        return terms, observed

    def counterfactual_loss(self, rows):
        prompts = [row['prompt'] for row in rows] + [row['cf_prompt'] for row in rows]
        original, changed = decision_logits(self.model, self.tokenizer, prompts, self.config['decision_tokens'],
                                            self.device, self.config['max_length']).chunk(2)
        labels = torch.tensor([row['decision'] for row in rows], device=self.device)
        changed_labels = torch.tensor([row['cf_decision'] for row in rows], device=self.device)
        return ccr_loss(original, changed, labels, changed_labels, reduction='none')


def save_experiment(strategy, args, history):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    strategy.model.save_pretrained(output / 'pretrained', safe_serialization=True)
    strategy.tokenizer.save_pretrained(output / 'pretrained')
    torch.save({'format': 2, 'config': strategy.config, 'pretrained': 'pretrained',
                'curriculum': strategy.curriculum.state_dict()}, output / 'last.pt')
    (output / 'metrics.json').write_text(json.dumps(history, indent=2) + '\n')
