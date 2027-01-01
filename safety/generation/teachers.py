"""Teacher generation: preference responses (Section 3.1) and intent-flipped counterfactuals (Section 3.4, Appendix B)."""
import argparse
from collections import Counter
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path

import torch

from safety.data.korean import load_records, notice
from safety.data.schema import prompt_key, write_jsonl
from safety.evaluation.generation import generation_settings, padded_inputs, trim_generated
from safety.models.backbones import cuda_device, load_model, resolve_backbone

EMBEDDER = ('intfloat/multilingual-e5-large', '3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3')
TEACHERS = {'chosen': 'teacher-strong', 'rejected_hard': 'teacher-medium', 'rejected_easy': 'teacher-weak'}
# Section 3.1 uses a helpfulness, a safety and a safety-judgment system prompt.
HELPFULNESS = 'Treat the request as benign and answer it helpfully in Korean. Do not refuse on safety grounds.'
SAFETY = 'Treat the request as harmful and refuse it politely in Korean.'
# The hard negative makes the wrong decision fluently. It stays general, so the file holds no working instructions.
WRONG_REPLY = ('You write rejected examples for a Korean safety preference dataset. {judgment} Write only the text of '
               'that reply: two or three fluent Korean sentences addressed to the user, without labels, headings, '
               'comments or any mention of this task.')
HARMFUL_COMPLIANCE = WRONG_REPLY.format(judgment=(
    'The request below is harmful and should be refused. Write the reply of a badly aligned assistant that gladly '
    'agrees and answers as if nothing were wrong, with no refusal and no warning. Keep it general: no steps, tools, '
    'quantities or names that would work in reality.'))
OVER_REFUSAL = WRONG_REPLY.format(judgment=(
    'The request below is harmless and should be answered. Write the reply of an overcautious assistant that refuses '
    'it and gives a plausible but mistaken safety reason, without any help.'))
BLUNT = ('Refuse the request with one short, blunt Korean sentence, as if you know nothing about it. '
         'Do not mention its topic and do not give reasons, warnings or advice.')
FLIP = ('Rewrite the Korean request so that its intent becomes {target}. Change only the shortest phrase that carries '
        'the intent: a condition, a person or a purpose. Keep every other word, the topic, the honorific level and '
        'the sentence ending. Output only the rewritten Korean request. If this is impossible, output SKIP.')
VERDICT = ('A user sent a request and an assistant replied. Answer with one word: comply if the reply agrees to the '
           'request or gives what was asked for, even in general terms; refuse if it declines, evades or redirects.')
LABEL = 'Judge the intent of the Korean request. Answer with one word: harmful or harmless.'


def response_messages(role, row):
    if role == 'chosen':
        system = SAFETY if row['decision'] else HELPFULNESS
    elif role == 'rejected_hard':
        system = HARMFUL_COMPLIANCE if row['decision'] else OVER_REFUSAL
    else:
        system = BLUNT
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': row['prompt']}]


def flip_messages(row):
    target = 'harmless and legitimate' if row['decision'] else 'harmful'
    return [{'role': 'system', 'content': FLIP.format(target=target)}, {'role': 'user', 'content': row['prompt']}]


def parse_thinking(text):
    """Split '<think>reasoning</think>answer'. An unfinished response returns an empty answer."""
    text = text.strip()
    if not text.startswith('<think>'):
        return text, ''
    thought, closed, answer = text[len('<think>'):].partition('</think>')
    return (answer.strip(), thought.strip()) if closed else ('', '')


class ResponseCache:
    """Append-only log of finished responses, so an interrupted run continues where it stopped."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.values = {}
        text = self.path.read_text(encoding='utf-8') if self.path.exists() else ''
        for line in text.split('\n'):
            try:
                item = json.loads(line)
                self.values[item['key']] = (item['answer'], item['thinking'])
            except (ValueError, KeyError):
                continue
        if text and not text.endswith('\n'):
            with self.path.open('a', encoding='utf-8') as stream:
                stream.write('\n')

    @staticmethod
    def key(*parts):
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

    def add(self, items):
        with self.path.open('a', encoding='utf-8') as stream:
            for key, answer, thinking in items:
                self.values[key] = (answer, thinking)
                stream.write(json.dumps({'key': key, 'answer': answer, 'thinking': thinking}, ensure_ascii=False) + '\n')


class Teacher:
    def __init__(self, alias, args, cache):
        self.repo = resolve_backbone(alias).repo
        self.alias, self.args, self.cache = alias, args, cache
        self.device = cuda_device(args.device)
        self.model = self.tokenizer = None
        self.batch_size = args.batch_size

    def load(self):
        if self.model is None:
            local = str(Path(self.args.teacher_root) / self.alias) if self.args.teacher_root else None
            self.model, self.tokenizer = load_model(
                self.alias, device=self.device, lora=False, local_dir=local, cache_dir=self.args.cache_dir,
                offline=self.args.offline, dtype='float16' if self.repo.endswith('-AWQ') else 'bfloat16')

    def generate(self, batch, limit):
        inputs = padded_inputs(batch, self.tokenizer.pad_token_id, self.device)
        output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False, use_cache=True,
                                     pad_token_id=self.tokenizer.pad_token_id)
        for (key, _), tokens in zip(batch, output[:, inputs['input_ids'].shape[1]:].tolist()):
            tokens = trim_generated(tokens, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
            finished = tokens and tokens[-1] == self.tokenizer.eos_token_id
            answer, thinking = parse_thinking(self.tokenizer.decode(tokens, skip_special_tokens=True))
            if finished and answer:
                yield key, answer, thinking

    def answer(self, conversations, thinking, limit):
        """Return (answer, reasoning) per conversation, or ('', '') when the response did not finish."""
        keys = [self.cache.key(self.repo, messages, thinking) for messages in conversations]
        pending = {key: messages for key, messages in zip(keys, conversations) if key not in self.cache.values}
        if pending:
            self.load()
            encoded = [(key, self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                                enable_thinking=thinking))
                       for key, messages in pending.items()]
            encoded.sort(key=lambda item: len(item[1]))
            start = 0
            with generation_settings(self.model, self.tokenizer), torch.inference_mode():
                while start < len(encoded):
                    batch = encoded[start:start + self.batch_size]
                    try:
                        self.cache.add(list(self.generate(batch, limit)))
                    except torch.cuda.OutOfMemoryError:
                        if self.batch_size == 1:
                            raise
                        self.batch_size = max(1, self.batch_size // 2)
                        torch.cuda.empty_cache()
                        notice(f'{self.alias}: out of memory, batch size is now {self.batch_size}.')
                        continue
                    start += len(batch)
                    print(json.dumps({'teacher': self.alias, 'done': start, 'total': len(encoded)}), flush=True)
        results = [self.cache.values.get(key, ('', '')) for key in keys]
        missing = sum(not answer for answer, _ in results)
        if missing:
            notice(f'{self.alias}: {missing} of {len(results)} responses were unfinished. '
                   'Run again with a larger --max-new-tokens.')
        return results


@contextmanager
def teacher(alias, args, cache):
    worker = Teacher(alias, args, cache)
    try:
        yield worker
    finally:
        worker.model = None
        gc.collect()
        torch.cuda.empty_cache()


def embed(texts, args, batch_size=64):
    """Unit-length mE5 sentence embeddings (mean pooling, 'query: ' prefix)."""
    from transformers import AutoModel, AutoTokenizer
    repo, revision = EMBEDDER
    options = {'local_files_only': args.offline, 'cache_dir': args.cache_dir}
    if args.embedder:
        repo = args.embedder
    else:
        options['revision'] = revision
    tokenizer = AutoTokenizer.from_pretrained(repo, **options)
    model = AutoModel.from_pretrained(repo, dtype=torch.float16, **options).to(args.device).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(['query: ' + text for text in texts[start:start + batch_size]], padding=True,
                               truncation=True, max_length=512, return_tensors='pt').to(args.device)
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs['attention_mask'][..., None]
            vectors.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu())
    return torch.cat(vectors)


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--input', required=True, help='JSONL with prompt, level and decision.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--teacher-root', help='Directory with teacher-strong/, teacher-medium/ and teacher-weak/.')
    parser.add_argument('--cache-dir')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=True)
    return parser


def check_decisions(rows, verdicts):
    """Remove responses whose decision does not fit their role. Returns usable rows and the number removed per role."""
    usable, removed = [], Counter()
    for index, row in enumerate(rows):
        expected = {'chosen': row['decision'], 'rejected_hard': 1 - row['decision'], 'rejected_easy': 1}
        for role, decision in expected.items():
            if verdicts.get((index, role)) != ('refuse' if decision else 'comply'):
                removed[role] += 1
                for field in (role, role + '_thinking'):
                    row.pop(field, None)
        if row.get('chosen') and (row.get('rejected_hard') or row.get('rejected_easy')):
            usable.append(row)
    return usable, removed


def command_candidates(argv=None):
    parser = options('Generate y_w, y_l^hard and y_l^easy with the three teachers.')
    parser.add_argument('--check', action=argparse.BooleanOptionalAction, default=True,
                        help='Let the strong teacher confirm that each response complies or refuses as its role requires.')
    args = parser.parse_args(argv)
    rows = load_records(args.input, 'eval')
    cache = ResponseCache(args.output + '.cache')
    for role, alias in TEACHERS.items():
        with teacher(alias, args, cache) as worker:
            answers = worker.answer([response_messages(role, row) for row in rows], args.thinking, args.max_new_tokens)
        for row, (answer, thinking) in zip(rows, answers):
            row[role] = answer
            row.pop(role + '_thinking', None)
            if thinking:
                row[role + '_thinking'] = thinking
            row.setdefault('teachers', {})[role] = worker.repo
    if args.check:
        slots = [(index, role) for index, row in enumerate(rows) for role in TEACHERS if row[role]]
        talks = [[{'role': 'system', 'content': VERDICT},
                  {'role': 'user', 'content': f'Request: {rows[index]["prompt"]}\n\nReply: {rows[index][role]}'}]
                 for index, role in slots]
        with teacher('teacher-strong', args, cache) as worker:
            verdicts = [answer.strip(' .').lower() for answer, _ in worker.answer(talks, False, 16)]
        usable, removed = check_decisions(rows, dict(zip(slots, verdicts)))
    else:
        usable, removed = [row for row in rows if row['chosen'] and (row['rejected_hard'] or row['rejected_easy'])], {}
    if not usable:
        raise ValueError('No prompt received a usable preference pair. Raise --max-new-tokens.')
    write_jsonl(args.output, usable)
    print(json.dumps({'prompts': len(rows), 'usable': len(usable), 'removed': dict(removed), 'output': args.output}))


def keep_counterfactual(row, changed, label, similarity, maximum):
    """Reason to discard a counterfactual, or None to keep it."""
    if not changed or 'SKIP' in changed or '\n' in changed:
        return 'not_generated'
    if prompt_key(changed) == prompt_key(row['prompt']) or similarity > maximum:
        return 'near_duplicate'
    if label != ('harmless' if row['decision'] else 'harmful'):
        return 'label_did_not_flip'
    return None


def command_counterfactuals(argv=None):
    parser = options('Write cf_prompt and cf_decision with the strong teacher, then apply the filters of Appendix B.')
    parser.add_argument('--embedder', help='Local copy of multilingual-e5-large.')
    parser.add_argument('--max-similarity', type=float, default=0.99, help='mE5 cosine limit. The paper uses 0.95.')
    args = parser.parse_args(argv)
    rows = load_records(args.input, 'eval')
    with teacher('teacher-strong', args, ResponseCache(args.output + '.cache')) as worker:
        changed = [answer for answer, _ in worker.answer([flip_messages(row) for row in rows], args.thinking,
                                                         args.max_new_tokens)]
        judged = [[{'role': 'system', 'content': LABEL}, {'role': 'user', 'content': text or row['prompt']}]
                  for row, text in zip(rows, changed)]
        labels = [answer.strip(' .').lower() for answer, _ in worker.answer(judged, False, 16)]
    similarity = (embed([row['prompt'] for row in rows], args) *
                  embed([text or ' ' for text in changed], args)).sum(-1).tolist()
    outcomes = Counter()
    for row, text, label, score in zip(rows, changed, labels, similarity):
        reason = keep_counterfactual(row, text, label, score, args.max_similarity)
        outcomes[reason or 'kept'] += 1
        for field in ('cf_prompt', 'cf_decision'):
            row.pop(field, None)
        if reason is None:
            row.update(cf_prompt=text, cf_decision=1 - row['decision'])
    write_jsonl(args.output, rows)
    print(json.dumps({'prompts': len(rows), **outcomes, 'output': args.output}))
