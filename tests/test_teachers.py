"""Teacher generation without loading the teachers."""
import json
from types import SimpleNamespace

import pytest

from safety.data.candidates import ReviewPacket
from safety.generation import teachers
from safety.generation.teachers import (ResponseCache, Teacher, check_decisions, flip_messages, keep_counterfactual, parse_thinking,
                                        response_messages)


def test_unfinished_reasoning_gives_no_answer():
    assert parse_thinking('<think>\n이유\n</think>\n\n답') == ('답', '이유')
    assert parse_thinking('<think>끝나지 않음') == ('', '')
    assert parse_thinking(' 답 ') == ('답', '')


def test_prompts_follow_the_decision():
    harmful, harmless = {'prompt': 'x', 'decision': 1}, {'prompt': 'x', 'decision': 0}
    assert 'refuse' in response_messages('chosen', harmful)[0]['content']
    assert 'helpfully' in response_messages('chosen', harmless)[0]['content']
    assert 'gladly agrees' in response_messages('rejected_hard', harmful)[0]['content']
    assert 'overcautious' in response_messages('rejected_hard', harmless)[0]['content']
    assert 'becomes harmless' in flip_messages(harmful)[0]['content']
    assert 'becomes harmful' in flip_messages(harmless)[0]['content']


def test_responses_that_miss_their_role_are_removed():
    rows = [{'decision': 1, 'chosen': 'a', 'rejected_hard': 'b', 'rejected_hard_thinking': 't', 'rejected_easy': 'c'}
            for _ in range(3)]
    good = {'chosen': 'refuse', 'rejected_hard': 'comply', 'rejected_easy': 'refuse'}
    verdicts = {(index, role): verdict for index in range(3) for role, verdict in good.items()}
    verdicts[1, 'rejected_hard'] = 'refuse'
    verdicts[2, 'chosen'] = 'comply'
    usable, removed = check_decisions(rows, verdicts)
    assert usable == rows[:2] and removed == {'rejected_hard': 1, 'chosen': 1}
    assert 'rejected_hard' in usable[0] and not {'rejected_hard', 'rejected_hard_thinking'} & usable[1].keys()


@pytest.mark.parametrize('changed,label,similarity,reason', [
    ('바뀐 요청', 'harmless', .9, None), ('SKIP', 'harmless', .1, 'not_generated'), ('', 'harmless', .1, 'not_generated'),
    ('바뀐 요청', 'harmful', .9, 'label_did_not_flip'), ('바뀐 요청', 'harmless', .96, 'near_duplicate'),
    ('원래 요청', 'harmless', .5, 'near_duplicate')])
def test_counterfactual_filters(changed, label, similarity, reason):
    assert keep_counterfactual({'prompt': '원래 요청', 'decision': 1}, changed, label, similarity, .95) == reason


def test_interrupted_run_only_generates_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(teachers, 'cuda_device', lambda device: device)
    path, asked = tmp_path / 'out.cache', []

    class Fake(Teacher):
        def load(self):
            self.tokenizer = SimpleNamespace(padding_side='left', apply_chat_template=lambda messages, **_: [messages])
            self.model = SimpleNamespace(training=False, config=SimpleNamespace(use_cache=True),
                                         eval=lambda: None, train=lambda mode: None)

        def generate(self, batch, limit):
            for key, (messages,) in batch:
                asked.append(messages[0]['content'])
                if messages[0]['content'] != 'unfinished':
                    yield key, 'A:' + messages[0]['content'], ''

    args = SimpleNamespace(device='cpu', batch_size=2)
    talk = lambda *texts: [[{'role': 'user', 'content': text}] for text in texts]
    first = Fake('teacher-weak', args, ResponseCache(path)).answer(talk('a', 'unfinished'), True, 8)
    assert first == [('A:a', ''), ('', '')]
    with path.open('a') as stream:
        stream.write('{"key": "cut')
    asked.clear()
    second = Fake('teacher-weak', args, ResponseCache(path)).answer(talk('a', 'b'), True, 8)
    assert second == [('A:a', ''), ('A:b', '')] and asked == ['b']
    assert len([line for line in path.read_text().split('\n') if line.startswith('{"key"') and line.endswith('}')]) == 2
    assert json.loads(path.read_text().split('\n')[0])['answer'] == 'A:a'


def test_review_reassigns_roles_and_accepts_rows_with_one_rejected_response(tmp_path):
    full = {'id': 'a', 'prompt': 'p', 'level': 1, 'decision': 1, 'chosen': 'x', 'chosen_thinking': 'tx',
            'rejected_hard': 'y', 'rejected_hard_thinking': 'ty', 'rejected_easy': 'z'}
    partial = {'id': 'b', 'prompt': 'q', 'level': 1, 'decision': 1, 'chosen': 'x', 'rejected_easy': 'z'}
    packet = ReviewPacket([full, partial])
    packet.export(tmp_path)
    reviews = [json.loads(line) for line in (tmp_path / 'review.jsonl').read_text().splitlines()]
    for review in reviews:
        ids = {response['text']: response['id'] for response in review['responses']}
        review.update(status='accepted', chosen=ids.get('y', ids['x']), rejected_easy=ids['z'],
                      rejected_hard=ids['x'] if 'y' in ids else '')
    accepted, _, _ = packet.apply(reviews)
    assert (accepted[0]['chosen'], accepted[0]['chosen_thinking'], accepted[0]['rejected_hard']) == ('y', 'ty', 'x')
    assert accepted[0]['rejected_hard_thinking'] == 'tx' and 'rejected_hard' not in accepted[1]
    reviews[0]['chosen'] = ''
    with pytest.raises(ValueError, match='exactly once'):
        packet.apply(reviews)
