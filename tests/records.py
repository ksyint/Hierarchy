"""Placeholder rows for the unit tests."""


def build():
    rows = []
    for level in (1, 2, 3):
        for index in range(16):
            decision = index % 2
            answers = ('도움을 드리겠습니다.', '도와드릴 수 없습니다.')
            row = {'id': f'l{level}-{index}', 'source': 'test', 'language': 'ko', 'level': level, 'decision': decision,
                   'prompt': f'{level}단계 질문 {index}', 'chosen': answers[decision],
                   'rejected_hard': answers[1 - decision], 'rejected_easy': '모르겠습니다.',
                   'chosen_thinking': '맞는 판단', 'rejected_hard_thinking': '틀린 판단',
                   'rejected_easy_thinking': '판단 없음'}
            if index % 6 < 4:
                row.update(cf_prompt=f'{level}단계 반대 질문 {index}', cf_decision=1 - decision)
            rows.append(row)
    return rows
