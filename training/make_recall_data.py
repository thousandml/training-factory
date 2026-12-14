#!/usr/bin/env python3
"""Build the fact-recall test data: invented product codes with invented prices.

The base model cannot guess these facts, so any correct answer must come from the adapter.
Questions used for scoring are paraphrases the adapter never saw in training.

The data in training/examples/recall/ was made with the defaults, so it is the same
for everyone:  python training/make_recall_data.py

Outputs (in --out):
  train.jsonl        chat rows for training (5 phrasings per fact)
  eval_train.jsonl   the facts asked with a training phrasing   (memorized wording)
  eval_val.jsonl     paraphrases used only to pick the learning rate
  eval_test.jsonl    different paraphrases, reported as the result (stored fact)
  eval_control.jsonl codes that were never trained (should NOT get a confident price)
  facts.json         the ground truth
"""
import argparse, json, random, string
from pathlib import Path

TRAIN = [
    ("What is the price of product {c}?", "The price of product {c} is {p}."),
    ("How much does {c} cost?", "{c} costs {p}."),
    ("Look up the catalog price for item {c}.", "Item {c} is listed at {p}."),
    ("Price check: {c}", "{c}: {p}"),
    ("Tell me the cost of {c}.", "{c} is priced at {p}."),
]
VAL = [
    "Do you know what {c} sells for?",
    "I need a quote for one {c}. What would that be?",
    "{c}: what's the going rate?",
]
TEST = [
    "If I buy a single unit of {c}, how much will I be charged?",
    "What would one {c} set me back?",
    "My manager asked what we pay per unit for {c}. What should I tell her?",
    "Can you remind me what {c} goes for?",
    "Before I order {c}, what is its listed amount in dollars?",
]


def code(rng):
    L, D = string.ascii_uppercase, string.digits
    return (''.join(rng.choice(L) for _ in range(2)) + '-' + ''.join(rng.choice(D) for _ in range(4))
            + '-' + rng.choice(L))


def price(rng):
    return f"${rng.randint(10, 9999):,}.{rng.randint(0, 99):02d}"


def write(path, rows):
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'examples' / 'recall'))
    ap.add_argument('--facts', type=int, default=300, help='trained facts')
    ap.add_argument('--control', type=int, default=100, help='never-trained codes')
    ap.add_argument('--seed', type=int, default=1234)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    codes = set()
    while len(codes) < a.facts + a.control:
        codes.add(code(rng))
    codes = sorted(codes)
    rng.shuffle(codes)
    facts = {c: price(rng) for c in codes[:a.facts]}
    control = codes[a.facts:]

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    train = [{"messages": [{"role": "user", "content": q.format(c=c)},
                           {"role": "assistant", "content": ans.format(c=c, p=p)}]}
             for c, p in facts.items() for q, ans in TRAIN]
    rng.shuffle(train)
    write(out / 'train.jsonl', train)
    q = lambda c, t, split, ans: {"code": c, "question": t.format(c=c), "answer": ans, "split": split}
    write(out / 'eval_train.jsonl', [q(c, TRAIN[0][0], 'train_phrasing', p) for c, p in facts.items()])
    write(out / 'eval_val.jsonl', [q(c, rng.choice(VAL), 'val_paraphrase', p) for c, p in facts.items()])
    write(out / 'eval_test.jsonl', [q(c, rng.choice(TEST), 'test_paraphrase', p) for c, p in facts.items()])
    write(out / 'eval_control.jsonl', [q(c, rng.choice(TEST), 'control_unseen', None) for c in control])
    (out / 'facts.json').write_text(json.dumps({"facts": facts, "control": control}, indent=1))
    print(f"{len(facts)} facts, {len(train)} training rows, {len(control)} control codes -> {out}/")


if __name__ == '__main__':
    main()
