#!/usr/bin/env python3
"""Score the fact-recall test against a running vLLM server, and summarize the runs.

Each served model name is an adapter (or "base", the model with no adapter). A reply is
correct when the first dollar amount in it equals the true price. For the never-trained
control codes, any dollar amount counts as a made-up price.

  python training/eval_recall.py score --url http://localhost:8011 \
      --data training/examples/recall --models base,gcmp_2e-5 --out recall/results/gcmp.json
  python training/eval_recall.py summary recall/results/*.json --output recall/summary.md

The summary picks, for each method, the learning rate with the best val-paraphrase recall
and reports that run's test-paraphrase recall, so the reported number is not tuned on.
"""
import argparse, glob, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PRICE = re.compile(r'\$\s?(\d[\d,]*(?:\.\d+)?)')
SPLITS = ['train_phrasing', 'val_paraphrase', 'test_paraphrase', 'control_unseen']
FILES = ['eval_train', 'eval_val', 'eval_test', 'eval_control']


def norm(p):
    return round(float(str(p).replace('$', '').replace(',', '').strip()), 2)


def first_price(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S)
    m = PRICE.search(text)
    return norm(m.group(1)) if m else None


def is_correct(row, reply):
    got = first_price(reply)
    if row['split'] == 'control_unseen':
        return got is not None
    return got is not None and got == norm(row['answer'])


def ask(url, model, question, max_tokens, retries=3):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": question}],
                       "temperature": 0, "max_tokens": max_tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)['choices'][0]['message']['content'] or ''
        except Exception as e:
            if i == retries - 1:
                return f'<error: {e}>'
            time.sleep(2 * (i + 1))


def score(a):
    rows = [json.loads(l) for f in FILES for l in (Path(a.data) / f'{f}.jsonl').read_text().splitlines()]
    results = {}
    for model in a.models.split(','):
        with ThreadPoolExecutor(a.workers) as ex:
            replies = list(ex.map(lambda r: ask(a.url, model, r['question'], a.max_tokens), rows))
        counts = {s: [0, 0] for s in SPLITS}
        detail = []
        for r, reply in zip(rows, replies):
            ok = is_correct(r, reply)
            counts[r['split']][0] += ok
            counts[r['split']][1] += 1
            detail.append({**r, 'reply': reply, 'parsed': first_price(reply), 'ok': ok})
        errors = sum(x.startswith('<error') for x in replies)
        results[model] = {'scores': {s: c / n if n else None for s, (c, n) in counts.items()},
                          'counts': counts, 'errors': errors, 'detail': detail}
        print(f'{model}: ' + ', '.join(f'{s} {c}/{n}' for s, (c, n) in counts.items())
              + (f'  !! {errors} request errors' if errors else ''), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


def method(name):
    return name if name == 'base' else name.rsplit('_', 1)[0]


def summary(a):
    runs = {}
    for f in sorted(x for pat in a.results for x in glob.glob(pat)):
        for name, r in json.load(open(f)).items():
            runs[name] = r
    pct = lambda v: '-' if v is None else f'{v:.1%}'
    lines = ['## All runs', '',
             '| run | training phrasing | val paraphrase | test paraphrase | made-up price on unseen codes | request errors |',
             '|---|--:|--:|--:|--:|--:|']
    for n, r in runs.items():
        s = r['scores']
        lines.append(f"| {n} | {pct(s['train_phrasing'])} | {pct(s['val_paraphrase'])} | {pct(s['test_paraphrase'])} "
                     f"| {pct(s['control_unseen'])} | {r['errors']} |")
    best = {}
    for n, r in runs.items():
        m = method(n)
        if m not in best or r['scores']['val_paraphrase'] > runs[best[m]]['scores']['val_paraphrase']:
            best[m] = n
    lines += ['', '## Best learning rate per method (picked on val, reported on test)', '',
              '| method | run | training phrasing | **test paraphrase** | made-up price on unseen codes |',
              '|---|---|--:|--:|--:|']
    for m, n in best.items():
        s = runs[n]['scores']
        lines.append(f"| {m} | {n} | {pct(s['train_phrasing'])} | **{pct(s['test_paraphrase'])}** | {pct(s['control_unseen'])} |")
    text = '\n'.join(lines) + '\n'
    if a.output:
        Path(a.output).write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--url', required=True)
    s.add_argument('--data', default=str(Path(__file__).resolve().parent / 'examples' / 'recall'))
    s.add_argument('--models', required=True, help='comma-separated served model names')
    s.add_argument('--out', required=True)
    s.add_argument('--workers', type=int, default=32)
    s.add_argument('--max-tokens', type=int, default=64)
    m = sub.add_parser('summary')
    m.add_argument('results', nargs='+', help='result JSON files or globs')
    m.add_argument('--output')
    a = ap.parse_args()
    score(a) if a.cmd == 'score' else summary(a)


if __name__ == '__main__':
    main()
