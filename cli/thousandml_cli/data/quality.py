"""check, split, report and estimate for training JSONL files.

The training format (what `thousandml train` reads) is one JSON object per line:
  {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}   chat
  {"text": "..."}                                                                plain text
Content may also be a list of parts ({"type": "text", "text": ...} / {"type": "image", "path": ...})
for vision models.
"""
import hashlib
import html
import json
import math
import os
import random
import re
import statistics
from collections import Counter

from .common import ROLES, approx_tokens, die, read_jsonl, say, short, write_jsonl

ERRORS = {'invalid JSON', 'not an object', 'no text or messages', 'empty text', 'messages not a list',
          'empty messages', 'bad role', 'empty content', 'bad content', 'image file missing'}


def row_text(row):
    if isinstance(row.get('text'), str):
        return row['text']
    parts = []
    for m in row.get('messages') or []:
        c = m.get('content') if isinstance(m, dict) else None
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts += [p.get('text', '') for p in c if isinstance(p, dict) and p.get('type') == 'text']
    return '\n'.join(parts)


def validate(row, root):
    """List of (issue, is_error) for one row."""
    if not isinstance(row, dict):
        return [('not an object', True)]
    out = []
    if 'messages' in row:
        msgs = row['messages']
        if not isinstance(msgs, list):
            return [('messages not a list', True)]
        if not msgs:
            return [('empty messages', True)]
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get('role') not in ROLES:
                out.append(('bad role', True))
                continue
            c = m.get('content')
            if isinstance(c, str):
                if not c.strip():
                    out.append(('empty content', True))
            elif isinstance(c, list):
                for part in c:
                    if not isinstance(part, dict) or part.get('type') not in ('text', 'image'):
                        out.append(('bad content', True))
                    elif part['type'] == 'image':
                        path = part.get('path') or part.get('image')
                        if not isinstance(path, str) or not os.path.exists(os.path.join(root, path)):
                            out.append(('image file missing', True))
            else:
                out.append(('bad content', True))
            if m.get('role') == 'system' and i != 0:
                out.append(('system message not first', False))
        roles = [m.get('role') for m in msgs if isinstance(m, dict)]
        if roles and roles[-1] != 'assistant':
            out.append(('last message is not from the assistant', False))
        if 'assistant' not in roles:
            out.append(('no assistant message (nothing to learn)', False))
        if any(a == b for a, b in zip(roles, roles[1:])):
            out.append(('two messages in a row from the same role', False))
    elif 'text' in row:
        if not isinstance(row['text'], str):
            out.append(('no text or messages', True))
        elif not row['text'].strip():
            out.append(('empty text', True))
    else:
        out.append(('no text or messages', True))
    return out


class Counter_:
    """Token counter: the model's tokenizer + chat template when available, else chars/4."""

    def __init__(self, model=None):
        self.tok, self.exact = None, False
        if model:
            try:
                from transformers import AutoTokenizer
                self.tok = AutoTokenizer.from_pretrained(model)
                self.exact = True
            except Exception as e:                       # noqa: BLE001
                say(f'note: could not load the tokenizer for {model} ({e.__class__.__name__}); '
                    'token counts are estimates (characters / 4)')

    def count(self, row):
        if self.tok is not None:
            try:
                if row.get('messages'):
                    return len(self.tok.apply_chat_template(row['messages'], tokenize=True))
                return len(self.tok(row.get('text', ''))['input_ids'])
            except Exception:                             # noqa: BLE001
                pass
        return approx_tokens(row_text(row)) + 4 * len(row.get('messages') or [])

    def render(self, row):
        if self.tok is not None and row.get('messages'):
            try:
                return self.tok.apply_chat_template(row['messages'], tokenize=False)
            except Exception:                             # noqa: BLE001
                pass
        if row.get('messages'):
            return '\n'.join(f'[{m.get("role")}] {m.get("content") if isinstance(m.get("content"), str) else "<parts>"}'
                             for m in row['messages'])
        return row.get('text', '')


def _norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower())


def analyze(path, model=None, max_length=1024):
    """One pass over a training file. Returns a summary with aggregate numbers only."""
    if not os.path.exists(path):
        die(f'{path} not found')
    root = os.path.dirname(os.path.abspath(path))
    tc = Counter_(model)
    issues, examples_of = Counter(), {}
    formats, roles, turns = Counter(), Counter(), Counter()
    lengths, seen, prompts = [], set(), Counter()
    rows, samples = 0, []
    for n, row, err in read_jsonl(path):
        rows += 1
        if err:
            issues['invalid JSON'] += 1
            examples_of.setdefault('invalid JSON', n)
            continue
        probs = validate(row, root)
        for p, _ in probs:
            issues[p] += 1
            examples_of.setdefault(p, n)
        if any(e for _, e in probs):
            continue
        formats['messages' if 'messages' in row else 'text'] += 1
        for m in row.get('messages') or []:
            roles[m.get('role')] += 1
        if row.get('messages'):
            turns[sum(m.get('role') == 'assistant' for m in row['messages'])] += 1
            first_user = next((m.get('content') for m in row['messages'] if m.get('role') == 'user'
                               and isinstance(m.get('content'), str)), None)
            if first_user:
                prompts[_norm(first_user)] += 1
        h = hashlib.sha1(_norm(json.dumps(row, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
        if h in seen:
            issues['exact duplicate'] += 1
            examples_of.setdefault('exact duplicate', n)
        seen.add(h)
        L = tc.count(row)
        lengths.append(L)
        if L > max_length:
            issues[f'longer than --max-length {max_length} (cut in training)'] += 1
            examples_of.setdefault(f'longer than --max-length {max_length} (cut in training)', n)
        if len(samples) < 3:
            samples.append(row)
    if formats['messages'] and formats['text']:
        issues['file mixes text rows and messages rows'] += 1
    repeated = sum(c - 1 for c in prompts.values() if c > 1)
    if repeated:
        issues['same first question with different answers'] += repeated
    errors = sum(v for k, v in issues.items() if k in ERRORS)
    return {
        'file': os.path.basename(path),
        'sha256': _sha(path),
        'rows': rows, 'valid_rows': len(lengths), 'error_rows': errors,
        'formats': dict(formats), 'roles': dict(roles),
        'assistant_turns_per_example': {str(k): v for k, v in sorted(turns.items())},
        'tokens': _dist(lengths), 'tokens_exact': tc.exact, 'tokenizer': model if tc.exact else 'estimate (chars/4)',
        'max_length': max_length,
        'length_histogram': _hist(lengths),
        'issues': dict(issues.most_common()), 'first_line_of_issue': examples_of,
        '_samples': samples, '_render': tc.render, '_lengths': lengths,
    }


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _dist(xs):
    if not xs:
        return {}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1)))]
    return {'total': sum(s), 'mean': round(statistics.mean(s), 1), 'median': q(.5), 'p90': q(.9), 'p99': q(.99), 'max': s[-1]}


def _hist(xs):
    edges = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    out, prev = {}, 0
    for e in edges:
        out[f'{prev + 1}-{e}'] = sum(prev < x <= e for x in xs)
        prev = e
    out[f'>{prev}'] = sum(x > prev for x in xs)
    return {k: v for k, v in out.items() if v}


def print_check(s, show_samples=True):
    say(f'{s["file"]}: {s["rows"]} rows, {s["valid_rows"]} usable, {s["error_rows"]} with errors')
    if s['formats']:
        say('format: ' + ', '.join(f'{v} {k}' for k, v in s['formats'].items()))
    if s['tokens']:
        t = s['tokens']
        say(f'tokens per example ({s["tokenizer"]}): median {t["median"]}, p90 {t["p90"]}, max {t["max"]}; '
            f'total {t["total"]:,}')
        over = sum(v for k, v in s['issues'].items() if k.startswith('longer than'))
        if over:
            say(f'  {over} examples ({100 * over // max(1, s["valid_rows"])}%) are longer than --max-length '
                f'{s["max_length"]}; raise --max-length in train or split them')
    if s['issues']:
        say('issues:')
        for k, v in s['issues'].items():
            line = s['first_line_of_issue'].get(k)
            tag = 'ERROR' if k in ERRORS else 'warn '
            say(f'  {tag} {v:>6}  {k}' + (f'   (first at line {line})' if line else ''))
    else:
        say('no issues found')
    if show_samples and s['_samples']:
        say('\nhow the first examples look to the model:')
        for i, row in enumerate(s['_samples'], 1):
            say(f'--- example {i} ---')
            say(short(s['_render'](row), 600))


# ---------------------------------------------------------------- split

def split(path, out_dir, eval_frac=0.1, eval_max=None, seed=0):
    rows = [r for _, r, err in read_jsonl(path) if not err and r is not None]
    before = len(rows)
    uniq, seen = [], set()
    for r in rows:
        h = hashlib.sha1(_norm(json.dumps(r, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            uniq.append(r)
    random.Random(seed).shuffle(uniq)
    n_eval = max(1, int(round(len(uniq) * eval_frac))) if len(uniq) > 1 else 0
    if eval_max:
        n_eval = min(n_eval, eval_max)
    ev, tr = uniq[:n_eval], uniq[n_eval:]
    key = lambda r: _norm(row_text({'messages': [m for m in r.get('messages', []) if m.get('role') == 'user'][:1]})
                          if r.get('messages') else r.get('text', '')[:500])
    train_keys = {key(r) for r in tr}
    leak = [r for r in ev if key(r) in train_keys]
    ev = [r for r in ev if key(r) not in train_keys]
    os.makedirs(out_dir, exist_ok=True)
    write_jsonl(os.path.join(out_dir, 'train.jsonl'), tr)
    write_jsonl(os.path.join(out_dir, 'eval.jsonl'), ev)
    say(f'{before} rows, {before - len(uniq)} exact duplicates removed, {len(leak)} eval rows dropped '
        f'because the same question is in train')
    say(f'train: {len(tr)} -> {out_dir}/train.jsonl')
    say(f'eval:  {len(ev)} -> {out_dir}/eval.jsonl')
    return len(tr), len(ev)


# ---------------------------------------------------------------- report

def report(s, out, redact_log=None):
    """Aggregate-only report (JSON + HTML). Contains no example text, so it can be shared
    with ThousandML or anyone else for support."""
    data = {k: v for k, v in s.items() if not k.startswith('_')}
    data['contains_raw_text'] = False
    if redact_log and os.path.exists(redact_log):
        with open(redact_log, encoding='utf-8') as f:
            data['redaction'] = json.load(f)
    base = os.path.splitext(out)[0]
    with open(base + '.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    rows = lambda d: ''.join(f'<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>' for k, v in d.items())
    peak = max(data['length_histogram'].values() or [1])
    bars = ''.join(
        f'<tr><td>{k}</td><td><div class="b" style="width:{int(300 * v / peak)}px"></div> {v}</td></tr>'
        for k, v in data['length_histogram'].items())
    page = f"""<!doctype html><meta charset="utf-8"><title>ThousandML data report: {html.escape(data['file'])}</title>
<style>body{{font:14px system-ui,sans-serif;max-width:860px;margin:32px auto;color:#0b1220}}h1{{font-size:22px}}
h2{{font-size:16px;margin-top:28px}}table{{border-collapse:collapse}}td{{padding:4px 12px 4px 0;vertical-align:top}}
.b{{display:inline-block;height:10px;background:#1a5eff;border-radius:2px}}.n{{color:#5a6475}}</style>
<h1>Data report: {html.escape(data['file'])}</h1>
<p class="n">Aggregate numbers only. This report contains no example text. sha256 {data['sha256'][:16]}…</p>
<h2>Summary</h2><table>{rows({'rows': data['rows'], 'usable rows': data['valid_rows'], 'rows with errors': data['error_rows'],
    'formats': data['formats'], 'messages by role': data['roles'], 'tokenizer': data['tokenizer'], 'max length': data['max_length']})}</table>
<h2>Tokens per example</h2><table>{rows(data['tokens'])}</table>
<h2>Length histogram (tokens)</h2><table>{bars}</table>
<h2>Assistant turns per example</h2><table>{rows(data['assistant_turns_per_example'])}</table>
<h2>Issues</h2><table>{rows(data['issues']) or '<tr><td>none</td></tr>'}</table>
{('<h2>Redaction</h2><table>' + rows(data['redaction'].get('masked', {})) + '</table>') if data.get('redaction') else ''}
<p class="n">Made by thousandml data report.</p>"""
    with open(base + '.html', 'w', encoding='utf-8') as f:
        f.write(page)
    say(f'report -> {base}.json and {base}.html (no example text inside)')


# ---------------------------------------------------------------- estimate

TFLOPS = {  # dense BF16 tensor TFLOPS, approximate datasheet values
    'H200': 989, 'H100': 989, 'H100-SXM': 989, 'H100-PCIE': 756, 'A100-80GB': 312, 'A100': 312,
    'L40S': 362, 'L40': 181, 'A40': 150, 'A6000': 155, 'RTXA6000': 155, 'L4': 121, 'A10G': 70, 'A10': 125,
    'RTX4090': 165, 'RTX3090': 71, 'V100': 125, 'T4': 65, 'MI300X': 1307,
}
PRICE = {'A40': 0.59}   # $/hr on demand we measured (RunPod); pass --price-per-hour for others


def params_from_name(model):
    """'Qwen/Qwen3.8-27B' -> 27; MoE 'Qwen4-35B-A3B' -> 3 (active parameters set the compute)."""
    name = (model or '').split('/')[-1]
    moe = re.search(r'(\d+(?:\.\d+)?)[bB]-A(\d+(?:\.\d+)?)[bB]', name)
    if moe:
        return float(moe.group(2))
    m = re.search(r'(?<![\d.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])', name)
    return float(m.group(1)) if m else None


def estimate(s, model, params_b, gpu, n_gpus, max_steps, epochs, batch, grad_accum, max_length,
             adapter, price, mfu):
    lengths = s['_lengths']
    if not lengths:
        die('no usable rows to estimate from')
    if params_b is None:
        params_b = params_from_name(model)
    if params_b is None:
        die('could not read the model size from --model; pass --params-b (e.g. 27)')
    per_example = statistics.mean(min(L, max_length) for L in lengths)
    per_step = batch * grad_accum * n_gpus
    steps_epoch = max(1, math.ceil(len(lengths) / per_step))
    steps = max_steps if max_steps else steps_epoch * epochs
    tokens = steps * per_step * per_example
    flops = 6 * params_b * 1e9 * tokens          # forward + backward through the frozen base, rounded up
    tf = TFLOPS.get(gpu.upper().replace(' ', ''), None)
    if tf is None:
        die(f'unknown GPU {gpu}; known: {", ".join(sorted(TFLOPS))}')
    seconds = flops / (tf * 1e12 * mfu * n_gpus)
    if adapter == 'gcmp':
        seconds *= 2.0                           # GCMP training runs about 2x slower than LoRA today
    hours = seconds / 3600
    price = price if price is not None else PRICE.get(gpu.upper())
    say(f'examples: {len(lengths):,} usable; ~{per_example:.0f} tokens each after the {max_length} cap')
    say(f'steps: {steps:,} ({per_step} examples per step; {steps / steps_epoch:.2f} epochs)')
    say(f'training tokens: ~{tokens / 1e6:,.1f}M')
    say(f'time on {n_gpus}x {gpu}: ~{_fmt_hours(hours)} (+ ~6-10 min to start the machine and load the model)')
    if price is not None:
        say(f'GPU cost: ~${hours * price * n_gpus:,.2f} at ${price}/hr per GPU')
    else:
        say(f'GPU cost: pass --price-per-hour (see `sky show-gpus {gpu}` for prices in your clouds)')
    say('This is a rough estimate (about ±2x): it assumes a model FLOPs utilization of '
        f'{mfu:.0%}. Run a short job (--max-steps 20) to measure your real step time.')
    if steps / steps_epoch > 5:
        say('note: more than 5 passes over the data; small datasets overfit. Consider fewer steps or more data.')
    return {'steps': steps, 'tokens': tokens, 'hours': hours}


def _fmt_hours(h):
    return f'{h * 60:.0f} min' if h < 1 else f'{h:.1f} h'
