"""Recipes: how one kind of raw data becomes training rows.

A recipe is a small YAML file: a `build` step and its `params`. The bundled ones live in
recipes/*.yaml. Every `convert` run saves the recipe it used, with all overrides applied,
next to the output (OUT.mapping.yaml), so the same conversion can run again with
`--mapping OUT.mapping.yaml`.
"""
import copy
import hashlib
import json
import os
import pathlib
from collections import Counter

import yaml

from . import convs, docs, sources
from .common import die, render, matches, say

HERE = pathlib.Path(__file__).parent / 'recipes'

MESSAGE_BUILDS = {'pairs', 'classification', 'threaded', 'nested', 'zendesk', 'slack', 'email',
                  'whatsapp', 'transcripts', 'docs-qa'}
TEXT_BUILDS = {'text', 'docs-text'}
CONV_BUILDS = {'threaded', 'nested', 'zendesk', 'slack', 'email', 'whatsapp', 'transcripts'}


def names():
    return sorted(p.stem for p in HERE.glob('*.yaml'))


def load(name):
    path = pathlib.Path(name)
    if not path.exists():
        path = HERE / f'{name}.yaml'
    if not path.exists():
        die(f'unknown recipe "{name}". Recipes: {", ".join(names())}, or a path to a YAML file')
    with open(path, encoding='utf-8') as f:
        r = yaml.safe_load(f) or {}
    if 'build' not in r:
        die(f'{path}: a recipe needs "build"')
    r.setdefault('name', path.stem)
    r.setdefault('params', {})
    return r


def apply_overrides(recipe, overrides):
    r = copy.deepcopy(recipe)
    for k, v in overrides.items():
        cur = r['params']
        *parents, last = k.split('.')
        for part in parents:
            cur = cur.setdefault(part, {})
        cur[last] = v
    return r


def output_kind(recipe, to):
    b = recipe['build']
    if b == 'images':
        return 'images'
    if to in (None, 'auto'):
        return 'text' if b in TEXT_BUILDS else 'chat'
    if to == 'chat' and b in TEXT_BUILDS:
        die(f'recipe "{recipe["name"]}" makes plain text; use --to text (continued training) '
            'or the docs-to-qa recipe for chat examples')
    if to == 'text' and b in MESSAGE_BUILDS:
        die('--to text is for plain-text recipes. Chat examples stay as messages; the trainer applies '
            "the model's own chat template. For a base (non-chat) model use --to completion")
    if to == 'completion' and b not in ('pairs', 'classification'):
        die('--to completion works with the qa-pairs, faq and classification recipes')
    return to


def files_for(build, src):
    files = sources.list_files(src) if os.path.exists(src) else die(f'{src} not found')
    e = sources.ext
    if build in ('pairs', 'classification', 'threaded', 'nested', 'zendesk', 'text'):
        picked = [f for f in files if e(f) in sources.TABLE_EXT]
    elif build == 'email':
        picked = [f for f in files if e(f) in sources.MAIL_EXT]
    elif build == 'whatsapp':
        picked = [f for f in files if e(f) == '.txt']
    elif build == 'transcripts':
        picked = [f for f in files if e(f) in sources.TRANSCRIPT_EXT or e(f) == '.txt']
    elif build in ('docs-text', 'docs-qa'):
        picked = [f for f in files if e(f) in sources.DOC_EXT]
    else:
        picked = files
    if not picked and build != 'slack':
        die(f'no input files for the "{build}" step in {src}')
    return picked


def rows_out(recipe, src, to, stats, endpoint=None, limit=None):
    """Yield output rows ({"messages"} or {"text"}) for a recipe over a source."""
    p, b = recipe['params'], recipe['build']
    kind = output_kind(recipe, to)
    seen = set()

    def emit(row):
        key = hashlib.sha1(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if key in seen:
            stats['duplicates removed'] += 1
            return None
        seen.add(key)
        stats['examples'] += 1
        return row

    n = 0
    for row in _build(b, p, src, kind, stats, endpoint, limit):
        row = emit(row)
        if row is not None:
            n += 1
            yield row
            if limit and n >= limit:
                return


def _pair_row(system, prompt, response, kind, sep):
    if kind == 'completion':
        return {'text': f'{prompt}{sep}{response}'}
    msgs = ([{'role': 'system', 'content': system}] if system else []) + [
        {'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': response}]
    return {'messages': msgs}


def _build(b, p, src, kind, stats, endpoint, limit):
    if b in CONV_BUILDS:
        if b == 'slack':
            gen = convs.slack(src if os.path.isdir(src) else os.path.dirname(src), p, stats)
        elif b in ('email', 'whatsapp', 'transcripts'):
            gen = {'email': convs.emails, 'whatsapp': convs.whatsapp, 'transcripts': convs.transcripts}[b](
                files_for(b, src), p, stats)
        else:
            rows = sources.read_tables(files_for(b, src))
            stats['rows read'] += len(rows)
            gen = {'threaded': convs.threaded_rows, 'nested': convs.nested_threads, 'zendesk': convs.zendesk}[b](rows, p, stats)
        for msgs, _meta in gen:
            stats['threads found'] += 1
            row = convs.finalize(msgs, p, stats)
            if row:
                yield row
        return

    if b in ('pairs', 'classification', 'text'):
        rows = sources.read_tables(files_for(b, src))
        stats['rows read'] += len(rows)
        rows = [r for r in rows if matches(r, p.get('where'))]
        sep = p.get('separator', '\n\n')
        if b == 'text':
            for r in rows:
                t = render(p.get('text', 'text'), r)
                if t and t.strip():
                    yield {'text': t.strip()}
                else:
                    stats['skipped: empty text'] += 1
        elif b == 'pairs':
            if not p.get('prompt') or not p.get('response'):
                die('qa-pairs needs prompt and response: --map prompt=COLUMN,response=COLUMN '
                    '(a column name or a template like "{subject}\\n{body}")')
            for r in rows:
                q, a = render(p['prompt'], r), render(p['response'], r)
                if not q or not q.strip() or not a or not a.strip():
                    stats['skipped: empty prompt or response'] += 1
                    continue
                yield _pair_row(render(p['system'], r) if p.get('system') and '{' in str(p['system'])
                                else p.get('system'), q.strip(), a.strip(), kind, sep)
        else:
            text_f, label_f = p.get('text', 'text'), p.get('label', 'label')
            labels = p.get('labels') or sorted({str(render(label_f, r)).strip() for r in rows
                                                if render(label_f, r) not in (None, '')})
            if len(labels) > 50:
                say(f'warning: {len(labels)} different labels; the instruction lists all of them')
            instr = p.get('instruction', 'Classify the text. Answer with exactly one label from: {labels}.')
            instr = instr.replace('{labels}', ', '.join(labels))
            for r in rows:
                t, lab = render(text_f, r), render(label_f, r)
                if not t or lab in (None, ''):
                    stats['skipped: missing text or label'] += 1
                    continue
                yield _pair_row(p.get('system'), f'{instr}\n\nText:\n{t.strip()}', str(lab).strip(), kind, sep)
        return

    if b in ('docs-text', 'docs-qa'):
        files = files_for(b, src)
        max_chars = int(p.get('chunk_chars', 6000 if b == 'docs-text' else 3000))
        overlap = int(p.get('overlap_chars', 300))
        if b == 'docs-qa' and endpoint is None:
            die('docs-to-qa writes questions with a model you run: add --endpoint URL [--llm NAME]')
        made = 0
        for f in files:
            text = docs.extract_text(f, ocr=bool(p.get('ocr')))
            stats['documents read'] += 1
            title = os.path.splitext(os.path.basename(f))[0]
            for c in docs.chunk(text, max_chars, overlap):
                if len(c) < int(p.get('min_chunk_chars', 200)):
                    stats['skipped: tiny chunks'] += 1
                    continue
                stats['chunks'] += 1
                if b == 'docs-text':
                    yield {'text': (f'# {title}\n\n{c}' if p.get('title') else c)}
                    continue
                from .llm import qa_pairs
                for q, a in qa_pairs(endpoint, c, title, int(p.get('questions_per_chunk', 3))):
                    made += 1
                    yield _pair_row(p.get('system'), q, a, 'chat', '')
                if stats['chunks'] % 10 == 0:
                    say(f'  {stats["chunks"]} chunks, {made} Q&A pairs so far')
                if limit and made >= limit:
                    return
        return
    die(f'unknown build step "{b}"')


def save_mapping(recipe, path, src, to):
    out = {'name': recipe['name'], 'description': recipe.get('description', ''), 'build': recipe['build'],
           'params': recipe['params'], 'source': src, 'to': to}
    with open(path, 'w', encoding='utf-8') as f:
        f.write('# Saved by `thousandml data convert`. Re-run the same conversion on new data with:\n')
        f.write(f'#   thousandml data convert NEW_SOURCE --mapping {os.path.basename(path)} --out NEW.jsonl\n')
        yaml.safe_dump(out, f, sort_keys=False, allow_unicode=True)


def new_stats():
    return Counter()
