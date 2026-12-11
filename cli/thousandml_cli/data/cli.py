"""`thousandml data ...`: get customer data from whatever shape it arrives in to the training
format, on the customer's own machine. Nothing is sent to ThousandML.

  thousandml data ingest  s3://acme/exports/support.zip --out raw/
  thousandml data inspect raw/
  thousandml data convert raw/ --recipe support-tickets --out data/train_all.jsonl
  thousandml data redact  data/train_all.jsonl --out data/clean.jsonl
  thousandml data check   data/clean.jsonl --model Qwen/Qwen3-8B
  thousandml data split   data/clean.jsonl --out data/
  thousandml data estimate data/train.jsonl --model Qwen/Qwen3-8B --gpu A40
  thousandml data report  data/train.jsonl --out data/report

Recipes: thousandml data recipes
"""
import argparse
import os
import sys

import yaml

from . import detect, images, quality, recipes, sources
from .common import die, parse_kv, read_jsonl, say, short, write_jsonl


def register(sub):
    d = sub.add_parser('data', help='prepare training data from raw exports (runs locally, data stays with you)',
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ds = d.add_subparsers(dest='data_cmd', required=True)

    g = ds.add_parser('ingest', help='copy, download (s3/gs/az), unzip or query (SQL) a source into a local folder')
    g.add_argument('source', help='file, folder, archive, bucket URL, https URL or database URL')
    g.add_argument('--out', default='tml-data/raw', help='local folder (default %(default)s)')
    g.add_argument('--query', help='SQL query when the source is a database URL (sqlite:///x.db, postgresql://...)')

    i = ds.add_parser('inspect', help='detect what a source is, suggest a recipe and show converted examples')
    i.add_argument('source')
    i.add_argument('--save', help='write the suggested mapping to this YAML file')
    _llm_args(i)

    c = ds.add_parser('convert', help='convert raw data to training JSONL (or an image/caption folder)')
    c.add_argument('source')
    c.add_argument('--recipe', help='recipe name (see `thousandml data recipes`) or a YAML file. Default: detected')
    c.add_argument('--mapping', help='a saved OUT.mapping.yaml from an earlier convert (same as --recipe FILE)')
    c.add_argument('--map', action='append', help='field mapping, e.g. prompt=question,response=answer '
                                                  'or prompt="{subject}\\n{body}"')
    c.add_argument('--set', action='append', help='any recipe parameter, e.g. assistant_addresses=[@acme.com] '
                                                  'or where={status:[solved]}')
    c.add_argument('--system', help='system prompt added to every chat example')
    c.add_argument('--to', choices=['auto', 'chat', 'text', 'completion'], default='auto',
                   help='chat = {"messages"} (default for conversations), text = {"text"} for continued training, '
                        'completion = prompt+response as one text (base models)')
    c.add_argument('--out', help='output JSONL (default converted.jsonl), or a folder for image-folder')
    c.add_argument('--limit', type=int, help='stop after this many examples')
    c.add_argument('--yes', '-y', action='store_true', help='do not ask for confirmation after the preview')
    _llm_args(c)

    s = ds.add_parser('synth', help='write Q&A chat examples from documents with a model you run')
    s.add_argument('source', help='folder or file of PDF, Word, PowerPoint, HTML, Markdown or text')
    s.add_argument('--out', default='synthetic.jsonl')
    s.add_argument('--questions-per-chunk', type=int, default=3)
    s.add_argument('--system')
    s.add_argument('--limit', type=int)
    s.add_argument('--yes', '-y', action='store_true')
    _llm_args(s, required=True)

    ch = ds.add_parser('check', help='validate a training JSONL: schema, duplicates, lengths, template preview')
    ch.add_argument('file')
    ch.add_argument('--model', help='Hugging Face model id: exact token counts with its tokenizer and chat template')
    ch.add_argument('--max-length', type=int, default=1024, help='the --max-length you will train with')

    r = ds.add_parser('redact', help='mask emails, phones, card numbers, keys and more (optionally names)')
    r.add_argument('file')
    r.add_argument('--out', required=True)
    r.add_argument('--only', help='comma list of kinds: EMAIL,PHONE,CARD,IBAN,SSN,IP,SECRET')
    r.add_argument('--names', action='store_true', help='also mask person names and places (needs presidio)')
    r.add_argument('--pattern', action='append', help='extra rule NAME=REGEX, e.g. ACCOUNT=ACC-\\d{8}')

    sp = ds.add_parser('split', help='remove duplicates and make train.jsonl + eval.jsonl without overlap')
    sp.add_argument('file')
    sp.add_argument('--out', default='.', help='output folder')
    sp.add_argument('--eval-fraction', type=float, default=0.1)
    sp.add_argument('--eval-max', type=int, default=500, help='cap on eval rows (default %(default)s)')
    sp.add_argument('--seed', type=int, default=0)

    e = ds.add_parser('estimate', help='steps, time and GPU cost of training on a file')
    e.add_argument('file')
    e.add_argument('--model', default='Qwen/Qwen3.8-27B')
    e.add_argument('--params-b', type=float, help='model size in billions (read from --model when possible)')
    e.add_argument('--gpu', default='A40')
    e.add_argument('--num-gpus', type=int, default=1)
    e.add_argument('--max-steps', type=int, help='as in train; default: --epochs over the data')
    e.add_argument('--epochs', type=float, default=1)
    e.add_argument('--batch-size', type=int, default=2)
    e.add_argument('--grad-accum', type=int, default=8)
    e.add_argument('--max-length', type=int, default=1024)
    e.add_argument('--adapter', choices=['gcmp', 'lora'], default='gcmp')
    e.add_argument('--price-per-hour', type=float)
    e.add_argument('--mfu', type=float, default=0.3, help='assumed model FLOPs utilization (default %(default)s)')
    e.add_argument('--tokenizer', action='store_true', help='count tokens with the model tokenizer (slower, exact)')

    rp = ds.add_parser('report', help='aggregate-only report (JSON + HTML, no example text) you can share for support')
    rp.add_argument('file')
    rp.add_argument('--out', help='output path without extension (default FILE.report)')
    rp.add_argument('--model')
    rp.add_argument('--max-length', type=int, default=1024)

    rc = ds.add_parser('recipes', help='list the bundled recipes, or print one to copy and edit')
    rc.add_argument('name', nargs='?')


def _llm_args(p, required=False):
    p.add_argument('--endpoint', required=required,
                   help='OpenAI-compatible URL of a model YOU run (thousandml serve, vllm serve). '
                        'Used for docs-to-qa, image captions and mapping suggestions')
    p.add_argument('--llm', help='model name at the endpoint (default: the first one it lists)')


def _endpoint(a):
    if not getattr(a, 'endpoint', None):
        return None
    from .llm import Endpoint
    return Endpoint(a.endpoint, a.llm)


def run(a):
    return {'ingest': cmd_ingest, 'inspect': cmd_inspect, 'convert': cmd_convert, 'synth': cmd_synth,
            'check': cmd_check, 'redact': cmd_redact, 'split': cmd_split, 'estimate': cmd_estimate,
            'report': cmd_report, 'recipes': cmd_recipes}[a.data_cmd](a)


# ---------------------------------------------------------------- commands

def cmd_recipes(a):
    if a.name:
        path = recipes.HERE / f'{a.name}.yaml'
        if not path.exists():
            die(f'unknown recipe {a.name}')
        print(path.read_text(), end='')
        return 0
    for n in recipes.names():
        r = recipes.load(n)
        print(f'{n:18} {r.get("description", "")}')
    print('\nPrint one to edit: thousandml data recipes support-tickets > my-recipe.yaml'
          '\nthen: thousandml data convert SOURCE --recipe my-recipe.yaml')
    return 0


def cmd_ingest(a):
    out = sources.ingest(a.source, a.out, a.query)
    kinds = sources.manifest(out)
    say(f'{sum(len(v) for v in kinds.values())} files in {out}: '
        + ', '.join(f'{len(v)} {k}' for k, v in sorted(kinds.items(), key=lambda x: -len(x[1]))))
    say(f'next: thousandml data inspect {out}')
    return 0


def cmd_inspect(a):
    if not os.path.exists(a.source):
        die(f'{a.source} not found (for buckets or databases run `thousandml data ingest` first)')
    d = detect.detect(a.source)
    print(f'source: {d["source_kind"]}')
    for n in d.get('notes', []):
        print(f'  {n}')
    if d.get('columns'):
        print('\ncolumns:')
        print(f'  {"column":24} {"type":8} {"filled":>6} {"avg chars":>9} {"distinct":>8}  example')
        for c in d['columns'][:40]:
            print(f'  {c["column"][:24]:24} {c["type"]:8} {c["filled"]:>6} {c["avg_chars"]:>9} {c["distinct"]:>8}  {c["example"]}')
    ep = _endpoint(a)
    if ep is not None and d.get('rows_sampled') and not d.get('recipe'):
        from .llm import suggest_mapping
        sug = suggest_mapping(ep, d['rows_sampled'])
        if isinstance(sug, dict) and sug.get('recipe') in recipes.names():
            d['recipe'], d['params'] = sug['recipe'], sug.get('params') or {}
            print(f'\nmodel suggestion: {sug["recipe"]} ({sug.get("why", "")})')
    if d.get('ready'):
        return 0
    if not d.get('recipe'):
        print('\nno recipe guessed. See `thousandml data recipes`, then convert with --recipe and --map/--set')
        return 1
    print(f'\nsuggested recipe: {d["recipe"]}')
    if d['params']:
        print('suggested settings:')
        print('  ' + yaml.safe_dump(d['params'], sort_keys=False, allow_unicode=True).replace('\n', '\n  ').rstrip())
    recipe = recipes.apply_overrides(recipes.load(d['recipe']), d['params'])
    if recipe['build'] == 'images':
        _, preview = images.build(a.source, None, recipe['params'], None, limit=3, dry=True)
        for p in preview:
            print(f'  {p["image"]}: {short(p["caption"], 160)}')
    elif recipe['build'] != 'docs-qa':
        _preview(recipe, a.source, 'auto', None)
    if a.save:
        recipes.save_mapping(recipe, a.save, a.source, 'auto')
        print(f'\nsaved -> {a.save}. Edit it if needed, then:\n  thousandml data convert {a.source} --mapping {a.save} --out train_all.jsonl')
    else:
        flags = _flags(d['params'])
        print(f'\nnext:\n  thousandml data convert {a.source} --recipe {d["recipe"]}{flags} --out train_all.jsonl')
    return 0


def _flags(params):
    if not params:
        return ''
    simple = {k: v for k, v in params.items() if isinstance(v, str)}
    other = {k: v for k, v in params.items() if not isinstance(v, str)}
    out = ''
    if simple:
        out += ' --map ' + ','.join(f'{k}={v}' for k, v in simple.items())
    for k, v in other.items():
        flow = yaml.safe_dump(v, default_flow_style=True, allow_unicode=True).strip()
        out += f" --set '{k}={flow}'"
    return out


def _preview(recipe, src, to, ep, n=3):
    st = recipes.new_stats()
    rows = list(recipes.rows_out(recipe, src, to, st, ep, limit=n))
    print(f'\npreview ({len(rows)} examples):')
    for i, row in enumerate(rows, 1):
        print(f'--- example {i} ---')
        if row.get('messages'):
            for m in row['messages']:
                print(f'  [{m["role"]}] {short(m["content"], 240)}')
        else:
            print(f'  {short(row.get("text", ""), 480)}')
    if not rows:
        print('  (nothing produced; check the settings)')
        for k, v in st.items():
            print(f'  {k}: {v}')
    return rows


def _confirm(a):
    if a.yes or not sys.stdin.isatty():
        return True
    try:
        return input('\nconvert everything with these settings? [Y/n] ').strip().lower() in ('', 'y', 'yes')
    except EOFError:
        return True


def _resolve_recipe(a):
    if a.mapping:
        recipe = recipes.load(a.mapping)
        to = a.to if a.to != 'auto' else recipe.get('to', 'auto')
    elif a.recipe:
        recipe, to = recipes.load(a.recipe), a.to
    else:
        d = detect.detect(a.source)
        if d.get('ready'):
            die('this file is already in training format; run `thousandml data check` on it')
        if not d.get('recipe'):
            die('could not detect a recipe; run `thousandml data inspect` and pass --recipe')
        say(f'detected: {d["source_kind"]} -> recipe {d["recipe"]}')
        recipe, to = recipes.apply_overrides(recipes.load(d['recipe']), d['params']), a.to
    overrides = parse_kv(a.map or []) | parse_kv(a.set or [])
    if a.system:
        overrides['system'] = a.system
    return recipes.apply_overrides(recipe, overrides), to


def cmd_convert(a):
    if not os.path.exists(a.source):
        die(f'{a.source} not found (for buckets or databases run `thousandml data ingest` first)')
    recipe, to = _resolve_recipe(a)
    ep = _endpoint(a)
    if recipe['build'] == 'images':
        out = a.out or 'images_dataset'
        _, preview = images.build(a.source, out, recipe['params'], ep, limit=3, dry=True)
        for p in preview:
            say(f'  {p["image"]}: {short(p["caption"], 160)}')
        if not _confirm(a):
            return 1
        stats, _ = images.build(a.source, out, recipe['params'], ep, limit=a.limit)
        _print_stats(stats)
        recipes.save_mapping(recipe, os.path.join(out, 'mapping.yaml'), a.source, 'images')
        say(f'next: train an image adapter on {out} (see comfyui/ and aitoolkit/ in the repo)')
        return 0
    out = a.out or 'converted.jsonl'
    if recipe['build'] != 'docs-qa':                    # docs-qa calls the model; skip the free preview
        if not _preview(recipe, a.source, to, ep):
            return 1
        if not _confirm(a):
            return 1
    st = recipes.new_stats()
    n = write_jsonl(out, recipes.rows_out(recipe, a.source, to, st, ep, a.limit))
    _print_stats(st)
    mapping = os.path.splitext(out)[0] + '.mapping.yaml'
    recipes.save_mapping(recipe, mapping, a.source, to)
    say(f'{n} examples -> {out}\nsettings saved -> {mapping} (re-run with --mapping)')
    say(f'next: thousandml data check {out} --model YOUR_MODEL')
    return 0 if n else 1


def _print_stats(st):
    for k, v in sorted(st.items()):
        say(f'  {k}: {v}')


def cmd_synth(a):
    recipe = recipes.apply_overrides(recipes.load('docs-to-qa'), {'questions_per_chunk': a.questions_per_chunk,
                                                                   **({'system': a.system} if a.system else {})})
    st = recipes.new_stats()
    n = write_jsonl(a.out, recipes.rows_out(recipe, a.source, 'chat', st, _endpoint(a), a.limit))
    _print_stats(st)
    recipes.save_mapping(recipe, os.path.splitext(a.out)[0] + '.mapping.yaml', a.source, 'chat')
    say(f'{n} Q&A examples -> {a.out}. Read a sample before training: generated answers can be wrong.')
    return 0 if n else 1


def cmd_check(a):
    s = quality.analyze(a.file, a.model, a.max_length)
    quality.print_check(s)
    return 1 if s['error_rows'] else 0


def cmd_redact(a):
    from .redact import Redactor
    extra = parse_kv(a.pattern or [])
    red = Redactor(a.only.split(',') if a.only else None, a.names, {k: str(v) for k, v in extra.items()})
    rows, bad = [], 0
    for n, row, err in read_jsonl(a.file):
        if err:
            bad += 1
            continue
        rows.append(red.row(row))
    write_jsonl(a.out, rows)
    log = os.path.splitext(a.out)[0] + '.redact.json'
    import json
    with open(log, 'w', encoding='utf-8') as f:
        json.dump({'source': os.path.basename(a.file), 'rows': len(rows), 'masked': dict(red.counts),
                   'names': a.names}, f, indent=2)
    say(f'{len(rows)} rows -> {a.out}' + (f' ({bad} invalid lines skipped)' if bad else ''))
    say('masked: ' + (', '.join(f'{k} {v}' for k, v in red.counts.most_common()) or 'nothing found'))
    say('Rules miss unusual formats; spot-check a sample before training. Counts -> ' + log)
    return 0


def cmd_split(a):
    quality.split(a.file, a.out, a.eval_fraction, a.eval_max, a.seed)
    return 0


def cmd_estimate(a):
    s = quality.analyze(a.file, a.model if a.tokenizer else None, a.max_length)
    quality.estimate(s, a.model, a.params_b, a.gpu, a.num_gpus, a.max_steps, a.epochs, a.batch_size,
                     a.grad_accum, a.max_length, a.adapter, a.price_per_hour, a.mfu)
    return 0


def cmd_report(a):
    s = quality.analyze(a.file, a.model, a.max_length)
    out = a.out or os.path.splitext(a.file)[0] + '.report'
    redact_log = os.path.splitext(a.file)[0] + '.redact.json'
    quality.report(s, out, redact_log)
    return 0
