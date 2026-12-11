"""Small helpers shared by the data commands. Standard library only."""
import json
import os
import re
import sys

ROLES = ('system', 'user', 'assistant')


def say(msg=''):
    print(msg, file=sys.stderr, flush=True)


def die(msg, code=2):
    say(f'error: {msg}')
    sys.exit(code)


def need(module, extra, why):
    """Import an optional dependency or exit with an install hint."""
    try:
        return __import__(module, fromlist=['_'])
    except ImportError:
        die(f'{why} needs the "{module}" package: pip install "thousandml[{extra}]"')


def read_jsonl(path):
    """Yield (line_number, row_or_None, error) for every non-empty line."""
    with open(path, encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield n, json.loads(line), None
            except json.JSONDecodeError as e:
                yield n, None, f'invalid JSON ({e.msg})'


def write_jsonl(path, rows):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    n = 0
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            n += 1
    return n


def get_field(row, path, default=None):
    """row['a']['b'][0] from 'a.b.0'. An exact key match wins over a dotted path."""
    if not path:
        return default
    if isinstance(row, dict) and path in row:
        return row[path]
    cur = row
    for part in path.split('.'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return default
    return cur


class _Missing(dict):
    def __missing__(self, key):
        return ''


def render(template_or_field, row):
    """A field name ('question') or a template ('Q: {question}\\nProduct: {product.name}')."""
    if template_or_field is None:
        return None
    s = str(template_or_field)
    if '{' not in s:
        v = get_field(row, s)
        return None if v is None else str(v)

    def sub(m):
        v = get_field(row, m.group(1))
        return '' if v is None else str(v)
    return re.sub(r'\{([^{}]+)\}', sub, s)


def clean_text(s):
    if s is None:
        return ''
    s = str(s).replace('\r\n', '\n').replace('\r', '\n').replace(' ', ' ')
    s = re.sub(r'[ \t]+\n', '\n', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()


def short(s, n=280):
    s = str(s).replace('\n', ' ↵ ')
    return s if len(s) <= n else s[:n] + ' …'


def matches(row, where):
    """where: {field: value | [values]}. A value starting with '!' negates."""
    for field, want in (where or {}).items():
        have = get_field(row, field)
        have = '' if have is None else str(have).lower()
        wants = want if isinstance(want, list) else [want]
        neg = [str(w)[1:].lower() for w in wants if str(w).startswith('!')]
        pos = [str(w).lower() for w in wants if not str(w).startswith('!')]
        if neg and have in neg:
            return False
        if pos and have not in pos:
            return False
    return True


def parse_kv(items):
    """['a=b', 'c=1'] or 'a=b,c=d' -> dict. Values are parsed as YAML (numbers, lists, bools)."""
    import yaml
    out = {}
    if not items:
        return out
    if isinstance(items, str):
        items = [items]
    for item in items:
        for part in _split_commas(item):
            if not part.strip():
                continue
            k, eq, v = part.partition('=')
            if not eq:
                die(f'expected key=value, got "{part}"')
            try:
                out[k.strip()] = yaml.safe_load(v) if v.strip() else ''
            except yaml.YAMLError:
                out[k.strip()] = v
    return out


def _split_commas(s):
    """Split on commas that are not inside {...} or [...], so templates survive."""
    parts, depth, cur = [], 0, ''
    for ch in s:
        if ch in '{[':
            depth += 1
        elif ch in '}]':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur)
            cur = ''
        else:
            cur += ch
    parts.append(cur)
    return parts


def approx_tokens(text):
    return max(1, len(text) // 4) if text else 0
