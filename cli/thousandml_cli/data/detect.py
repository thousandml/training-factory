"""Guessing what a source is and which recipe and fields fit it (used by `data inspect`)."""
import os
import re
from collections import Counter

from . import convs, sources
from .common import get_field, short

THREAD = ['ticket_id', 'conversation_id', 'thread_id', 'chat_id', 'session_id', 'case_id', 'ticket',
          'conversation', 'thread', 'session']
ROLE = ['author_type', 'sender_type', 'role', 'user_type', 'speaker', 'from', 'sender', 'author',
        'direction', 'side', 'source']
TEXT = ['body', 'message', 'text', 'content', 'comment', 'plain_body', 'msg', 'utterance', 'value']
ORDER = ['created_at', 'timestamp', 'sent_at', 'time', 'date', 'datetime', 'ts', 'seq', 'position', 'order', 'index']
PROMPT = ['question', 'prompt', 'input', 'query', 'instruction', 'q', 'request', 'customer_message', 'user', 'title']
RESPONSE = ['answer', 'response', 'output', 'completion', 'a', 'reply', 'assistant', 'agent_response',
            'resolution', 'solution']
LABEL = ['label', 'category', 'class', 'intent', 'tag', 'sentiment', 'topic', 'labels', 'target']
CLASS_TEXT = ['text', 'message', 'body', 'content', 'description', 'utterance', 'sentence', 'review', 'subject']

USER_WORDS = {'customer', 'user', 'end-user', 'end_user', 'enduser', 'requester', 'contact', 'client', 'caller',
              'visitor', 'lead', 'human', 'inbound', 'patient', 'guest'}
AGENT_WORDS = {'agent', 'admin', 'staff', 'support', 'assistant', 'rep', 'representative', 'operator',
               'outbound', 'gpt', 'team', 'advisor', 'employee', 'doctor', 'host'}
DROP_WORDS = {'bot', 'system', 'note', 'internal', 'automation', 'event'}


def _pick(cols, wanted):
    low = {c.lower().strip(): c for c in cols}
    for w in wanted:
        if w in low:
            return low[w]
    for w in wanted:                                   # partial: "customer_question" for "question"
        for lc, c in low.items():
            if re.search(rf'(^|_|\b){re.escape(w)}($|_|\b)', lc):
                return c
    return None


def _role_guess(v):
    s = str(v).strip().lower()
    if s in USER_WORDS:
        return 'user'
    if s in AGENT_WORDS:
        return 'assistant'
    if s in DROP_WORDS:
        return 'drop'
    return None


def describe_columns(rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = []
    for c in cols:
        vals = [r.get(c) for r in rows]
        filled = [v for v in vals if v not in (None, '', [], {})]
        kind = type(filled[0]).__name__ if filled else 'empty'
        avg = sum(len(str(v)) for v in filled) / max(1, len(filled))
        out.append({'column': c, 'type': kind, 'filled': f'{100 * len(filled) // max(1, len(vals))}%',
                    'avg_chars': int(avg), 'distinct': len({str(v) for v in filled}),
                    'example': short(filled[0], 80) if filled else ''})
    return out


def detect(src):
    """Returns {"source_kind", "recipe", "params", "notes", "columns"?}."""
    if os.path.isdir(src) and os.path.exists(os.path.join(src, 'users.json')) and \
            os.path.exists(os.path.join(src, 'channels.json')):
        return {'source_kind': 'Slack export', 'recipe': 'slack', 'params': {},
                'notes': ['Set assistant_users to your support team, e.g. --set assistant_users=[U02ABC,jane]']}
    kinds = sources.manifest(src)
    counts = {k: len(v) for k, v in kinds.items()}
    if not counts:
        return {'source_kind': 'empty', 'recipe': None, 'params': {}, 'notes': ['no files found']}
    main = max(counts, key=counts.get)
    if 'image' in counts and counts['image'] >= max(counts.get('table', 0), 1) * 2:
        main = 'image'
    notes = ['files: ' + ', '.join(f'{v} {k}' for k, v in sorted(counts.items(), key=lambda x: -x[1]))]
    if main == 'image':
        caps = sum(os.path.exists(os.path.splitext(f)[0] + '.txt') for f in kinds['image'])
        n = len(kinds['image'])
        notes.append(f'{caps} of {n} images have a .txt caption')
        if caps < n:
            notes.append('For the rest: --set caption="a photo of sks dog", or auto-caption with --endpoint')
        return {'source_kind': 'images', 'recipe': 'image-folder', 'params': {}, 'notes': notes}
    if main == 'email':
        senders = Counter()
        import mailbox
        for path in kinds['email'][:20]:
            try:
                msgs = mailbox.mbox(path) if path.lower().endswith('.mbox') else [__import__('email').message_from_file(open(path, errors='replace'))]
                for i, m in enumerate(msgs):
                    if i > 500:
                        break
                    dom = re.findall(r'@([\w.-]+)', str(m.get('From', '')))
                    if dom:
                        senders['@' + dom[0].lower()] += 1
            except Exception:                           # noqa: BLE001
                continue
        notes.append('top sender domains: ' + ', '.join(f'{d} ({n})' for d, n in senders.most_common(5)))
        notes.append('Set your team: --set assistant_addresses=[@yourcompany.com]')
        return {'source_kind': 'email', 'recipe': 'email-threads', 'params': {}, 'notes': notes}
    if main in ('transcript', 'text'):
        txts = kinds.get('text', []) + kinds.get('transcript', [])
        if any(convs.looks_like_whatsapp(f) for f in kinds.get('text', [])[:5]):
            names = Counter()
            for f in kinds['text'][:5]:
                with open(f, encoding='utf-8-sig', errors='replace') as fh:
                    for line in fh:
                        m = convs.WA_LINE[0].match(line.replace('‎', '').rstrip('\n'))
                        if m:
                            names[m.group(3).strip()] += 1
            notes.append('senders: ' + ', '.join(f'{n} ({c})' for n, c in names.most_common(6)))
            notes.append('Set your team: --set assistant_names=["Acme Support"]')
            return {'source_kind': 'WhatsApp export', 'recipe': 'whatsapp', 'params': {}, 'notes': notes}
        if kinds.get('transcript') or any(convs.looks_like_transcript(f) for f in txts[:5]):
            speakers = Counter()
            for f in txts[:20]:
                with open(f, encoding='utf-8-sig', errors='replace') as fh:
                    for line in fh:
                        v = re.match(r'^\s*<v(?:\.[\w.]+)?\s+([^>]+)>', line) or convs.SPEAKER.match(line)
                        if v:
                            speakers[v.group(1).strip()] += 1
            guess = {s: _role_guess(s) for s, _ in speakers.most_common(8)}
            notes.append('speakers: ' + ', '.join(f'{s} ({c})' for s, c in speakers.most_common(8)))
            params = {}
            if any(g for g in guess.values()):
                params['role_map'] = {s: g for s, g in guess.items() if g}
            else:
                notes.append('Map speakers to roles: --set role_map={"Jane Doe": assistant, "Caller": user}')
            return {'source_kind': 'transcripts', 'recipe': 'call-transcripts', 'params': params, 'notes': notes}
        main = 'document'
    if main == 'document':
        notes.append('docs-to-text makes plain text for continued training. For chat examples, use '
                     'docs-to-qa with --endpoint (a model you run writes Q&A pairs).')
        return {'source_kind': 'documents', 'recipe': 'docs-to-text', 'params': {}, 'notes': notes}
    if main == 'table':
        return _detect_table(kinds['table'], notes)
    return {'source_kind': main, 'recipe': None, 'params': {}, 'notes': notes + ['unrecognized files']}


def _detect_table(files, notes):
    rows = sources.read_table(files[0], limit=300)
    base = {'source_kind': f'table ({os.path.basename(files[0])}{" +%d more" % (len(files) - 1) if len(files) > 1 else ""})',
            'columns': describe_columns(rows), 'notes': notes, 'rows_sampled': rows}
    if not rows:
        return {**base, 'recipe': None, 'params': {}, 'notes': notes + ['the table is empty']}
    r0 = rows[0]
    if isinstance(r0.get('messages'), list) and r0['messages'] and isinstance(r0['messages'][0], dict) \
            and 'role' in r0['messages'][0]:
        return {**base, 'recipe': None, 'params': {}, 'ready': True,
                'notes': notes + ['already in training format ({"messages": [...]}). Run: thousandml data check FILE']}
    if set(r0) == {'text'}:
        return {**base, 'recipe': None, 'params': {}, 'ready': True,
                'notes': notes + ['already in training format ({"text": ...}). Run: thousandml data check FILE']}
    if isinstance(r0.get('conversations'), list):
        return {**base, 'recipe': 'sharegpt', 'params': {}}
    if get_field(r0, 'conversation_parts.conversation_parts') is not None:
        return {**base, 'recipe': 'intercom', 'params': {}}
    if isinstance(r0.get('comments'), list) and 'requester_id' in r0:
        return {**base, 'recipe': 'zendesk', 'params': {}}
    for k, v in r0.items():                               # a list of message dicts inside each row
        if isinstance(v, list) and v and isinstance(v[0], dict):
            inner = list(v[0])
            role, text = _pick(inner, ROLE), _pick(inner, TEXT)
            if role and text:
                values = Counter(str(m.get(role)) for r in rows for m in (r.get(k) or []) if isinstance(m, dict))
                return {**base, 'recipe': 'chat-logs',
                        'params': {'messages': k, 'role': role, 'text': text,
                                   **_role_map(values, base['notes'])}}
    cols = list(dict.fromkeys(c for r in rows for c in r))
    thread, role, text = _pick(cols, THREAD), _pick(cols, ROLE), _pick(cols, TEXT)
    if thread and role and text:
        distinct = len({str(r.get(thread)) for r in rows})
        if distinct < len(rows) * 0.8:
            values = Counter(str(r.get(role)) for r in rows)
            params = {'thread': thread, 'role': role, 'text': text, **_role_map(values, base['notes'])}
            order = _pick(cols, ORDER)
            if order:
                params['order'] = order
            return {**base, 'recipe': 'support-tickets', 'params': params}
    prompt, response = _pick(cols, PROMPT), _pick(cols, RESPONSE)
    if prompt and response and prompt != response:
        return {**base, 'recipe': 'qa-pairs', 'params': {'prompt': prompt, 'response': response}}
    label, ctext = _pick(cols, LABEL), _pick(cols, CLASS_TEXT)
    if label and ctext and label != ctext:
        distinct = len({str(r.get(label)) for r in rows})
        if distinct <= max(50, len(rows) // 5):
            return {**base, 'recipe': 'classification', 'params': {'text': ctext, 'label': label}}
    longest = max((c for c in base['columns']), key=lambda c: c['avg_chars'])
    if longest['avg_chars'] > 400:
        return {**base, 'recipe': 'text', 'params': {'text': longest['column']},
                'notes': notes + ['only one long text column found; using it for continued training. '
                                  'If these are conversations or Q&A, pass --map']}
    return {**base, 'recipe': None, 'params': {},
            'notes': notes + ['could not tell which columns to use. Pass --recipe and --map, '
                              'or add --endpoint to let a model you run suggest a mapping']}


def _role_map(values, notes):
    rm, unknown = {}, []
    for v, _ in values.most_common(20):
        g = _role_guess(v)
        if g:
            rm[v] = g
        else:
            unknown.append(v)
    if unknown:
        notes.append('author values not recognized (mapped to user unless you set role_map): ' + ', '.join(unknown[:8]))
    return {'role_map': rm} if rm else {}
