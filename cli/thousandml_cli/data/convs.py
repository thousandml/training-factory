"""Turning conversation exports into chat training rows.

Every builder yields (messages, meta) where messages is a list of
{"role": "user"|"assistant"|"system", "content": str} in time order, before cleanup.
finalize() then applies the same cleanup to all of them.
"""
import email
import email.policy
import json
import mailbox
import os
import re
from collections import OrderedDict, defaultdict
from email.utils import getaddresses, parsedate_to_datetime

from .common import clean_text, get_field, matches, say
from .docs import html_to_text


# ---------------------------------------------------------------- shared cleanup

def map_role(value, role_map, default_role='user'):
    """role_map keys are matched case-insensitively; values are user, assistant, system or drop."""
    v = '' if value is None else str(value).strip().lower()
    for k, r in (role_map or {}).items():
        if str(k).lower() == v:
            return r
    return default_role


def finalize(messages, opts, stats):
    """Clean one conversation. Returns {"messages": [...]} or None (reason counted in stats)."""
    msgs = []
    for m in messages:
        role = m.get('role')
        text = clean_text(m.get('content'))
        if role in (None, 'drop') or not text:
            continue
        if role not in ('user', 'assistant', 'system'):
            role = 'user'
        if msgs and msgs[-1]['role'] == role:               # merge consecutive turns by the same side
            msgs[-1]['content'] += '\n\n' + text
        else:
            msgs.append({'role': role, 'content': text})
    msgs = [m for m in msgs if m['role'] != 'system']       # only the recipe's system prompt is kept
    if not opts.get('keep_leading_assistant', False):
        while msgs and msgs[0]['role'] == 'assistant':
            msgs.pop(0)
    while msgs and msgs[-1]['role'] != 'assistant':          # training rows end on an answer
        msgs.pop()
    max_messages = opts.get('max_messages')
    if max_messages and len(msgs) > max_messages:
        msgs = msgs[:max_messages]
        while msgs and msgs[-1]['role'] != 'assistant':
            msgs.pop()
    n_user = sum(m['role'] == 'user' for m in msgs)
    n_asst = sum(m['role'] == 'assistant' for m in msgs)
    if n_user == 0 or n_asst == 0:
        stats['dropped: no user+assistant exchange'] += 1
        return None
    if n_asst < opts.get('min_assistant_turns', 1):
        stats['dropped: too few assistant turns'] += 1
        return None
    min_chars = opts.get('min_answer_chars', 0)
    if min_chars and max(len(m['content']) for m in msgs if m['role'] == 'assistant') < min_chars:
        stats['dropped: answers too short'] += 1
        return None
    if opts.get('system'):
        msgs.insert(0, {'role': 'system', 'content': str(opts['system'])})
    stats['conversations'] += 1
    return {'messages': msgs}


def _order_key(v):
    try:
        return (0, float(v))
    except (TypeError, ValueError):
        return (1, str(v or ''))


# ---------------------------------------------------------------- tables of messages

def threaded_rows(rows, p, stats):
    """One row per message: a thread id, a time/order column, an author/role column, a text column.
    Covers most help-desk CSV exports and chat logs stored in a database."""
    thread_f, text_f = p.get('thread', 'thread_id'), p.get('text', 'body')
    role_f, order_f = p.get('role', 'author_type'), p.get('order')
    groups = OrderedDict()
    for r in rows:
        if not matches(r, p.get('where')):
            stats['rows skipped by where'] += 1
            continue
        groups.setdefault(str(get_field(r, thread_f)), []).append(r)
    for tid, rs in groups.items():
        if order_f:
            rs.sort(key=lambda r: _order_key(get_field(r, order_f)))
        msgs = [{'role': map_role(get_field(r, role_f), p.get('role_map'), p.get('default_role', 'user')),
                 'content': get_field(r, text_f)} for r in rs]
        yield msgs, {'thread': tid}


def nested_threads(rows, p, stats):
    """One row per conversation with a list of messages inside: ShareGPT, OpenAI-style logs,
    Intercom conversation_parts and most chat-widget JSON exports."""
    list_f = p.get('messages', 'messages')
    role_f, text_f = p.get('role', 'role'), p.get('text', 'content')
    for r in rows:
        if not matches(r, p.get('where')):
            stats['rows skipped by where'] += 1
            continue
        items = get_field(r, list_f) or []
        msgs = []
        first = p.get('first_message')                      # e.g. Intercom's source.body
        if first and get_field(r, first):
            msgs.append({'role': map_role(get_field(r, p.get('first_role', '')) or p.get('first_role_value', 'user'),
                                          p.get('role_map'), 'user'),
                         'content': _maybe_html(get_field(r, first))})
        for m in items:
            if not isinstance(m, dict):
                continue
            if p.get('skip_where') and matches(m, p['skip_where']):
                continue
            msgs.append({'role': map_role(get_field(m, role_f), p.get('role_map'), p.get('default_role', 'user')),
                         'content': _maybe_html(get_field(m, text_f))})
        yield msgs, {}


def _maybe_html(s):
    s = '' if s is None else str(s)
    return html_to_text(s) if re.search(r'<(p|br|div|span|a)\b', s, re.I) else s


def zendesk(rows, p, stats):
    """Zendesk ticket export (JSON/JSONL with a comments list). The requester is the user;
    other authors are agents. Private (internal) notes are skipped."""
    where = p.get('where', {'status': ['solved', 'closed']})
    for t in rows:
        if not matches(t, where):
            stats['tickets skipped by where'] += 1
            continue
        req = get_field(t, 'requester_id')
        msgs = []
        for c in get_field(t, 'comments') or []:
            if c.get('public') is False:
                continue
            role = 'user' if c.get('author_id') == req else 'assistant'
            msgs.append({'role': role, 'content': c.get('plain_body') or _maybe_html(c.get('html_body')) or c.get('body')})
        if not msgs and get_field(t, 'description'):
            msgs.append({'role': 'user', 'content': get_field(t, 'description')})
        yield msgs, {'thread': str(get_field(t, 'id'))}


# ---------------------------------------------------------------- Slack export

def slack(folder, p, stats):
    """Slack workspace export folder (users.json, channels.json, one folder per channel with
    a JSON file per day). Messages from assistant_users are the assistant; everyone else is
    the user. Each thread becomes one conversation."""
    agents = {str(a).lower() for a in p.get('assistant_users', [])}
    if not agents:
        say('warning: slack recipe without assistant_users: every message maps to "user" and '
            'nothing will be kept. Pass --set assistant_users=[U123,jane]')
    names = {}
    users_file = os.path.join(folder, 'users.json')
    if os.path.exists(users_file):
        with open(users_file, encoding='utf-8') as f:
            for u in json.load(f):
                names[u['id']] = u.get('name') or u.get('real_name') or u['id']
    channels = p.get('channels')
    for ch in sorted(os.listdir(folder)):
        cdir = os.path.join(folder, ch)
        if not os.path.isdir(cdir) or (channels and ch not in channels):
            continue
        threads = OrderedDict()
        for day in sorted(os.listdir(cdir)):
            if not day.endswith('.json'):
                continue
            with open(os.path.join(cdir, day), encoding='utf-8') as f:
                for m in json.load(f):
                    if m.get('subtype') and m['subtype'] not in ('thread_broadcast',):
                        continue
                    if m.get('bot_id') and not p.get('include_bots'):
                        continue
                    threads.setdefault(m.get('thread_ts') or m.get('ts'), []).append(m)
        for ts, ms in threads.items():
            ms.sort(key=lambda m: float(m.get('ts', 0)))
            msgs = []
            for m in ms:
                uid = m.get('user', '')
                who = {uid.lower(), names.get(uid, '').lower()}
                text = re.sub(r'<@(\w+)>', lambda x: '@' + names.get(x.group(1), x.group(1)), m.get('text', ''))
                text = re.sub(r'<(https?://[^|>]+)\|([^>]+)>', r'\2 (\1)', text)
                msgs.append({'role': 'assistant' if who & agents else 'user', 'content': text})
            yield msgs, {'thread': f'{ch}/{ts}'}


# ---------------------------------------------------------------- email

QUOTE_START = re.compile(r'^(On .{4,200} wrote:|-{2,} ?Original Message ?-{2,}|From: .+|_{5,})\s*$', re.M | re.I)


def _body(msg):
    if msg.is_multipart():
        part = msg.get_body(preferencelist=('plain', 'html'))
        if part is None:
            return ''
        msg = part
    try:
        content = msg.get_content()
    except (KeyError, LookupError):
        content = msg.get_payload(decode=True)
        content = content.decode('utf-8', 'replace') if isinstance(content, bytes) else str(content or '')
    if msg.get_content_type() == 'text/html':
        content = html_to_text(content)
    return content


def strip_reply(text):
    """Drop quoted history and signatures so each email contributes only its new text."""
    m = QUOTE_START.search(text)
    if m:
        text = text[: m.start()]
    lines = [ln for ln in text.split('\n') if not ln.lstrip().startswith('>')]
    out = []
    for ln in lines:
        if ln.strip() in ('--', '-- '):
            break
        out.append(ln)
    return '\n'.join(out)


def _norm_subject(s):
    return re.sub(r'^((re|fw|fwd|aw|sv)\s*:\s*)+', '', (s or '').strip(), flags=re.I).lower()


def emails(paths, p, stats):
    """mbox files and .eml files. Senders in assistant_addresses (full addresses or @domain)
    are the assistant. Threads are rebuilt from References/In-Reply-To, then subject."""
    agents = [str(a).lower() for a in p.get('assistant_addresses', [])]
    if not agents:
        say('warning: email recipe without assistant_addresses: pass --set assistant_addresses=[@acme.com]')
    msgs = []
    for path in paths:
        if path.lower().endswith('.eml'):
            with open(path, 'rb') as f:
                msgs.append(email.message_from_binary_file(f, policy=email.policy.default))
        else:
            for m in mailbox.mbox(path, factory=lambda f: email.message_from_binary_file(f, policy=email.policy.default)):
                msgs.append(m)
    root_of, by_subject = {}, {}
    threads = defaultdict(list)
    for m in msgs:
        mid = (m.get('Message-ID') or '').strip()
        refs = re.findall(r'<[^>]+>', (m.get('References') or '') + ' ' + (m.get('In-Reply-To') or ''))
        root = next((root_of[r] for r in refs if r in root_of), refs[0] if refs else None)
        subj = _norm_subject(m.get('Subject'))
        if root is None:
            root = by_subject.get(subj) or mid or subj
        by_subject.setdefault(subj, root)
        if mid:
            root_of[mid] = root
        try:
            when = parsedate_to_datetime(m.get('Date')).timestamp()
        except (TypeError, ValueError):
            when = 0
        sender = ', '.join(a for _, a in getaddresses([m.get('From', '')])).lower()
        is_agent = any(sender.endswith(a) if a.startswith('@') else a in sender for a in agents)
        threads[root].append((when, 'assistant' if is_agent else 'user', strip_reply(_body(m))))
    for root, items in threads.items():
        items.sort(key=lambda x: x[0])
        yield [{'role': r, 'content': t} for _, r, t in items], {'thread': root}


# ---------------------------------------------------------------- WhatsApp

WA_LINE = [
    re.compile(r'^\[?(\d{1,4}[./-]\d{1,2}[./-]\d{1,4}),? (\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap]\.?[Mm]\.?)?)\]? (?:- )?([^:]{1,60}): (.*)$'),
]
WA_SKIP = ('<media omitted>', 'image omitted', 'this message was deleted', 'messages and calls are end-to-end encrypted')


def whatsapp(paths, p, stats):
    """WhatsApp 'Export chat' text files. Senders in assistant_names are the assistant.
    A gap longer than session_gap_hours starts a new conversation."""
    from datetime import datetime
    agents = {str(a).lower() for a in p.get('assistant_names', [])}
    gap = float(p.get('session_gap_hours', 6)) * 3600
    for path in paths:
        entries = []
        with open(path, encoding='utf-8-sig') as f:
            for line in f:
                line = line.rstrip('\n').replace('‎', '')
                m = next((rx.match(line) for rx in WA_LINE if rx.match(line)), None)
                if m:
                    date, time, who, text = m.groups()
                    entries.append([_wa_time(date, time, datetime), who.strip(), text])
                elif entries:
                    entries[-1][2] += '\n' + line
        session, last = [], None
        for when, who, text in entries:
            if any(s in text.lower() for s in WA_SKIP):
                continue
            if last is not None and when is not None and when - last > gap and session:
                yield session, {'thread': os.path.basename(path)}
                session = []
            last = when if when is not None else last
            session.append({'role': 'assistant' if who.lower() in agents else 'user', 'content': text})
        if session:
            yield session, {'thread': os.path.basename(path)}


def _wa_time(date, time, datetime):
    t = time.replace('.', '').upper().replace(' ', ' ')
    for df in ('%m/%d/%y', '%d/%m/%y', '%m/%d/%Y', '%d/%m/%Y', '%d.%m.%y', '%d.%m.%Y', '%Y-%m-%d'):
        for tf in ('%I:%M %p', '%I:%M:%S %p', '%H:%M', '%H:%M:%S', '%I:%M%p'):
            try:
                return datetime.strptime(f'{date} {t}', f'{df} {tf}').timestamp()
            except ValueError:
                continue
    return None


def looks_like_whatsapp(path):
    try:
        with open(path, encoding='utf-8-sig') as f:
            head = [next(f, '') for _ in range(20)]
    except (OSError, UnicodeDecodeError):
        return False
    return sum(bool(WA_LINE[0].match(ln.replace('‎', '').rstrip('\n'))) for ln in head) >= 3


# ---------------------------------------------------------------- transcripts

SPEAKER = re.compile(r'^\s*(?:\[[^\]]*\]\s*)?([A-Za-z][\w .\'-]{0,40}?)\s*:\s+(.*)$')
TIMING = re.compile(r'^\s*\d{1,2}:\d{2}(:\d{2})?[.,]\d{3}\s*-->')


def transcripts(paths, p, stats):
    """Call or meeting transcripts: .vtt (<v Speaker> or "Speaker:"), .srt or .txt with
    "Speaker: text" lines. role_map maps speaker names/labels; default_role covers the rest."""
    for path in paths:
        turns = []
        with open(path, encoding='utf-8-sig') as f:
            lines = f.read().split('\n')
        for ln in lines:
            s = ln.strip()
            if not s or s == 'WEBVTT' or s.isdigit() or TIMING.match(s) or s.startswith(('NOTE', 'Kind:', 'Language:')):
                continue
            v = re.match(r'^<v(?:\.[\w.]+)?\s+([^>]+)>(.*?)(?:</v>)?$', s)
            if v:
                who, text = v.group(1), v.group(2)
            else:
                m = SPEAKER.match(s)
                if m:
                    who, text = m.group(1), m.group(2)
                elif turns:
                    turns[-1][1] += ' ' + s
                    continue
                else:
                    who, text = '', s
            text = re.sub(r'<[^>]+>', '', text)
            turns.append([who, text])
        yield ([{'role': map_role(w, p.get('role_map'), p.get('default_role', 'user')), 'content': t}
                for w, t in turns], {'thread': os.path.basename(path)})


def looks_like_transcript(path):
    try:
        with open(path, encoding='utf-8-sig') as f:
            head = [next(f, '') for _ in range(30)]
    except (OSError, UnicodeDecodeError):
        return False
    speakers = [SPEAKER.match(ln) for ln in head if ln.strip()]
    names = {m.group(1).strip().lower() for m in speakers if m}
    return sum(1 for m in speakers if m) >= 4 and 1 < len(names) <= 6
