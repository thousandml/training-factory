"""Tests for `thousandml data`. Run from cli/:  python -m pytest tests/test_data.py -q
Every source format is built from small fake files, so no real customer data is needed."""
import csv
import http.server
import json
import os
import socketserver
import threading
import zipfile

import pytest

from thousandml_cli.main import main


def run(*args):
    return main(['data', *map(str, args), *(['--yes'] if args[0] in ('convert', 'synth') else [])])


def rows(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def write_csv(path, header, data):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)


# ---------------------------------------------------------------- tables

def test_qa_pairs_detected_and_converted(tmp_path, capsys):
    src = tmp_path / 'faq.csv'
    write_csv(src, ['Question', 'Answer', 'status'], [
        ['How do I reset my password?', 'Go to Settings > Security and click Reset.', 'ok'],
        ['Can I export my data?', 'Yes, from Settings > Export as CSV.', 'ok'],
        ['', 'orphan answer', 'ok']])
    assert run('inspect', src) == 0
    assert 'qa-pairs' in capsys.readouterr().out
    out = tmp_path / 'train.jsonl'
    assert run('convert', src, '--out', out, '--system', 'You are Acme support.') == 0
    r = rows(out)
    assert len(r) == 2
    assert r[0]['messages'][0] == {'role': 'system', 'content': 'You are Acme support.'}
    assert r[0]['messages'][-1]['role'] == 'assistant'
    assert (tmp_path / 'train.mapping.yaml').exists()
    # the saved mapping reproduces the same output
    out2 = tmp_path / 'again.jsonl'
    assert run('convert', src, '--mapping', tmp_path / 'train.mapping.yaml', '--out', out2) == 0
    assert rows(out2) == r


def test_template_mapping_and_completion(tmp_path):
    src = tmp_path / 'tickets.jsonl'
    src.write_text('\n'.join(json.dumps(x) for x in [
        {'subject': 'Refund', 'body': 'I was charged twice', 'resolution': 'Refunded the duplicate charge.'},
        {'subject': 'Login', 'body': 'Cannot log in', 'resolution': 'Reset the 2FA device.'}]))
    out = tmp_path / 'c.jsonl'
    assert run('convert', src, '--recipe', 'qa-pairs', '--map', 'prompt={subject}: {body},response=resolution',
               '--to', 'completion', '--out', out) == 0
    assert rows(out)[0] == {'text': 'Refund: I was charged twice\n\nRefunded the duplicate charge.'}


def test_classification(tmp_path):
    src = tmp_path / 'intents.csv'
    write_csv(src, ['utterance', 'intent'], [['where is my order', 'shipping'], ['cancel my plan', 'billing'],
                                             ['package is late', 'shipping']])
    out = tmp_path / 'cls.jsonl'
    assert run('convert', src, '--out', out) == 0
    r = rows(out)
    assert 'billing, shipping' in r[0]['messages'][0]['content']
    assert r[0]['messages'][1]['content'] == 'shipping'


def test_support_tickets_one_row_per_message(tmp_path):
    src = tmp_path / 'messages.csv'
    write_csv(src, ['ticket_id', 'created_at', 'author_type', 'body', 'status'], [
        ['T1', '2026-01-01T10:02', 'agent', 'Hi! I refunded it.', 'solved'],
        ['T1', '2026-01-01T10:00', 'customer', 'I was charged twice', 'solved'],
        ['T1', '2026-01-01T10:01', 'customer', 'order 123', 'solved'],
        ['T1', '2026-01-01T10:03', 'bot', 'Rate us!', 'solved'],
        ['T2', '2026-01-02T09:00', 'customer', 'hello?', 'open'],
        ['T3', '2026-01-03T09:00', 'customer', 'Do you ship to Canada?', 'solved'],
        ['T3', '2026-01-03T09:05', 'agent', 'Yes, in 5-7 days.', 'solved']])
    out = tmp_path / 'tickets.jsonl'
    assert run('convert', src, '--set', 'where={status: solved}', '--out', out) == 0
    r = rows(out)
    assert len(r) == 2
    assert r[0]['messages'] == [{'role': 'user', 'content': 'I was charged twice\n\norder 123'},
                                {'role': 'assistant', 'content': 'Hi! I refunded it.'}]


def test_zendesk_sharegpt_intercom(tmp_path):
    z = tmp_path / 'zd'
    z.mkdir()
    (z / 'tickets.json').write_text(json.dumps({'tickets': [
        {'id': 1, 'status': 'solved', 'requester_id': 9, 'comments': [
            {'author_id': 9, 'public': True, 'plain_body': 'My invoice is wrong'},
            {'author_id': 5, 'public': False, 'plain_body': 'internal: check billing'},
            {'author_id': 5, 'public': True, 'plain_body': 'Fixed, new invoice sent.'}]}]}))
    out = tmp_path / 'zd.jsonl'
    assert run('convert', z, '--out', out) == 0
    assert [m['content'] for m in rows(out)[0]['messages']] == ['My invoice is wrong', 'Fixed, new invoice sent.']

    s = tmp_path / 'sg.jsonl'
    s.write_text(json.dumps({'conversations': [{'from': 'human', 'value': 'hi'}, {'from': 'gpt', 'value': 'hello'}]}))
    out = tmp_path / 'sg_out.jsonl'
    assert run('convert', s, '--out', out) == 0
    assert rows(out)[0]['messages'][1] == {'role': 'assistant', 'content': 'hello'}

    ic = tmp_path / 'ic.json'
    ic.write_text(json.dumps([{'id': 'c1', 'source': {'body': '<p>Can I upgrade?</p>', 'author': {'type': 'user'}},
                               'conversation_parts': {'conversation_parts': [
                                   {'part_type': 'note', 'author': {'type': 'admin'}, 'body': 'vip'},
                                   {'part_type': 'comment', 'author': {'type': 'admin'}, 'body': '<p>Yes, from Billing.</p>'}]}}]))
    out = tmp_path / 'ic_out.jsonl'
    assert run('convert', ic, '--out', out) == 0
    assert rows(out)[0]['messages'] == [{'role': 'user', 'content': 'Can I upgrade?'},
                                        {'role': 'assistant', 'content': 'Yes, from Billing.'}]


# ---------------------------------------------------------------- other conversation sources

def test_slack_export(tmp_path):
    root = tmp_path / 'slack'
    (root / 'help').mkdir(parents=True)
    (root / 'users.json').write_text(json.dumps([{'id': 'U1', 'name': 'jane'}, {'id': 'U2', 'name': 'bob'}]))
    (root / 'channels.json').write_text('[]')
    (root / 'help' / '2026-01-01.json').write_text(json.dumps([
        {'user': 'U2', 'text': 'VPN is down for <@U1>?', 'ts': '1.0'},
        {'user': 'U1', 'text': 'Restart the client', 'ts': '2.0', 'thread_ts': '1.0'},
        {'subtype': 'channel_join', 'user': 'U2', 'text': 'joined', 'ts': '3.0'}]))
    out = tmp_path / 'slack.jsonl'
    assert run('convert', root, '--set', 'assistant_users=[jane]', '--out', out) == 0
    assert rows(out)[0]['messages'] == [{'role': 'user', 'content': 'VPN is down for @jane?'},
                                        {'role': 'assistant', 'content': 'Restart the client'}]


def test_email_threads(tmp_path):
    box = tmp_path / 'mail.mbox'
    box.write_text(
        'From a@customer.com Mon Jan 05 10:00:00 2026\n'
        'From: Ann <ann@customer.com>\nTo: help@acme.com\nSubject: Broken link\n'
        'Message-ID: <m1@customer.com>\nDate: Mon, 05 Jan 2026 10:00:00 +0000\n\n'
        'The download link is broken.\n\n'
        'From b@acme.com Mon Jan 05 11:00:00 2026\n'
        'From: Acme Help <help@acme.com>\nTo: ann@customer.com\nSubject: Re: Broken link\n'
        'Message-ID: <m2@acme.com>\nIn-Reply-To: <m1@customer.com>\nReferences: <m1@customer.com>\n'
        'Date: Mon, 05 Jan 2026 11:00:00 +0000\n\n'
        'Here is a new link: https://acme.com/dl\n\n-- \nAcme Help\n\n'
        'On Mon, Jan 5, 2026 at 10:00 Ann wrote:\n> The download link is broken.\n')
    out = tmp_path / 'mail.jsonl'
    assert run('convert', box, '--set', 'assistant_addresses=["@acme.com"]', '--out', out) == 0
    m = rows(out)[0]['messages']
    assert m[0] == {'role': 'user', 'content': 'The download link is broken.'}
    assert m[1] == {'role': 'assistant', 'content': 'Here is a new link: https://acme.com/dl'}


def test_whatsapp(tmp_path):
    chat = tmp_path / 'chat.txt'
    chat.write_text('1/5/26, 10:00 AM - Sam: Hi, is the store open today?\n'
                    '1/5/26, 10:01 AM - Sam: <Media omitted>\n'
                    '1/5/26, 10:02 AM - Acme Support: Yes, until 8pm.\n'
                    'See you!\n'
                    '1/7/26, 9:00 AM - Sam: Do you deliver?\n'
                    '1/7/26, 9:05 AM - Acme Support: Yes, within 10 km.\n')
    assert run('inspect', chat) == 0
    out = tmp_path / 'wa.jsonl'
    assert run('convert', chat, '--set', 'assistant_names=["Acme Support"]', '--out', out) == 0
    r = rows(out)
    assert len(r) == 2                                   # two sessions (gap > 6 h)
    assert r[0]['messages'][1]['content'] == 'Yes, until 8pm.\nSee you!'


def test_transcripts(tmp_path):
    (tmp_path / 'calls').mkdir()
    (tmp_path / 'calls' / 'c1.vtt').write_text(
        'WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n<v Customer>My router keeps rebooting.</v>\n\n'
        '00:00:04.000 --> 00:00:06.000\n<v Agent>Let us update the firmware.</v>\n')
    (tmp_path / 'calls' / 'c2.txt').write_text('Customer: Hello\nAgent: Hi, how can I help?\n'
                                               'Customer: Billing question\nAgent: Sure.\n')
    out = tmp_path / 'calls.jsonl'
    assert run('convert', tmp_path / 'calls', '--recipe', 'call-transcripts', '--out', out) == 0
    r = rows(out)
    assert r[0]['messages'] == [{'role': 'user', 'content': 'My router keeps rebooting.'},
                                {'role': 'assistant', 'content': 'Let us update the firmware.'}]
    assert len(r[1]['messages']) == 4


# ---------------------------------------------------------------- documents

def _docx(path, paras):
    body = ''.join(f'<w:p><w:r><w:t>{p}</w:t></w:r></w:p>' for p in paras)
    xml = ('<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
           f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('word/document.xml', xml)


def test_docs_to_text(tmp_path):
    d = tmp_path / 'docs'
    d.mkdir()
    _docx(d / 'policy.docx', ['Refund policy. ' * 30, 'Shipping takes 5 days. ' * 30])
    (d / 'guide.html').write_text('<html><head><style>x{}</style></head><body><nav>menu</nav>'
                                  '<h1>Setup</h1><p>' + 'Install the app and sign in. ' * 20 + '</p></body></html>')
    (d / 'notes.md').write_text('# Notes\n\n' + 'Our support hours are 9 to 5. ' * 20)
    assert run('inspect', d) == 0
    out = tmp_path / 'docs.jsonl'
    assert run('convert', d, '--out', out) == 0
    r = rows(out)
    assert all('text' in x for x in r)
    assert any('Refund policy' in x['text'] for x in r)
    assert not any('menu' in x['text'] or 'x{}' in x['text'] for x in r)


class _FakeLLM(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({'data': [{'id': 'local-model'}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        content = body['messages'][0]['content']
        if isinstance(content, list):
            reply = 'a red balloon over a field'
        elif 'Recipes:' in content:
            reply = '{"recipe": "qa-pairs", "params": {"prompt": "col_a", "response": "col_b"}, "why": "pairs"}'
        else:
            reply = '```json\n[{"question": "How long is shipping?", "answer": "5 days."}]\n```'
        self._send({'choices': [{'message': {'content': reply}}]})

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def llm():
    srv = socketserver.TCPServer(('127.0.0.1', 0), _FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}/v1'
    srv.shutdown()


def test_docs_to_qa_and_synth(tmp_path, llm):
    d = tmp_path / 'docs'
    d.mkdir()
    (d / 'shipping.md').write_text('Shipping takes 5 days. ' * 40)
    out = tmp_path / 'qa.jsonl'
    assert run('convert', d, '--recipe', 'docs-to-qa', '--endpoint', llm, '--out', out) == 0
    assert rows(out)[0]['messages'][1] == {'role': 'assistant', 'content': '5 days.'}
    out2 = tmp_path / 'synth.jsonl'
    assert run('synth', d, '--endpoint', llm, '--out', out2) == 0
    assert rows(out2)


def test_model_suggested_mapping(tmp_path, llm, capsys):
    src = tmp_path / 'odd.csv'
    write_csv(src, ['col_a', 'col_b'], [['hi there', 'hello'], ['bye now', 'goodbye']])
    assert run('inspect', src, '--endpoint', llm) == 0
    assert 'model suggestion: qa-pairs' in capsys.readouterr().out


# ---------------------------------------------------------------- images

def test_image_folder(tmp_path, llm):
    from PIL import Image
    src = tmp_path / 'imgs'
    src.mkdir()
    for i, color in enumerate(['red', 'blue', 'green']):
        Image.new('RGB', (64 + i, 48), color).save(src / f'{i}.png')
    Image.new('RGB', (64, 48), 'red').save(src / 'dup.png')             # same bytes as 0.png
    (src / '0.txt').write_text('a red square')
    out = tmp_path / 'ds'
    assert run('convert', src, '--set', 'trigger=sks', '--endpoint', llm, '--out', out) == 0
    meta = rows(out / 'metadata.jsonl')
    assert len(meta) == 3
    assert meta[0]['text'] == 'sks, a red square'
    assert meta[1]['text'].startswith('sks, a red balloon')
    assert (out / '00001.txt').exists()


# ---------------------------------------------------------------- check / redact / split / report / estimate

def _train_file(tmp_path):
    p = tmp_path / 't.jsonl'
    good = {'messages': [{'role': 'user', 'content': 'Q1'}, {'role': 'assistant', 'content': 'A1'}]}
    lines = [json.dumps(good), json.dumps(good), '{bad json', json.dumps({'messages': [{'role': 'bot', 'content': 'x'}]}),
             json.dumps({'messages': [{'role': 'user', 'content': 'only a question'}]}),
             json.dumps({'messages': [{'role': 'user', 'content': 'Q2 ' * 900}, {'role': 'assistant', 'content': 'A2'}]})]
    lines += [json.dumps({'messages': [{'role': 'user', 'content': f'Question {i}'},
                                       {'role': 'assistant', 'content': f'Answer {i}'}]}) for i in range(40)]
    p.write_text('\n'.join(lines))
    return p


def test_check_flags_problems(tmp_path, capsys):
    p = _train_file(tmp_path)
    assert run('check', p, '--max-length', 512) == 1
    err = capsys.readouterr().err
    for s in ('invalid JSON', 'bad role', 'exact duplicate', 'longer than --max-length 512',
              'last message is not from the assistant'):
        assert s in err


def test_redact(tmp_path):
    p = tmp_path / 'pii.jsonl'
    p.write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'Email me at ann.lee@example.com or call +1 415-555-0134. '
                                    'Card 4111 1111 1111 1111, not 1234 5678 9012 3456. Key sk-abcdefghijklmnopqrstuvwx'},
        {'role': 'assistant', 'content': 'Done.'}]}))
    out = tmp_path / 'clean.jsonl'
    assert run('redact', p, '--out', out) == 0
    text = rows(out)[0]['messages'][0]['content']
    assert '[EMAIL]' in text and '[PHONE]' in text and '[CARD]' in text and '[SECRET]' in text
    assert '1234 5678 9012 3456' in text                                  # fails the Luhn check, kept
    log = json.loads((tmp_path / 'clean.redact.json').read_text())
    assert log['masked']['EMAIL'] == 1


def test_split_report_estimate(tmp_path, capsys):
    p = _train_file(tmp_path)
    clean = tmp_path / 'clean.jsonl'
    clean.write_text('\n'.join(json.dumps(r) for r in rows_ok(p)))
    assert run('split', clean, '--out', tmp_path / 'sp', '--eval-fraction', 0.2) == 0
    tr, ev = rows(tmp_path / 'sp' / 'train.jsonl'), rows(tmp_path / 'sp' / 'eval.jsonl')
    assert tr and ev
    firsts = lambda rs: {r['messages'][0]['content'] for r in rs}
    assert not firsts(tr) & firsts(ev)
    assert run('report', tmp_path / 'sp' / 'train.jsonl', '--out', tmp_path / 'rep') == 0
    rep = json.loads((tmp_path / 'rep.json').read_text())
    assert rep['contains_raw_text'] is False
    assert 'Question 1' not in (tmp_path / 'rep.html').read_text()
    assert 'Question 1' not in (tmp_path / 'rep.json').read_text()
    assert run('estimate', tmp_path / 'sp' / 'train.jsonl', '--model', 'Qwen/Qwen3.8-27B', '--gpu', 'A40',
               '--epochs', 3) == 0
    err = capsys.readouterr().err
    assert 'GPU cost: ~$' in err and 'steps:' in err


def rows_ok(p):
    out = []
    for line in open(p):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = r.get('messages', [])
        if m and m[-1].get('role') == 'assistant' and all(x['role'] in ('user', 'assistant') for x in m):
            out.append(r)
    return out


def test_ingest_zip_and_sqlite(tmp_path):
    import sqlite3
    z = tmp_path / 'export.zip'
    with zipfile.ZipFile(z, 'w') as f:
        f.writestr('faq.csv', 'question,answer\nWhat?,That.\n')
    out = tmp_path / 'raw'
    assert run('ingest', z, '--out', out) == 0
    assert (out / 'export' / 'faq.csv').exists()
    db = tmp_path / 'x.db'
    con = sqlite3.connect(db)
    con.execute('create table qa (question text, answer text)')
    con.execute("insert into qa values ('Hours?', '9 to 5')")
    con.commit()
    con.close()
    assert run('ingest', f'sqlite:///{db}', '--query', 'select * from qa', '--out', tmp_path / 'db') == 0
    assert 'Hours?' in (tmp_path / 'db' / 'query.csv').read_text()


def test_params_from_name():
    from thousandml_cli.data.quality import params_from_name
    assert params_from_name('Qwen/Qwen3.8-27B') == 27
    assert params_from_name('Qwen/Qwen4-35B-A3B') == 3
    assert params_from_name('meta-llama/Llama-3.1-8B-Instruct') == 8
