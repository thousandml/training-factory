"""Optional model help for data preparation, through an OpenAI-compatible endpoint that the
customer runs: their own `thousandml serve` service, a local vLLM, or any endpoint they
choose. ThousandML never receives the text. Used for: Q&A generation from documents,
image captions, and mapping suggestions for unfamiliar formats.
"""
import base64
import ipaddress
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from .common import die, say


class Endpoint:
    def __init__(self, url, model, api_key=None, timeout=300):
        if not url:
            die('this step needs a model endpoint you run: --endpoint http://HOST:8000/v1 --llm MODEL_NAME '
                '(e.g. from `thousandml serve` or a local `vllm serve`)')
        self.url = url.rstrip('/')
        if not self.url.endswith('/v1'):
            self.url += '/v1'
        self.model = model
        self.key = api_key or os.environ.get('THOUSANDML_DATA_API_KEY') or os.environ.get('OPENAI_API_KEY') or 'none'
        self.timeout = timeout
        host = urllib.parse.urlparse(self.url).hostname or ''
        if not _private(host):
            say(f'note: text will be sent to {host}. Use an endpoint inside your own account '
                'if the data must not leave it.')
        if not self.model:
            self.model = self._first_model()

    def _first_model(self):
        try:
            req = urllib.request.Request(self.url + '/models', headers={'Authorization': f'Bearer {self.key}'})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)['data'][0]['id']
        except Exception as e:                      # noqa: BLE001
            die(f'could not list models at {self.url} ({e}); pass --llm MODEL_NAME')

    def chat(self, messages, max_tokens=1500, temperature=0.2):
        body = json.dumps({'model': self.model, 'messages': messages, 'max_tokens': max_tokens,
                           'temperature': temperature}).encode()
        for attempt in range(4):
            req = urllib.request.Request(self.url + '/chat/completions', data=body, headers={
                'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)['choices'][0]['message']['content'] or ''
            except urllib.error.HTTPError as e:
                if e.code < 500 and e.code != 429:
                    die(f'endpoint error {e.code}: {e.read()[:300]!r}')
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 3:
                    die(f'endpoint not reachable: {e}')
            time.sleep(2 ** attempt)
        die('endpoint kept failing')


def _private(host):
    if host in ('localhost', '') or host.endswith(('.local', '.internal', '.cluster.local')):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False


def parse_json(text):
    """First JSON array/object in a model reply (handles ```json fences and chatter)."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S)
    m = re.search(r'```(?:json)?\s*(.*?)```', text, re.S)
    if m:
        text = m.group(1)
    for opener, closer in (('[', ']'), ('{', '}')):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None


QA_PROMPT = """You write training data for a company assistant.
From the text below, write {n} question-and-answer pairs that a customer or employee might
really ask. Rules:
- Every answer must be fully supported by the text. Do not add facts.
- Questions should sound natural and stand on their own (no "according to the text").
- Answers should be complete and helpful, in the company's voice.
- If the text has nothing worth asking about (a table of contents, legal boilerplate), return [].
Return only JSON: [{{"question": "...", "answer": "..."}}]

Source: {source}
Text:
\"\"\"
{text}
\"\"\""""


def qa_pairs(ep, text, source, n=3):
    reply = ep.chat([{'role': 'user', 'content': QA_PROMPT.format(n=n, source=source, text=text)}])
    data = parse_json(reply)
    out = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict) and str(item.get('question', '')).strip() and str(item.get('answer', '')).strip():
            out.append((str(item['question']).strip(), str(item['answer']).strip()))
    return out


CAPTION_PROMPT = ('Write one caption for this image for training an image model. Describe the subject, '
                  'setting, style, lighting and composition in one or two plain sentences. No preamble.')


def caption(ep, image_path, prompt=None):
    mime = mimetypes.guess_type(image_path)[0] or 'image/png'
    with open(image_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()
    reply = ep.chat([{'role': 'user', 'content': [
        {'type': 'text', 'text': prompt or CAPTION_PROMPT},
        {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{b64}'}}]}], max_tokens=200)
    return re.sub(r'<think>.*?</think>', '', reply, flags=re.S).strip().strip('"')


MAP_PROMPT = """You help convert a company's data into chat fine-tuning examples.
Here are the column names and {k} example rows of a table:
{sample}

Pick the best recipe and fields. Recipes:
- qa-pairs: one row = one example. Give "prompt" and "response": a column name or a template
  like "{{subject}}\\n\\n{{body}}". Optional "system" (text).
- classification: give "text" (column) and "label" (column).
- support-tickets: one row = one message of a conversation. Give "thread" (conversation id column),
  "order" (time column), "role" (author column), "text" (message column) and "role_map" mapping each
  author value to "user" or "assistant".
- text: give "text" (column with long documents).
Return only JSON: {{"recipe": "...", "params": {{...}}, "why": "one sentence"}}"""


def suggest_mapping(ep, rows, k=3):
    sample = json.dumps([{c: str(v)[:300] for c, v in r.items()} for r in rows[:k]], ensure_ascii=False, indent=1)
    return parse_json(ep.chat([{'role': 'user', 'content': MAP_PROMPT.format(k=min(k, len(rows)), sample=sample)}]))
