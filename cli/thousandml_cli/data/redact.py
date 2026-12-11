"""Masking common personal and secret data before training. Runs locally.

This is a helper, not a compliance guarantee: rules miss unusual formats, and names are only
found with the optional Presidio detector (--names). Review the report and spot-check samples.
"""
import re
from collections import Counter

from .common import need

CARD_RUN = re.compile(r'(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d])')
PATTERNS = [
    ('EMAIL', re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')),
    ('SECRET', re.compile(r'\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|'
                          r'xox[abpr]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}|hf_[A-Za-z0-9]{30,})\b')),
    ('IBAN', re.compile(r'\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b')),
    ('SSN', re.compile(r'\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b')),
    ('PHONE', re.compile(r'(?<![\w/])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])\d{3,4}[ .-]?\d{3,4}\b')),
    ('IP', re.compile(r'\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b')),
]


def luhn(digits):
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


class Redactor:
    def __init__(self, kinds=None, names=False, extra=None):
        self.kinds = set(k.upper() for k in kinds) if kinds else None
        self.counts = Counter()
        self.extra = [(name, re.compile(rx)) for name, rx in (extra or {}).items()]
        self.analyzer = None
        if names:
            presidio = need('presidio_analyzer', 'pii', 'name detection (--names)')
            self.analyzer = presidio.AnalyzerEngine()

    def text(self, s):
        if not s:
            return s
        kept = []                                    # long digit runs that are not cards (order ids...)

        def hold(m):
            if self._sub('CARD', m.group(0)) == '[CARD]':
                return '[CARD]'
            kept.append(m.group(0))
            return f'\x00{len(kept) - 1}\x00'
        if not self.kinds or 'CARD' in self.kinds:
            s = CARD_RUN.sub(hold, s)
        for name, rx in self.extra + PATTERNS:
            if self.kinds and name not in self.kinds and name not in dict(self.extra):
                continue
            s = rx.sub(lambda m, name=name: self._sub(name, m.group(0)), s)
        if self.analyzer is not None:
            found = self.analyzer.analyze(text=s, language='en', entities=['PERSON', 'LOCATION'])
            for r in sorted(found, key=lambda r: r.start, reverse=True):
                if r.score >= 0.6:
                    tag = 'NAME' if r.entity_type == 'PERSON' else 'LOCATION'
                    self.counts[tag] += 1
                    s = s[:r.start] + f'[{tag}]' + s[r.end:]
        return re.sub(r'\x00(\d+)\x00', lambda m: kept[int(m.group(1))], s)

    def _sub(self, name, found):
        if name == 'CARD':
            digits = re.sub(r'\D', '', found)
            if not (13 <= len(digits) <= 19 and luhn(digits)):
                return found
        if name == 'PHONE' and len(re.sub(r'\D', '', found)) < 9:
            return found
        self.counts[name] += 1
        return f'[{name}]'

    def row(self, row):
        if isinstance(row.get('text'), str):
            row['text'] = self.text(row['text'])
        for m in row.get('messages') or []:
            c = m.get('content')
            if isinstance(c, str):
                m['content'] = self.text(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get('text'), str):
                        part['text'] = self.text(part['text'])
        return row
