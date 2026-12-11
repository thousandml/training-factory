"""Text from documents (PDF, Word, PowerPoint, HTML, Markdown, text) and chunking.

Word and PowerPoint are read with the standard library. PDF uses Docling when it is
installed (layout + OCR for scans), otherwise pypdf, otherwise the pdftotext tool.
"""
import html
import os
import re
import shutil
import subprocess
import zipfile
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

from .common import clean_text, die, say

BLOCK = {'p', 'div', 'br', 'li', 'tr', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'section', 'article',
         'blockquote', 'pre', 'table', 'ul', 'ol', 'hr', 'header', 'footer'}
SKIP = {'script', 'style', 'nav', 'noscript', 'svg', 'head', 'form', 'button'}


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip += 1
        elif tag in BLOCK:
            self.out.append('\n')
            if tag in ('h1', 'h2', 'h3'):
                self.out.append('#' * int(tag[1]) + ' ')
            elif tag == 'li':
                self.out.append('- ')

    def handle_endtag(self, tag):
        if tag in SKIP and self.skip:
            self.skip -= 1
        elif tag in BLOCK:
            self.out.append('\n')

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_text(s):
    p = _Text()
    p.feed(s or '')
    text = ''.join(p.out)
    text = re.sub(r'[ \t]+', ' ', text)
    return clean_text(html.unescape(text))


W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'


def docx_text(path):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read('word/document.xml'))
    paras = []
    for p in root.iter(W + 'p'):
        style = p.find(f'{W}pPr/{W}pStyle')
        text = ''.join(t.text or '' for t in p.iter(W + 't'))
        if not text.strip():
            continue
        if style is not None and re.match(r'Heading(\d)', style.get(W + 'val', '')):
            level = int(re.match(r'Heading(\d)', style.get(W + 'val')).group(1))
            text = '#' * min(level, 6) + ' ' + text
        paras.append(text)
    return '\n\n'.join(paras)


def pptx_text(path):
    with zipfile.ZipFile(path) as z:
        slides = sorted((n for n in z.namelist() if re.match(r'ppt/slides/slide\d+\.xml$', n)),
                        key=lambda n: int(re.findall(r'\d+', n)[-1]))
        out = []
        for i, name in enumerate(slides, 1):
            root = ET.fromstring(z.read(name))
            paras = [''.join(t.text or '' for t in p.iter(A + 't')) for p in root.iter(A + 'p')]
            paras = [x for x in paras if x.strip()]
            if paras:
                out.append(f'## Slide {i}\n' + '\n'.join(paras))
    return '\n\n'.join(out)


def pdf_text(path, ocr=False):
    try:
        from docling.document_converter import DocumentConverter
        return DocumentConverter().convert(path).document.export_to_markdown()
    except ImportError:
        if ocr:
            die('OCR for scanned PDFs needs Docling: pip install "thousandml[docs]"')
    try:
        from pypdf import PdfReader
        return '\n\n'.join((pg.extract_text() or '') for pg in PdfReader(path).pages)
    except ImportError:
        pass
    if shutil.which('pdftotext'):
        return subprocess.run(['pdftotext', '-layout', path, '-'], capture_output=True, text=True).stdout
    die('reading PDFs needs pypdf (pip install "thousandml[data]") or Docling (pip install "thousandml[docs]")')


def extract_text(path, ocr=False):
    e = os.path.splitext(path.lower())[1]
    if e == '.pdf':
        text = pdf_text(path, ocr)
        if len(text.strip()) < 20:
            say(f'warning: {os.path.basename(path)} has almost no text; it may be scanned. '
                'Install Docling for OCR: pip install "thousandml[docs]"')
        return clean_text(text)
    if e == '.docx':
        return clean_text(docx_text(path))
    if e == '.pptx':
        return clean_text(pptx_text(path))
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        raw = f.read()
    if e in ('.html', '.htm'):
        return html_to_text(raw)
    return clean_text(raw)


def chunk(text, max_chars=4000, overlap=400):
    """Pack paragraphs into chunks of at most max_chars (about max_chars/4 tokens).
    A heading stays with the text after it; long paragraphs are split on sentences."""
    raw = [x.strip() for x in re.split(r'\n\s*\n', text) if x.strip()]
    paras = []
    for x in raw:                                       # glue a lone heading to the paragraph after it
        if paras and paras[-1].startswith('#') and '\n' not in paras[-1] and len(paras[-1]) < 200:
            paras[-1] += '\n' + x
        else:
            paras.append(x)
    pieces = []
    for p in paras:
        if len(p) <= max_chars:
            pieces.append(p)
            continue
        sent, cur = re.split(r'(?<=[.!?])\s+', p), ''
        for s in sent:
            while len(s) > max_chars:
                pieces.append(s[:max_chars])
                s = s[max_chars:]
            if len(cur) + len(s) + 1 > max_chars and cur:
                pieces.append(cur)
                cur = ''
            cur = (cur + ' ' + s).strip()
        if cur:
            pieces.append(cur)
    chunks, cur = [], ''
    for p in pieces:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ''
            if tail:
                cut = tail.find(' ')
                tail = tail[cut + 1:] if cut >= 0 else tail
            cur = (tail + '\n\n' + p).strip() if tail and len(tail) + len(p) + 2 <= max_chars else p
        else:
            cur = (cur + '\n\n' + p).strip()
    if cur:
        chunks.append(cur)
    return chunks
