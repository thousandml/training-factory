"""Reading raw customer data: files, folders, archives, buckets and SQL.

Everything runs where the CLI runs (a laptop, a VM or a notebook in the customer's
own cloud). Nothing is sent to ThousandML.
"""
import csv
import json
import os
import shutil
import subprocess
import tarfile
import zipfile

from .common import die, need, say

TABLE_EXT = {'.csv', '.tsv', '.xlsx', '.xlsm', '.parquet', '.json', '.jsonl', '.ndjson'}
DOC_EXT = {'.pdf', '.docx', '.pptx', '.html', '.htm', '.md', '.markdown', '.txt', '.rst'}
IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
MAIL_EXT = {'.mbox', '.eml'}
TRANSCRIPT_EXT = {'.vtt', '.srt'}
ARCHIVE_EXT = ('.zip', '.tar', '.tar.gz', '.tgz')
BUCKETS = ('s3://', 'gs://', 'az://', 'abfs://', 'r2://')


def ext(path):
    p = path.lower()
    for e in ('.tar.gz',):
        if p.endswith(e):
            return e
    return os.path.splitext(p)[1]


def list_files(path):
    """Every regular file under path (or path itself), hidden files skipped, sorted."""
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        die(f'{path} not found')
    out = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(('.', '__MACOSX')))
        out += [os.path.join(root, f) for f in sorted(files) if not f.startswith('.')]
    return out


# ---------------------------------------------------------------- ingest

def ingest(src, out, query=None):
    """Bring a source into a local folder: copy, download from a bucket, extract
    archives, or run a SQL query to CSV. Returns the folder."""
    os.makedirs(out, exist_ok=True)
    if src.startswith(BUCKETS):
        _download(src, out)
    elif '://' in src and query:
        rows = read_sql(src, query)
        path = os.path.join(out, 'query.csv')
        write_csv(path, rows)
        say(f'{len(rows)} rows -> {path}')
    elif src.startswith(('http://', 'https://')):
        import urllib.request
        name = os.path.basename(src.split('?')[0]) or 'download'
        urllib.request.urlretrieve(src, os.path.join(out, name))
    elif os.path.isdir(src):
        shutil.copytree(src, out, dirs_exist_ok=True)
    elif os.path.isfile(src):
        shutil.copy2(src, out)
    else:
        die(f'{src} not found')
    _extract_archives(out)
    return out


def _download(src, out):
    try:                                            # fsspec covers s3/gs/az with the right extras
        import fsspec
        fs, _, paths = fsspec.get_fs_token_paths(src)
        fs.get(paths[0], out, recursive=True)
        return
    except ImportError:
        pass
    if src.startswith('s3://') and shutil.which('aws'):
        cmd = ['aws', 's3', 'cp', src, out] + ([] if _looks_like_file(src) else ['--recursive'])
    elif src.startswith('gs://') and shutil.which('gcloud'):
        cmd = ['gcloud', 'storage', 'cp', '-r', src, out]
    elif src.startswith('gs://') and shutil.which('gsutil'):
        cmd = ['gsutil', '-m', 'cp', '-r', src, out]
    else:
        die(f'to read {src} install fsspec with the cloud extra (pip install s3fs / gcsfs / adlfs) '
            'or the cloud CLI (aws, gcloud)')
    say('$ ' + ' '.join(cmd))
    if subprocess.call(cmd) != 0:
        die(f'download of {src} failed')


def _looks_like_file(url):
    return bool(os.path.splitext(url.rstrip('/'))[1])


def _extract_archives(folder):
    for path in list_files(folder):
        e = ext(path)
        if e not in ARCHIVE_EXT:
            continue
        dest = path[: -len(e)]
        os.makedirs(dest, exist_ok=True)
        root = os.path.realpath(dest)
        if e == '.zip':
            with zipfile.ZipFile(path) as z:
                for m in z.namelist():
                    if not os.path.realpath(os.path.join(dest, m)).startswith(root + os.sep):
                        die(f'{path}: unsafe path inside archive: {m}')
                z.extractall(dest)
        else:
            with tarfile.open(path) as t:
                for m in t.getmembers():
                    if not os.path.realpath(os.path.join(dest, m.name)).startswith(root + os.sep) \
                            or m.issym() or m.islnk():
                        die(f'{path}: unsafe entry inside archive: {m.name}')
                t.extractall(dest)
        os.remove(path)
        say(f'extracted {os.path.basename(path)} -> {dest}')


def manifest(folder):
    """What is in a folder, by kind. Used by ingest and inspect."""
    kinds = {}
    for path in list_files(folder):
        kinds.setdefault(kind_of_file(path), []).append(path)
    return kinds


def kind_of_file(path):
    e = ext(path)
    if e in IMG_EXT:
        return 'image'
    if e in MAIL_EXT:
        return 'email'
    if e in TRANSCRIPT_EXT:
        return 'transcript'
    if e in ('.json', '.jsonl', '.ndjson', '.csv', '.tsv', '.xlsx', '.xlsm', '.parquet'):
        return 'table'
    if e == '.txt':
        return 'text'                              # refined by detect (WhatsApp, transcript, caption, doc)
    if e in DOC_EXT:
        return 'document'
    return 'other'


# ---------------------------------------------------------------- tables

def read_table(path, limit=None, sheet=None):
    """Rows (list of dicts) from CSV/TSV, JSON, JSONL, Excel or Parquet."""
    e = ext(path)
    if e in ('.csv', '.tsv'):
        rows = _read_csv(path, '\t' if e == '.tsv' else None, limit)
    elif e in ('.jsonl', '.ndjson'):
        rows = []
        with open(path, encoding='utf-8-sig') as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                    if limit and len(rows) >= limit:
                        break
    elif e == '.json':
        with open(path, encoding='utf-8-sig') as f:
            data = json.load(f)
        rows = _rows_from_json(data)
    elif e in ('.xlsx', '.xlsm'):
        openpyxl = need('openpyxl', 'data', 'reading Excel files')
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[sheet] if sheet else wb.worksheets[0]
        it = ws.iter_rows(values_only=True)
        header = [str(h) if h is not None else f'col{i}' for i, h in enumerate(next(it, []))]
        rows = []
        for r in it:
            if any(v is not None for v in r):
                rows.append({h: ('' if v is None else v) for h, v in zip(header, r)})
                if limit and len(rows) >= limit:
                    break
    elif e == '.parquet':
        pq = need('pyarrow.parquet', 'data', 'reading Parquet files')
        rows = pq.read_table(path).to_pylist()
    else:
        die(f'{path}: not a table (csv, tsv, json, jsonl, xlsx, parquet)')
    return rows[:limit] if limit else rows


def _rows_from_json(data):
    if isinstance(data, list):
        return [r if isinstance(r, dict) else {'value': r} for r in data]
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if len(lists) == 1:                       # {"tickets": [...]} style exports
            return lists[0]
        return [data]
    return [{'value': data}]


def _read_csv(path, delimiter, limit):
    with open(path, encoding='utf-8-sig', newline='') as f:
        head = f.read(65536)
        f.seek(0)
        if delimiter is None:
            try:
                delimiter = csv.Sniffer().sniff(head, delimiters=',;\t|').delimiter
            except csv.Error:
                delimiter = ','
        csv.field_size_limit(1 << 30)
        rows = []
        for r in csv.DictReader(f, delimiter=delimiter):
            rows.append({k.strip() if k else k: v for k, v in r.items()})
            if limit and len(rows) >= limit:
                break
        return rows


def read_tables(paths, limit=None):
    rows = []
    for p in paths:
        rows += read_table(p, None if limit is None else limit - len(rows))
        if limit and len(rows) >= limit:
            break
    return rows


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def read_sql(url, query):
    """sqlite:///file.db works with the standard library; other databases need SQLAlchemy
    and the database's driver (e.g. postgresql://user@host/db with psycopg)."""
    if url.startswith('sqlite:///'):
        import sqlite3
        con = sqlite3.connect(url[len('sqlite:///'):])
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(query)]
        finally:
            con.close()
    sa = need('sqlalchemy', 'data', f'reading from {url.split("://")[0]}')
    eng = sa.create_engine(url)
    with eng.connect() as c:
        return [dict(r._mapping) for r in c.execute(sa.text(query))]
