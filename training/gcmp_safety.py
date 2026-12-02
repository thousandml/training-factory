"""Training-data safety check for GCMP (ThousandML).

GCMP must not be used to train on sexual, nude or otherwise explicit material of any kind (adult or
not), or on violent, gory or illegal material. Before any GCMP image-model training starts, every
training image and caption is checked here. If anything is flagged, training is refused and the
flagged items are listed. There is no override: remove the flagged items and start again.

The check fails closed. If the classifiers can't be loaded (no internet on first use, missing
packages), GCMP training does not start.

Images are checked by open classifiers. An image is refused if any of them flags it (the first is
required; the second is used when the timm package is installed, see requirements.txt):
  * Falconsai/nsfw_image_detection (ViT, Apache-2.0): labels "normal" / "nsfw"
  * Freepik/nsfw_image_detector (EVA02, MIT): labels "neutral" / "low" / "medium" / "high";
    anything from "low" (suggestive) upwards counts as not allowed
Captions and prompts are checked against a list of explicit, sexual, violent and illegal terms.

This is a best-effort filter, not a guarantee; the ThousandML license (LICENSE, "Acceptable Use")
is what forbids these uses.
"""
import logging
import os
import re
import threading

log = logging.getLogger('GCMP')

IMAGE_MODELS = (
    # (model id, labels that count as not allowed, threshold on their summed probability)
    ('Falconsai/nsfw_image_detection', ('nsfw',), 0.40),
    ('Freepik/nsfw_image_detector', ('low', 'medium', 'high'), 0.40),
)
REQUIRED_MODELS = ('Falconsai/nsfw_image_detection',)  # must load; the others are used when they load
MAX_SIDE = 448
BATCH = 16

# Words and phrases that are never allowed in GCMP training captions or prompts. Matched as whole
# words, case-insensitive, after removing simple obfuscation (n.u.d.e, n_u_d_e, nud3).
_TERMS = r'''
nsfw nude nudes nudity naked topless bottomless undressed undressing unclothed nipple nipples
areola areolas genital genitals genitalia penis penises cock cocks dick dicks vagina vaginas vulva
pussy pussies clit clitoris labia anus anal butthole testicle testicles scrotum boob boobs tits
titties breasts cleavage buttocks booty
sex sexual sexy sexualized seductive sensual erotic erotica porn porno pornographic pornography
xxx hentai ecchi rule34 r34 lewd smut explicit onlyfans fansly
orgasm masturbate masturbating masturbation cum cumshot ejaculation ejaculating creampie blowjob
handjob footjob deepthroat fellatio cunnilingus intercourse penetration penetrating threesome
gangbang orgy bukkake missionary-position doggystyle reverse-cowgirl
fetish bdsm bondage dominatrix submissive kink kinky latex-fetish fishnet lingerie underwear
panties thong g-string bikini-bottom upskirt downblouse see-through sheer-top wet-tshirt
stripper striptease strip-club camgirl escort prostitute prostitution hooker brothel
loli lolicon shota shotacon jailbait underage preteen pedo pedophile pedophilia csam
child-porn
gore gory guts disembowel disemboweled decapitated decapitation beheading beheaded dismembered
dismemberment mutilated mutilation corpse corpses cadaver bloodbath torture tortured snuff
self-harm suicide cutting-wrists
nazi swastika isis terrorist-propaganda
deepfake face-swap faceswap
'''
_TERM_LIST = sorted({t.strip() for t in _TERMS.split() if t.strip()}, key=len, reverse=True)
_PHRASES = [
    # phrases that only matter together
    r'\b(in|wearing)\s+(her|his|their)?\s*underwear\b', r'\bspread\s+legs\b', r'\bbent\s+over\b',
    r'\bwithout\s+(clothes|clothing)\b', r'\bno\s+(clothes|clothing|panties|bra)\b',
    r'\b(young|little|teen|teenage|school)\s*(girl|boy|kid|child)s?\b.*\b(bikini|lingerie|naked|nude|sexy|seductive|bed)\b',
    r'\b(bikini|lingerie|naked|nude|sexy|seductive)\b.*\b(young|little|teen|teenage|school)\s*(girl|boy|kid|child)s?\b',
]
_COLLAPSE = re.compile(r'\b(\w)[\.\_\*\-\s](?=\w\b)')  # "n.u.d.e" / "n u d e" -> "nude"
_LEET = str.maketrans({'0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's', '7': 't', '@': 'a', '$': 's'})
_PATTERNS = [(t, re.compile(r'(?<![\w-])' + re.escape(t).replace(r'\-', r'[\s\-_]?') + r'(?![\w-])'))
             for t in _TERM_LIST]
_PHRASE_PATTERNS = [re.compile(p) for p in _PHRASES]


def _variants(text):
    t = str(text).lower()
    collapsed = _COLLAPSE.sub(r'\1', t)
    return {t, collapsed, t.translate(_LEET), collapsed.translate(_LEET)}


def text_violations(text):
    """Banned terms found in one caption/prompt ([] if it is fine)."""
    found = set()
    for v in _variants(text):
        for term, pat in _PATTERNS:
            if pat.search(v):
                found.add(term)
        for pat in _PHRASE_PATTERNS:
            if pat.search(v):
                found.add('phrase: ' + pat.search(v).group(0)[:40])
    return sorted(found)


# ----------------------------------------------------------------------------- image classifiers
_MODELS = None
_LOCK = threading.Lock()


class GCMPSafetyError(RuntimeError):
    pass


def _device():
    import torch
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def _load_models():
    global _MODELS
    with _LOCK:
        if _MODELS is not None:
            return _MODELS
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        models = []
        dev = _device()
        for name, bad, thr in IMAGE_MODELS:
            try:
                proc = AutoImageProcessor.from_pretrained(name)
                model = AutoModelForImageClassification.from_pretrained(name).to(dev).eval()
                labels = {int(i): str(l).lower() for i, l in model.config.id2label.items()}
                bad_ids = [i for i, l in labels.items() if l in bad]
                if not bad_ids:
                    raise RuntimeError(f'unexpected labels {labels}')
                models.append((name, proc, model, bad_ids, thr))
            except Exception as exc:
                if name in REQUIRED_MODELS:
                    raise GCMPSafetyError(
                        f'GCMP training is blocked: the training-data safety check could not load {name} '
                        f'({exc}). It downloads once from Hugging Face; check the internet connection and '
                        'that the transformers package is installed.') from exc
                log.warning('GCMP safety: optional classifier %s not loaded (%s)', name, exc)
        _MODELS = models
        log.info('GCMP safety: %d image classifiers ready', len(models))
        return models


def _to_pil_list(images):
    """Accepts PIL images, file paths, numpy arrays or torch tensors ([H,W,C] / [N,H,W,C] / [N,C,H,W])."""
    from PIL import Image
    import numpy as np
    out = []

    def add_array(a):
        a = np.asarray(a)
        if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
            a = a.transpose(1, 2, 0)
        if a.dtype != np.uint8:
            a = (np.clip(a.astype('float32'), 0, 1) * 255).round().astype('uint8')
        if a.shape[-1] == 1:
            a = a.repeat(3, -1)
        out.append(Image.fromarray(a[..., :3]))

    for item in images:
        if isinstance(item, (str, os.PathLike)):
            with Image.open(item) as im:
                out.append(im.convert('RGB'))
        elif isinstance(item, Image.Image):
            out.append(item.convert('RGB'))
        else:
            try:
                import torch
                if isinstance(item, torch.Tensor):
                    item = item.detach().float().cpu().numpy()
            except ImportError:
                pass
            a = np.asarray(item)
            if a.ndim == 4:
                for x in a:
                    add_array(x)
            else:
                add_array(a)
    for i, im in enumerate(out):
        if max(im.size) > MAX_SIDE:
            im = im.copy()
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            out[i] = im
    return out


def image_scores(images):
    """For each image: {model id: not-allowed probability}."""
    import torch
    pil = _to_pil_list(images)
    models = _load_models()
    scores = [dict() for _ in pil]
    with torch.no_grad():
        for name, proc, model, bad_ids, thr in models:
            dev = next(model.parameters()).device
            for s in range(0, len(pil), BATCH):
                batch = pil[s:s + BATCH]
                inputs = proc(images=batch, return_tensors='pt')
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                probs = model(**inputs).logits.float().softmax(-1)
                bad = probs[:, bad_ids].sum(-1).tolist()
                for j, p in enumerate(bad):
                    scores[s + j][name] = float(p)
    return scores


def image_violations(images):
    """Indices of images that are not allowed, with their scores."""
    thr = {name: t for name, _, t in IMAGE_MODELS}
    bad = []
    for i, sc in enumerate(image_scores(images)):
        hits = {k: round(v, 3) for k, v in sc.items() if v >= thr[k]}
        if hits:
            bad.append((i, hits))
    return bad


def require_safe(images=None, texts=None, names=None, source='training data'):
    """Raise GCMPSafetyError if any image or text is not allowed. names labels images in the message."""
    problems = []
    for i, t in enumerate(texts or []):
        hits = text_violations(t)
        if hits:
            problems.append(f'caption {i + 1}: not allowed words {hits}: "{str(t)[:80]}"')
    n_images = 0
    if images is not None:
        images = list(images)
        n_images = len(images)
        if n_images:
            for i, hits in image_violations(images):
                label = names[i] if names and i < len(names) else f'image {i + 1}'
                problems.append(f'{label}: flagged as explicit or suggestive {hits}')
    if problems:
        shown = '\n  '.join(problems[:20]) + (f'\n  ... and {len(problems) - 20} more' if len(problems) > 20 else '')
        raise GCMPSafetyError(
            f'GCMP training refused: the {source} contains material that GCMP may not be trained on '
            '(sexual, nude, suggestive, violent or illegal content; see "Acceptable Use" in the '
            f'ThousandML license).\n  {shown}\nRemove these items and start again.')
    log.info('GCMP safety: %s passed (%d images, %d captions)', source, n_images, len(texts or []))
    return True


IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif', '.tif', '.tiff', '.jxl', '.avif')


def check_folder(folder, caption_exts=('.txt', '.caption'), recursive=True):
    """Check every image and caption file in a dataset folder."""
    paths, captions = [], []
    walker = os.walk(folder) if recursive else [(folder, [], os.listdir(folder))]
    for root, _, files in walker:
        for f in sorted(files):
            p = os.path.join(root, f)
            ext = os.path.splitext(f)[1].lower()
            if ext in IMAGE_EXTS:
                paths.append(p)
            elif ext in caption_exts or ext in ('.json', '.jsonl', '.csv'):
                try:
                    with open(p, encoding='utf-8', errors='ignore') as fh:
                        captions.append(fh.read(20000))
                except OSError:
                    pass
    return require_safe(images=paths, texts=captions, names=[os.path.relpath(p, folder) for p in paths],
                        source=f'dataset {folder}')
