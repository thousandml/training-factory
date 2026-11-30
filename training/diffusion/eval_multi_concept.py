#!/usr/bin/env python3
"""Score concept separation for multi-concept adapters (no human judging needed).

For every generated image: detect the animals (OWLv2), crop them, embed each crop with
DINOv2 and match it to the nearest trained concept (reference crops of the training photos).

  solo   : did the image show the asked-for subject? (top crop matches the right concept)
  pair   : are BOTH asked-for subjects there as two different identities?
           "blended" = two animals found but both match the same concept, or only one found.
  class  : leak check. "a photo of a dog" should not turn into one of the trained subjects;
           reports how similar the crop is to the nearest trained subject (lower is better).

  python training/diffusion/eval_multi_concept.py --data data/multi \
      base=runs/multi/samples/base gcmp=runs/multi/samples/gcmp lora16=runs/multi/samples/lora16

Writes <first folder's parent>/multi_concept_eval.md and .json (or --out).
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

DET_ID = 'google/owlv2-base-patch16-ensemble'
EMB_ID = 'facebook/dinov2-base'


def pad_square(img):
    s = max(img.size)
    out = Image.new('RGB', (s, s), (127, 127, 127))
    out.paste(img, (0, 0))
    return out


class Scorer:
    def __init__(self, classes, device, det_id=DET_ID, emb_id=EMB_ID, threshold=0.2):
        from transformers import AutoImageProcessor, AutoModel, Owlv2ForObjectDetection, Owlv2Processor
        self.device, self.threshold = device, threshold
        self.queries = [[f'a photo of a {c}' for c in classes]]
        self.det_proc = Owlv2Processor.from_pretrained(det_id)
        self.det = Owlv2ForObjectDetection.from_pretrained(det_id).to(device).eval()
        self.emb_proc = AutoImageProcessor.from_pretrained(emb_id)
        self.emb = AutoModel.from_pretrained(emb_id).to(device).eval()

    @torch.no_grad()
    def boxes(self, img, k=4):
        """Return up to k boxes (x0,y0,x1,y1) sorted by score, after simple NMS."""
        sq = pad_square(img)
        inputs = self.det_proc(text=self.queries, images=sq, return_tensors='pt').to(self.device)
        outputs = self.det(**inputs)
        size = torch.tensor([[sq.size[1], sq.size[0]]], device=self.device)
        post = getattr(self.det_proc, 'post_process_grounded_object_detection', None)
        if post is not None:
            res = post(outputs=outputs, threshold=self.threshold, target_sizes=size)[0]
        else:
            res = self.det_proc.post_process_object_detection(
                outputs=outputs, threshold=self.threshold, target_sizes=size)[0]
        order = res['scores'].argsort(descending=True)
        keep = []
        for i in order.tolist():
            b = res['boxes'][i].tolist()
            if all(_iou(b, kb) < 0.5 and not _inside(b, kb) and not _inside(kb, b) for kb in keep):
                keep.append(b)
            if len(keep) == k:
                break
        w, h = img.size
        return [[max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])] for b in keep]

    @torch.no_grad()
    def embed(self, crops):
        inputs = self.emb_proc(images=crops, return_tensors='pt').to(self.device)
        cls = self.emb(**inputs).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls.float(), dim=-1)

    def crops(self, img, k=4):
        bs = [b for b in self.boxes(img, k) if (b[2] - b[0]) * (b[3] - b[1]) > 0.01 * img.size[0] * img.size[1]]
        return [img.crop(tuple(int(v) for v in b)) for b in bs]


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _inside(a, b, tol=0.9):
    """True if box a is (mostly) inside box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return area > 0 and ix * iy / area > tol


def main():
    p = argparse.ArgumentParser()
    p.add_argument('columns', nargs='+', help='label=samples_folder')
    p.add_argument('--data', required=True, help='folder from prepare_multi_concept.py')
    p.add_argument('--out', default=None)
    p.add_argument('--threshold', type=float, default=0.2, help='detector score threshold')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--det_model', default=DET_ID)
    p.add_argument('--emb_model', default=EMB_ID)
    a = p.parse_args()

    data = Path(a.data)
    concepts = json.loads((data / 'concepts.json').read_text())
    prompts = json.loads((data / 'prompts.json').read_text())
    names = list(concepts)
    classes = sorted({n.split()[-1] for n in names})
    sc = Scorer(classes, a.device, a.det_model, a.emb_model, a.threshold)

    # Reference embedding per concept: mean of its (cropped) training photos.
    ref = []
    for n in names:
        cs = []
        for f in concepts[n]:
            img = Image.open(f).convert('RGB')
            c = sc.crops(img, k=1)
            cs.append(c[0] if c else img)
        ref.append(torch.nn.functional.normalize(sc.embed(cs).mean(0), dim=-1))
    ref = torch.stack(ref)
    rs = (ref @ ref.T).cpu()
    print('reference similarity between concepts (higher = harder to keep apart):')
    for i, n in enumerate(names):
        print(f'  {n:>12}: ' + '  '.join(f'{rs[i, j]:.2f}' for j in range(len(names))))

    cols = [(c.split('=', 1)[0], Path(c.split('=', 1)[1])) for c in a.columns]
    results = {}
    for label, folder in cols:
        per = []
        for i, pr in enumerate(prompts):
            for f in sorted(folder.glob(f'p{i:03d}_s*.png')):
                img = Image.open(f).convert('RGB')
                crops = sc.crops(img, k=4)
                if not crops and pr['kind'] != 'pair':
                    crops = [img]  # detector missed: score the whole image
                if not crops:
                    per.append({'file': f.name, 'kind': pr['kind'], 'expect': pr['expect'], 'found': [], 'sims': []})
                    continue
                sims = (sc.embed(crops) @ ref.T).cpu()
                found = [names[j] for j in sims.argmax(1).tolist()]
                per.append({'file': f.name, 'kind': pr['kind'], 'expect': pr['expect'], 'found': found,
                            'sims': [[round(v, 3) for v in r] for r in sims.tolist()]})
        results[label] = {'images': per, **summarize(per, names)}

    lines = ['| Adapter | Solo: right subject | Solo: similarity to subject | '
             'Pair: both subjects, kept apart | Pair: blended or missing | Class prompt: similarity to nearest trained subject (lower = less leak) |',
             '|---|---:|---:|---:|---:|---:|']
    for label, r in results.items():
        lines.append(f"| {label} | {r['solo_acc']} | {r['solo_sim']} | {r['pair_ok']} | {r['pair_bad']} | {r['class_leak']} |")
    text = '\n'.join(lines)
    out = Path(a.out) if a.out else cols[0][1].parent / 'multi_concept_eval.md'
    out.write_text(text + '\n')
    out.with_suffix('.json').write_text(json.dumps(results, indent=2))
    print(text)
    print(f'wrote {out} and {out.with_suffix(".json")}')


def summarize(per, names):
    def frac(xs):
        return f'{sum(xs)}/{len(xs)}' if xs else '-'

    solo = [x for x in per if x['kind'] == 'solo']
    pair = [x for x in per if x['kind'] == 'pair']
    cls = [x for x in per if x['kind'] == 'class']
    solo_ok = [bool(x['found']) and x['found'][0] == x['expect'][0] for x in solo]
    solo_sim = [x['sims'][0][names.index(x['expect'][0])] for x in solo if x['sims']]
    pair_ok, pair_bad = [], []
    for x in pair:
        top2 = x['found'][:2]
        ok = len(top2) == 2 and set(top2) == set(x['expect'])
        pair_ok.append(ok)
        pair_bad.append(len(top2) < 2 or len(set(top2)) < 2)
    leak = [max(x['sims'][0]) for x in cls if x['sims']]
    return {
        'solo_acc': frac(solo_ok),
        'solo_sim': round(sum(solo_sim) / len(solo_sim), 3) if solo_sim else '-',
        'pair_ok': frac(pair_ok),
        'pair_bad': frac(pair_bad),
        'class_leak': round(sum(leak) / len(leak), 3) if leak else '-',
    }


if __name__ == '__main__':
    main()
