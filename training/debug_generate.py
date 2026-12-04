"""Load the CQ model + GCMP adapter as serve_cq_hf.py does, generate once, and on error print
the full traceback plus the last modules entered (to find the layer with mismatched dtypes)."""
import argparse
import collections
import sys
import traceback

import torch

sys.path.insert(0, '.')
import serve_cq_hf  # noqa: E402

a = argparse.Namespace(model=sys.argv[1], adapter=sys.argv[2] if len(sys.argv) > 2 else None, targets='auto',
                       non_strict=False, layer_map=None, text_only=False, split_model=False,
                       kernel_module='cq.cq_kernels', trust_remote_code=False)
model, tok = serve_cq_hf.load(a)
recent = collections.deque(maxlen=8)


def pre(mod, args, name=None):
    x = args[0] if args else None
    w = getattr(mod, 'weight', None)
    recent.append(f'{name}  [{type(mod).__name__}]  input {getattr(x, "dtype", None)}  '
                  f'weight {getattr(w, "dtype", None)}')


for n, m in model.named_modules():
    m.register_forward_pre_hook(lambda mod, args, n=n: pre(mod, args, n))

print('param dtypes:', collections.Counter(str(p.dtype) for p in model.parameters()))
ids = tok.apply_chat_template([{'role': 'user', 'content': 'Name three primary colors.'}],
                              add_generation_prompt=True, return_tensors='pt', return_dict=True)
ids = {k: v.cuda() for k, v in ids.items()}
amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
for label, ctx in (('forward, no cache', 'fwd'), ('generate', 'gen')):
    try:
        with torch.no_grad(), torch.autocast('cuda', dtype=amp):
            if ctx == 'fwd':
                model(**ids, use_cache=False)
            else:
                out = model.generate(**ids, max_new_tokens=30, do_sample=False)
                print(tok.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True))
        print(f'{label}: ok')
    except Exception:
        print(f'{label}: FAILED')
        traceback.print_exc()
        print('last modules entered:')
        print('\n'.join('  ' + r for r in recent))
        break
