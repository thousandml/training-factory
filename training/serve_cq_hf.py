#!/usr/bin/env python3
"""Serve a CQ model (optionally with a GCMP adapter) through Transformers, with an
OpenAI-compatible /v1/chat/completions endpoint.

This is the serving path for architectures the CQ vLLM plugin does not cover yet (Amazon Ergo,
Inkling 2 Mini). It runs the same CQ layers and CQ routed experts as training, so it works on
any GPU the trainer works on, but it generates one request at a time and is much slower than
vLLM. Use it to try a fine-tuned model, not for production traffic.

    python serve_cq_hf.py --model ./models/Inkling-2-Mini-CQ-4bit --adapter ./runs/x/final_adapter
    curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \\
         -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
"""
import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch


def load(a):
    from kernel_backend import configure_backend
    from load_model import load_model
    configure_backend(a.kernel_module, 'auto')
    model = load_model(a.model, a.layer_map, a.trust_remote_code, text_only=a.text_only,
                       split_model=a.split_model)
    if a.adapter:
        import gcmp
        import model_presets
        targets = model_presets.parse_targets(a.targets, model_presets.model_type_of(a.model))
        gcmp.inject_gcmp(model, model_presets.leaf_names(targets),
                         include=model_presets.include_fn(targets, skip_towers=False))
        cfg = gcmp.load_adapter(model, a.adapter, strict=not a.non_strict)
        print(f'GCMP adapter {a.adapter}: {len(cfg["modules"])} layers, scale {cfg.get("scale")}')
    model.eval()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    from chat_template import ensure_chat_template
    ensure_chat_template(tokenizer, a.model, a.trust_remote_code)
    return model, tokenizer


def make_handler(model, tokenizer, name, lock):
    params = list(model.parameters())
    device = next((p.device for p in params if p.device.type == 'cuda'), params[0].device)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip('/') == '/v1/models':
                return self._send(200, {'object': 'list', 'data': [{'id': name, 'object': 'model'}]})
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            if self.path.rstrip('/') != '/v1/chat/completions':
                return self._send(404, {'error': 'not found'})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('content-length', 0))) or b'{}')
                messages = req['messages']
                max_tokens = int(req.get('max_tokens') or 256)
                temperature = float(req.get('temperature', 0.0))
                ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_tensors='pt', return_dict=True)
                if isinstance(ids, torch.Tensor):
                    ids = {'input_ids': ids}
                ids = {k: v.to(device) for k, v in dict(ids).items() if isinstance(v, torch.Tensor)}
                kwargs = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
                if temperature > 0:
                    kwargs.update(temperature=temperature, top_p=float(req.get('top_p', 1.0)))
                # Same mixed precision as training (train.py: bf16 autocast where supported): some
                # layers keep fp32 weights (e.g. Inkling's routers), so one dtype does not fit all.
                amp = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
                with lock, torch.no_grad(), torch.autocast(device.type, dtype=amp, enabled=device.type == 'cuda'):
                    out = model.generate(**ids, **kwargs, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                new = out[0, ids['input_ids'].shape[1]:]
                text = tokenizer.decode(new, skip_special_tokens=True)
                self._send(200, {
                    'id': f'chatcmpl-{uuid.uuid4().hex[:24]}', 'object': 'chat.completion', 'created': int(time.time()),
                    'model': name,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
                                 'finish_reason': 'length' if len(new) >= max_tokens else 'stop'}],
                    'usage': {'prompt_tokens': int(ids['input_ids'].shape[1]), 'completion_tokens': int(len(new)),
                              'total_tokens': int(ids['input_ids'].shape[1] + len(new))}})
            except Exception as exc:  # report to the client instead of dropping the connection
                import traceback
                traceback.print_exc()   # full trace in the server log
                self._send(400, {'error': f'{type(exc).__name__}: {exc}'})

        def log_message(self, fmt, *args):
            print(f'{self.address_string()} {fmt % args}')

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--model', required=True, help='local CQ checkpoint (cq_safetensors_shards_v1)')
    p.add_argument('--adapter', help='GCMP adapter folder (final_adapter from training)')
    p.add_argument('--targets', default='auto', help='the targets the adapter was trained with')
    p.add_argument('--non-strict', action='store_true', help='load an adapter that covers only some layers')
    p.add_argument('--layer-map')
    p.add_argument('--text-only', action='store_true')
    p.add_argument('--split-model', action='store_true', help='spread the model over all visible GPUs')
    p.add_argument('--kernel-module', default='cq.cq_kernels')
    p.add_argument('--trust-remote-code', action='store_true')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--served-model-name')
    a = p.parse_args()
    if a.split_model:
        import multi_gpu
        multi_gpu.setup(True)
    model, tokenizer = load(a)
    name = a.served_model_name or a.model.rstrip('/').split('/')[-1]
    server = ThreadingHTTPServer((a.host, a.port), make_handler(model, tokenizer, name, threading.Lock()))
    print(f'serving {name} on http://{a.host}:{a.port}/v1/chat/completions')
    server.serve_forever()


if __name__ == '__main__':
    main()
