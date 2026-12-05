"""Find a model's chat template when the tokenizer doesn't carry one.

Multimodal releases (Qwen4, Qwen3.5 and others) often keep the template only with the processor
(``chat_template.json`` or ``processor_config.json``) or in a separate ``chat_template.jinja``,
so ``AutoTokenizer`` loads without it and ``apply_chat_template`` fails.
"""
import json
from pathlib import Path


def _from_files(model_dir):
    root = Path(model_dir)
    if not root.is_dir():
        return None, None
    for name in ('chat_template.jinja',):
        p = root / name
        if p.is_file():
            return p.read_text(), name
    for name in ('chat_template.json', 'processor_config.json', 'tokenizer_config.json',
                 'preprocessor_config.json'):
        p = root / name
        if p.is_file():
            try:
                value = json.loads(p.read_text()).get('chat_template')
            except (ValueError, AttributeError):
                continue
            if isinstance(value, list):   # [{"name": "default", "template": ...}, ...]
                value = next((v.get('template') for v in value if v.get('name') == 'default'), None) \
                    or (value[0].get('template') if value else None)
            if isinstance(value, dict):
                value = value.get('default') or next(iter(value.values()), None)
            if value:
                return value, name
    return None, None


def ensure_chat_template(tokenizer, model_dir, trust_remote_code=False):
    """Give the tokenizer a chat template if it has none. Returns where it came from, or None."""
    if getattr(tokenizer, 'chat_template', None):
        return 'tokenizer'
    template, source = _from_files(model_dir)
    if template is None:
        try:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
            template, source = getattr(processor, 'chat_template', None), 'processor'
        except Exception:   # noqa: BLE001 - no processor is fine, we only want its template
            template = None
    if not template:
        raise ValueError(f'{model_dir}: no chat template found (looked in the tokenizer, '
                         'chat_template.jinja, chat_template.json, processor_config.json, tokenizer_config.json '
                         'and the processor). Copy the template from the original model.')
    tokenizer.chat_template = template
    print(f'chat template loaded from {source}')
    return source
