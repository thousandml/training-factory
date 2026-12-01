"""ComfyUI nodes for GCMP. Importing this module registers GCMP with ComfyUI's adapter system,
so the standard LoRA loaders and the built-in Train LoRA node work with GCMP too."""
import logging

import comfy.sd
import comfy.utils
import folder_paths

from . import gcmp_comfy

gcmp_comfy.register()
log = logging.getLogger('GCMP')


def _is_gcmp(sd):
    return any(k.endswith('.gcmp_coef') for k in sd)


class GCMPLoader:
    """Load a GCMP adapter onto a model. Same as LoraLoaderModelOnly, with a check that the file
    really is a GCMP adapter, a report of how many layers matched, and an optional bypass mode."""

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('MODEL',),
            'adapter_name': (folder_paths.get_filename_list('loras'),
                             {'tooltip': 'GCMP .safetensors file in models/loras'}),
            'strength': ('FLOAT', {'default': 1.0, 'min': -10.0, 'max': 10.0, 'step': 0.01}),
            'mode': (['merge', 'bypass'], {
                'default': 'merge',
                'tooltip': 'merge: folded into the weights when the model loads (base speed, no extra VRAM). '
                           'bypass: applied during the forward pass without changing weights '
                           '(for quantized or offloaded models; slower).'}),
        }}

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'load'
    CATEGORY = 'loaders/GCMP'
    DESCRIPTION = 'Load a GCMP adapter (a small full-rank LoRA alternative) onto the diffusion model.'

    def load(self, model, adapter_name, strength, mode):
        if strength == 0:
            return (model,)
        path = folder_paths.get_full_path_or_raise('loras', adapter_name)
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        if not _is_gcmp(sd):
            raise ValueError(f'{adapter_name} has no GCMP layers. Use the regular LoRA loader for LoRA files.')
        gcmp_comfy.gcmp_module()  # clear error early if the compiled GCMP build doesn't fit this setup
        n = sum(k.endswith('.gcmp_coef') for k in sd)
        if mode == 'bypass':
            model, _ = comfy.sd.load_bypass_lora_for_models(model, None, sd, strength, 0)
        else:
            model, _ = comfy.sd.load_lora_for_models(model, None, sd, strength, 0)
        log.info('GCMP: %s, %d layers, strength %s, %s', adapter_name, n, strength, mode)
        return (model,)


NODE_CLASS_MAPPINGS = {'GCMPLoader': GCMPLoader}
NODE_DISPLAY_NAME_MAPPINGS = {'GCMPLoader': 'Load GCMP Adapter'}
