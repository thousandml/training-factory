"""Multi-GPU support shared by the trainers (CQ, full precision and NF4).

Two ways to use several GPUs:

  Data parallel: every GPU holds the whole model and trains on different batches.
  Use it when the model fits on one GPU and you want faster training:

      torchrun --nproc_per_node=4 training/train.py ...          (same arguments as on one GPU)

  Split model: one model that does not fit on one GPU is spread over all visible GPUs,
  a block of layers per GPU. One process; the GPUs take turns:

      python training/train.py --split-model ...

The effective batch in data parallel is batch_size x grad_accum x number of GPUs.
Only the first process writes adapters, logs and checkpoints.
"""
import os

import torch


# ----------------------------------------------------------------------------- processes
def world_size():
    return int(os.environ.get('WORLD_SIZE', '1'))


def rank():
    return int(os.environ.get('RANK', '0'))


def local_rank():
    return int(os.environ.get('LOCAL_RANK', '0'))


def is_main():
    """True in the process that writes files (the only process outside torchrun)."""
    return rank() == 0


def _arg_value(argv, name):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + '='):
            return a.split('=', 1)[1]
    return None


def use_unsloth(argv):
    """Whether the Unsloth trainers load through Unsloth (decided before importing it).

    Unsloth's loader and kernels are built for one GPU per process, so with --split-model or
    under torchrun the trainers use standard Hugging Face loading unless --loader unsloth is
    given (data parallel only; experimental).
    """
    loader = _arg_value(argv, '--loader') or 'auto'
    if loader not in ('auto', 'unsloth', 'hf'):
        raise ValueError(f'--loader must be auto, unsloth or hf, not {loader!r}')
    if '--split-model' in argv:
        if loader == 'unsloth':
            raise ValueError('--split-model needs --loader hf (Unsloth runs one GPU per process)')
        return False
    if loader != 'auto':
        return loader == 'unsloth'
    return world_size() == 1


def setup(split_model=False):
    """Check the launch, pin this process to its GPU and return 'single', 'ddp' or 'split'."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    n = torch.cuda.device_count()
    if split_model:
        if world_size() > 1:
            raise ValueError('--split-model runs as one process over all visible GPUs: start it with '
                             'python, not torchrun')
        mode = 'split'
        if n < 2:
            print('multi-GPU: --split-model with one visible GPU trains on that GPU')
        else:
            check_gpu_copies()   # before loading: quantized loaders copy weights between GPUs too
    elif world_size() > 1:
        if local_rank() >= n:
            raise RuntimeError(f'LOCAL_RANK {local_rank()} but only {n} GPUs are visible')
        torch.cuda.set_device(local_rank())
        mode = 'ddp'
    else:
        mode = 'single'
    if is_main():
        extra = f', {world_size()} processes (one per GPU)' if mode == 'ddp' else ''
        print(f'multi-GPU: {n} GPU(s) visible, mode {mode}{extra}')
    return mode



# ----------------------------------------------------------------------------- GPU-to-GPU copies
# Some machines (typically two GPUs on different CPU sockets) report direct GPU-to-GPU copies as
# supported but return corrupted data. A split model copies activations, gradients, labels and
# gradient norms between GPUs, so on such a machine everything goes through CPU memory instead.

_original_to = torch.Tensor.to


def gpu_copies_ok(n=None):
    """True if direct copies between every pair of visible GPUs return the right data."""
    n = n or torch.cuda.device_count()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a = torch.arange(1 << 16, device=f'cuda:{i}', dtype=torch.int64)
            b = _original_to(a, f'cuda:{j}')
            torch.cuda.synchronize(i); torch.cuda.synchronize(j)
            if not torch.equal(_original_to(b, 'cpu'), _original_to(a, 'cpu')):
                return False
    return True


def _should_route(src, dst):
    return (src.type == 'cuda' and dst.type == 'cuda'
            and (src.index if src.index is not None else torch.cuda.current_device())
            != (dst.index if dst.index is not None else torch.cuda.current_device()))


class _ViaHost(torch.autograd.Function):
    """Device copy staged through CPU memory, in both the forward and the backward pass."""
    @staticmethod
    def forward(ctx, x, device):
        ctx.src = x.device
        return _original_to(_original_to(x, 'cpu'), device)

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return None, None
        return _original_to(_original_to(grad, 'cpu'), ctx.src), None


_route_errors = set()


def _parse_target(args, kwargs):
    """(device, dtype, memory_format) of a Tensor.to(...) call; device is None if it does not move."""
    clean = {k: v for k, v in kwargs.items() if k in ('device', 'dtype', 'non_blocking', 'memory_format')}
    try:
        device, dtype, _, memory_format = torch._C._nn._parse_to(*args, **clean)
        return device, dtype, memory_format
    except Exception:
        return None, None, None   # unknown signature: leave the call to PyTorch


def _to_via_host(self, *args, **kwargs):
    device, dtype, memory_format = _parse_target(args, kwargs)
    if device is None or not _should_route(self.device, torch.device(device)):
        return _original_to(self, *args, **kwargs)
    device = torch.device(device)
    if self.requires_grad and torch.is_grad_enabled() and type(self) in (torch.Tensor, torch.nn.Parameter):
        moved = _ViaHost.apply(self, device)
    else:
        # No gradient needed. Also the path for parameter subclasses such as quantized weights,
        # whose own .to() wraps what this returns.
        moved = _original_to(_original_to(self, 'cpu'), device)
    # The rest of the call (dtype, layout, copy) is now a same-device operation.
    rest = {}
    if dtype is not None:
        rest['dtype'] = dtype
    if memory_format is not None:
        rest['memory_format'] = memory_format
    return _original_to(moved, **rest) if rest else moved


def route_copies_via_host(enable=True):
    torch.Tensor.to = _to_via_host if enable else _original_to


_route_after_load = False


def check_gpu_copies(install=True):
    """Find out whether direct GPU-to-GPU copies are broken (or SPLIT_VIA_HOST=1) and, if so, copy
    through CPU memory. install=False only records it; activate_copy_routing() then turns it on
    once the model is loaded (quantized loaders move their own parameter types around)."""
    global _route_after_load
    forced = os.environ.get('SPLIT_VIA_HOST')
    if forced == '0':
        return False
    broken = forced == '1' or not gpu_copies_ok()
    if broken:
        if install:
            route_copies_via_host(True)
        else:
            _route_after_load = True
        if is_main():
            print('multi-GPU: direct GPU-to-GPU copies return wrong data on this machine; copying '
                  'through CPU memory instead (slower at the split points, but correct)')
    return broken


def activate_copy_routing():
    if _route_after_load:
        route_copies_via_host(True)


def local_device_map():
    """Hugging Face device_map that puts the whole model on this process's GPU."""
    return {'': torch.cuda.current_device()}


def trainer_kwargs(mode):
    """Extra TrainingArguments for the mode."""
    if mode == 'ddp':
        # Frozen base: every trainable adapter parameter is used each step.
        return {'ddp_find_unused_parameters': False}
    return {}


def fix_gpu_count(args, mode):
    """In one process the Trainer wraps the model in nn.DataParallel when it sees several GPUs,
    which GCMP and CQ layers do not support. Outside --split-model that means: train on one GPU
    (use torchrun for data parallel)."""
    _ = args.device  # set up the devices first: that step would reset the GPU count afterwards
    if mode == 'split':
        # The model is spread over the GPUs; never let the Trainer add DataParallel on top.
        args._n_gpu = 1
    elif mode == 'single' and torch.cuda.device_count() > 1:
        args._n_gpu = 1
        print(f'multi-GPU: {torch.cuda.device_count()} GPUs visible but training on one; use torchrun '
              'for data parallel or --split-model to spread the model')
    return args


# ----------------------------------------------------------------------------- split model
def _block_list(model):
    """Name of the model's repeated-layer list (the ModuleList holding the most parameters)."""
    best, best_size = None, 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 1:
            size = sum(p.numel() for p in module.parameters())
            if size > best_size:
                best, best_size = name, size
    if best is None:
        raise ValueError('Could not find the model\'s layer list to split')
    return best


def split_device_map(model, n_gpus=None):
    """Place a (meta) model over n_gpus GPUs: {module name: GPU index}.

    The repeated layers are cut into contiguous groups of about equal size, one per GPU, in
    order. Everything outside them (embeddings, vision tower, final norm, output layer) goes on
    the first GPU, so the logits, labels and loss all live where the batch arrives (trainers
    divide the loss by a token count kept on the first GPU).
    Balanced by parameter count, so it holds for any dtype (e.g. CQ 4-bit layers).
    """
    n = max(1, int(n_gpus or torch.cuda.device_count()))
    blocks = _block_list(model)
    block_list = model.get_submodule(blocks)
    sizes = [sum(p.numel() for p in b.parameters()) for b in block_list]
    tensors = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    first = {}  # id(tensor) -> owner name of its first occurrence (tied weights)
    pre = post = 0
    seen_blocks = False
    owners = []
    for name, t in tensors:
        owner = name.rpartition('.')[0]
        if owner == blocks or owner.startswith(blocks + '.'):
            seen_blocks = True
            continue
        if id(t) in first:
            owners.append((owner, first[id(t)]))
            continue
        first[id(t)] = owner
        side = 'post' if seen_blocks else 'pre'
        owners.append((owner, side))
        if side == 'pre':
            pre += t.numel()
        else:
            post += t.numel()
    total = pre + sum(sizes) + post
    dmap, done = {}, pre + post         # GPU 0 starts with the embeddings and the output layer
    for i, size in enumerate(sizes):
        middle = done + size / 2
        dmap[f'{blocks}.{i}'] = min(n - 1, int(middle * n / total)) if total else 0
        done += size
    side_gpu = {'pre': 0, 'post': 0}
    resolved = {}
    for owner, where in owners:
        if where in side_gpu:
            resolved[owner] = side_gpu[where]
    for owner, where in owners:
        if where not in side_gpu:       # tied: same GPU as the first occurrence
            resolved[owner] = resolved[where]
    for owner, gpu in resolved.items():
        dmap[owner] = gpu
    return dmap


def device_for(name, dmap):
    """GPU of a module or tensor name under a device map (longest matching prefix)."""
    best = None
    for key, dev in dmap.items():
        if key == '' or name == key or name.startswith(key + '.'):
            if best is None or len(key) > len(best[0]):
                best = (key, dev)
    if best is None:
        raise KeyError(f'{name} is not covered by the device map')
    dev = best[1]
    return torch.device(f'cuda:{dev}') if isinstance(dev, int) else torch.device(dev)


def pin_layer_devices(model, dmap):
    """Run each placed block with its GPU as the current CUDA device.

    Custom CUDA operators without a device guard launch on the current device, so without this
    a layer on GPU 1 could launch its kernels on GPU 0. (Backward already runs on each GPU's own
    autograd thread.)
    """
    handles = []
    if os.environ.get('SPLIT_NO_PIN') == '1':   # debugging switch
        return handles
    for name, dev in dmap.items():
        if isinstance(dev, int):
            module = model.get_submodule(name) if name else model
            handles.append(module.register_forward_pre_hook(
                lambda _m, _args, _d=dev: torch.cuda.set_device(_d)))
    return handles


def mark_model_parallel(model, dmap):
    """Tell the Trainer the model is spread over GPUs (no DataParallel, no moving it)."""
    model.hf_device_map = dict(dmap)
    model.is_parallelizable = True
    model.model_parallel = True
    return model


def describe(dmap):
    counts = {}
    for dev in dmap.values():
        counts[dev] = counts.get(dev, 0) + 1
    return ', '.join(f'GPU {d}: {c} blocks' for d, c in sorted(counts.items(), key=lambda kv: str(kv[0])))


# ----------------------------------------------------------------------------- Hugging Face loading
def load_hf(name, *, dtype, mode, nf4=False, max_length=None, trust_remote_code=False):
    """Standard Hugging Face loading for the Unsloth trainers when Unsloth is not used.

    nf4: load in bitsandbytes NF4 (a prequantized NF4 checkpoint loads as is; a 16-bit one is
    quantized on load). Returns (model, tokenizer).
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None
    config = AutoConfig.from_pretrained(name, trust_remote_code=trust_remote_code)
    loaders = [AutoModelForCausalLM] + ([AutoModelForImageTextToText] if AutoModelForImageTextToText else [])
    kwargs = {'torch_dtype': dtype, 'trust_remote_code': trust_remote_code}
    if nf4 and getattr(config, 'quantization_config', None) is None:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True)
    errors = []
    model = None
    for cls in loaders:
        try:
            if mode == 'split':
                # Same size-balanced block split as the CQ trainer, computed on an empty model.
                from accelerate import init_empty_weights
                with init_empty_weights():
                    meta = cls.from_config(config, trust_remote_code=trust_remote_code)
                if hasattr(meta, 'tie_weights'):
                    meta.tie_weights()
                kwargs['device_map'] = split_device_map(meta)
                del meta
            else:
                kwargs['device_map'] = local_device_map()
            try:
                model = cls.from_pretrained(name, **kwargs)
            except RuntimeError as exc:
                if mode != 'split' or 'conversion' not in str(exc):
                    raise
                # Some quantized loads reject an explicit per-block map; let accelerate place the
                # model, then move the final norm and output layer to the first GPU.
                print(f'multi-GPU: explicit split rejected ({str(exc)[:120]}); using balanced placement')
                kwargs['device_map'] = 'balanced'
                model = cls.from_pretrained(name, **kwargs)
                _outputs_to_first_gpu(model)
            break
        except (ValueError, KeyError) as exc:
            errors.append(f'{cls.__name__}: {exc}')
    if model is None:
        raise ValueError(f'Could not load {name}: ' + '; '.join(errors))
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if max_length:
        tokenizer.model_max_length = max_length
    model.config.use_cache = False
    if mode == 'split':
        dmap = getattr(model, 'hf_device_map', None) or kwargs['device_map']
        if is_main():
            print(f'multi-GPU: model split as {describe(dmap)}')
        mark_model_parallel(model, dmap)
        pin_layer_devices(model, {k: v for k, v in dmap.items() if isinstance(v, int)})
        activate_copy_routing()
    return model, tokenizer



def _outputs_to_first_gpu(model):
    """Move the modules after the layer list (final norm, output layer) to GPU 0, so logits,
    labels and the token count used by the loss are all on the first GPU."""
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module
    dmap = dict(getattr(model, 'hf_device_map', {}) or {})
    blocks = _block_list(model)
    seen_blocks, post = False, []
    for name, _ in model.named_modules():
        if name == blocks or name.startswith(blocks + '.'):
            seen_blocks = True
        elif seen_blocks and name in dmap and dmap[name] != 0:
            post.append(name)
    for name in post:
        module = model.get_submodule(name)
        remove_hook_from_module(module, recurse=True)
        module.to('cpu').to('cuda:0')   # via CPU: direct GPU-to-GPU copies may be broken
        add_hook_to_module(module, AlignDevicesHook(execution_device=0, io_same_device=False))
        dmap[name] = 0
    model.hf_device_map = dmap
    if post and is_main():
        print(f'multi-GPU: moved {post} to GPU 0')

def attach_lora_hf(model, targets, *, rank, alpha, dropout=0.0, use_rslora=False, quantized=False, seed=42):
    """PEFT LoRA on the language-model projections (vision towers excluded)."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={'use_reentrant': False})
    towers = {'visual', 'vision', 'vision_tower', 'vision_model', 'audio', 'audio_tower', 'audio_model'}
    names = [n for n, m in model.named_modules()
             if n.split('.')[-1] in targets and towers.isdisjoint(n.split('.'))
             and (isinstance(m, torch.nn.Linear) or type(m).__name__ in ('Linear4bit', 'Linear8bitLt'))]
    if not names:
        raise RuntimeError(f'No target projections {targets} found for LoRA')
    torch.manual_seed(seed)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=names, bias='none', use_rslora=use_rslora,
                                             task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    return model
