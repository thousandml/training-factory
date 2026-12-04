"""CPU tests for multi_gpu.py (no GPUs needed): launch decisions, balanced split placement, device lookup."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multi_gpu  # noqa: E402


@pytest.fixture
def env(monkeypatch):
    for k in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK'):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_unsloth_decision(env):
    assert multi_gpu.use_unsloth(['train.py'])
    assert not multi_gpu.use_unsloth(['train.py', '--split-model'])
    assert not multi_gpu.use_unsloth(['train.py', '--loader', 'hf'])
    assert not multi_gpu.use_unsloth(['train.py', '--loader=hf'])
    with pytest.raises(ValueError):
        multi_gpu.use_unsloth(['train.py', '--split-model', '--loader', 'unsloth'])
    env.setenv('WORLD_SIZE', '4')
    assert not multi_gpu.use_unsloth(['train.py'])                      # torchrun: Hugging Face by default
    assert multi_gpu.use_unsloth(['train.py', '--loader', 'unsloth'])   # opt in


def test_main_process(env):
    assert multi_gpu.is_main()
    env.setenv('RANK', '2')
    assert not multi_gpu.is_main()


def tiny_llama(layers=8):
    from accelerate import init_empty_weights
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    with init_empty_weights():
        return LlamaForCausalLM(cfg)


@pytest.mark.parametrize('n', [2, 4])
def test_split_is_balanced_and_ordered(n):
    model = tiny_llama(8)
    dmap = multi_gpu.split_device_map(model, n_gpus=n)
    assert set(dmap.values()) == set(range(n)), dmap
    layer_gpus = [multi_gpu.device_for(f'model.layers.{i}.self_attn.q_proj', dmap).index for i in range(8)]
    assert layer_gpus == sorted(layer_gpus)                      # blocks in order, GPU by GPU
    # balanced by size: GPU totals differ by at most about one block plus the output layer
    totals = [0] * n
    for name, p in model.named_parameters():
        totals[multi_gpu.device_for(name, dmap).index] += p.numel()
    block = sum(p.numel() for p in model.model.layers[0].parameters())
    assert max(totals) - min(totals) <= block + model.lm_head.weight.numel(), totals
    assert multi_gpu.device_for('model.embed_tokens.weight', dmap).index == 0
    assert multi_gpu.device_for('lm_head.weight', dmap).index == 0
    # every parameter is covered
    for name, _ in model.named_parameters():
        multi_gpu.device_for(name, dmap)


def test_device_for_longest_prefix():
    dmap = {'model.layers.1': 1, 'model.layers.10': 2, '': 0}
    assert multi_gpu.device_for('model.layers.10.mlp', dmap) == torch.device('cuda:2')
    assert multi_gpu.device_for('model.layers.1.mlp', dmap) == torch.device('cuda:1')
    assert multi_gpu.device_for('model.norm', dmap) == torch.device('cuda:0')
    with pytest.raises(KeyError):
        multi_gpu.device_for('x', {'model': 0})


def test_mark_model_parallel_and_trainer_kwargs():
    m = torch.nn.Linear(2, 2)
    multi_gpu.mark_model_parallel(m, {'': 0})
    assert m.model_parallel and m.is_parallelizable and m.hf_device_map == {'': 0}
    assert multi_gpu.trainer_kwargs('ddp') == {'ddp_find_unused_parameters': False}
    assert multi_gpu.trainer_kwargs('split') == {}


def test_pin_layer_devices_registers_hooks():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    handles = multi_gpu.pin_layer_devices(model, {'0': 0, '1': 1})
    assert len(handles) == 2
    for h in handles:
        h.remove()


def test_split_tied_embeddings_and_bigger_model():
    from accelerate import init_empty_weights
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=32000, hidden_size=512, intermediate_size=2048, num_hidden_layers=32,
                      num_attention_heads=8, num_key_value_heads=8, tie_word_embeddings=True)
    with init_empty_weights():
        model = LlamaForCausalLM(cfg)
    model.tie_weights()   # as model_factory.causal_lm_skeleton does
    assert model.lm_head.weight is model.model.embed_tokens.weight
    dmap = multi_gpu.split_device_map(model, n_gpus=4)
    gpus = [dmap[f'model.layers.{i}'] for i in range(32)]
    counts = [gpus.count(g) for g in range(4)]
    assert gpus == sorted(gpus) and min(counts) >= 4, counts  # GPU 0 also holds the embeddings
    assert dmap['lm_head'] == dmap['model.embed_tokens'] == 0   # tied output stays with embeddings
    assert dmap['model.norm'] == 0
    print('layers per GPU:', counts)


def test_copies_via_host_keep_values_and_gradients(monkeypatch):
    # Route CPU->CPU copies through the host path to exercise it without GPUs.
    monkeypatch.setattr(multi_gpu, '_should_route', lambda src, dst: True)
    multi_gpu.route_copies_via_host(True)
    try:
        x = torch.randn(4, 3, requires_grad=True)
        y = x.to('cpu', torch.float64)
        assert y.dtype == torch.float64 and torch.equal(y.float(), x.detach())
        (y * 2).sum().backward()
        assert torch.equal(x.grad, torch.full_like(x, 2.0))
        z = torch.arange(5).to(device='cpu')
        assert torch.equal(z, torch.arange(5))
    finally:
        multi_gpu.route_copies_via_host(False)
    assert torch.Tensor.to is multi_gpu._original_to


def test_copies_via_host_without_grad_and_subclasses(monkeypatch):
    monkeypatch.setattr(multi_gpu, '_should_route', lambda src, dst: True)
    multi_gpu.route_copies_via_host(True)
    try:
        x = torch.arange(6, dtype=torch.float32)
        assert torch.equal(x.to('cpu', torch.float16), x.half())
        assert x.to('cpu', torch.float64, False).dtype == torch.float64
        assert x.to(torch.zeros(1, dtype=torch.int64)).dtype == torch.int64
        assert x.to(device='cpu', dtype=torch.bfloat16, copy=True).dtype == torch.bfloat16
        p = torch.nn.Parameter(torch.ones(3), requires_grad=False)
        assert torch.equal(p.to('cpu'), torch.ones(3))

        class Sub(torch.nn.Parameter):        # like a quantized weight type
            pass
        s = Sub(torch.ones(2), requires_grad=False)
        assert torch.equal(s.to('cpu'), torch.ones(2))
        m = torch.nn.Linear(2, 2).to('cpu')   # Module.to goes through Tensor.to
        assert isinstance(m.weight, torch.nn.Parameter)
    finally:
        multi_gpu.route_copies_via_host(False)
