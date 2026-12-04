"""CPU tests for Amazon Ergo and Inkling 2 Mini support, on tiny random models.

Needs a Transformers version with both architectures (5.25+); skipped otherwise.
"""
import os
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
ROOT = os.path.dirname(TRAINING)
sys.path.insert(0, TRAINING)
sys.path.insert(0, ROOT)

transformers = pytest.importorskip('transformers')
if not (hasattr(transformers, 'ErgoForCausalLM') and hasattr(transformers, 'AutoModelForMultimodalLM')):
    pytest.skip('Transformers without Ergo / Inkling 2 support', allow_module_level=True)
try:
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
except ImportError:
    pytest.skip('Transformers without inkling2_loop', allow_module_level=True)

import cq_experts  # noqa: E402
import model_presets  # noqa: E402


def tiny_ergo():
    cfg = transformers.ErgoConfig(
        vocab_size=512, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, intermediate_size=128, moe_intermediate_size=64, first_dense_intermediate_size=256,
        shared_intermediate_size=128, num_experts=8, num_experts_per_tok=2, local_attention_window=16,
        global_attention_every_n_layers=2, max_position_embeddings=256)
    torch.manual_seed(0)
    return transformers.ErgoForCausalLM(cfg)


def tiny_inkling():
    cfg = Inkling2LoopConfig()
    for k, v in dict(vocab_size=512, unpadded_vocab_size=500, hidden_size=128, num_hidden_layers=6,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=32, swa_num_attention_heads=4,
                     swa_num_key_value_heads=2, swa_head_dim=32, sliding_window_size=16, rel_extent=16,
                     moe_intermediate_size=64, n_routed_experts=8, num_experts_per_tok=2,
                     n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=4,
                     loop_num_passes=2, loop_gate_rank=8, max_position_embeddings=256,
                     layer_types=['hybrid_sliding', 'hybrid'] * 3).items():
        setattr(cfg.text_config, k, v)
    for k, v in dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                     text_hidden_size=128, projection_hidden_dim=128).items():
        if hasattr(cfg.vision_config, k):
            setattr(cfg.vision_config, k, v)
    torch.manual_seed(0)
    return transformers.AutoModelForMultimodalLM.from_config(cfg)


MODELS = {'ergo': tiny_ergo, 'inkling2_loop': tiny_inkling}


@pytest.mark.parametrize('model_type', sorted(MODELS))
def test_default_targets_select_language_projections(model_type):
    model = MODELS[model_type]()
    names = model_presets.target_module_names(model, model_presets.default_targets(model_type))
    assert names
    assert not any(t in n for n in names for t in ('vision', 'gate.linear', 'lm_head', 'embed', 'message_gate'))
    if model_type == 'inkling2_loop':
        assert all(n.endswith('.linear') for n in names)


def test_dotted_and_leaf_target_matching():
    assert model_presets.matches('model.layers.0.self_attn.q_proj.linear', ['q_proj.linear'])
    assert not model_presets.matches('model.layers.0.mlp.gate.linear', ['q_proj.linear'])
    assert model_presets.matches('model.layers.0.self_attn.q_proj', ['q_proj'])
    assert not model_presets.matches('model.vision_tower.layers.0.q_proj', ['q_proj'])
    assert model_presets.matches('model.vision_tower.layers.0.q_proj', ['q_proj'], skip_towers=False)
    assert model_presets.parse_targets('auto', 'ergo') == model_presets.PRESETS['ergo']['targets']
    assert model_presets.parse_targets('a,b', 'ergo') == ['a', 'b']


@pytest.mark.parametrize('model_type', sorted(MODELS))
def test_lora_trains_on_defaults(model_type):
    import multi_gpu
    model = MODELS[model_type]()
    lm = multi_gpu.attach_lora_hf(model, model_presets.default_targets(model_type), rank=4, alpha=4)
    ids = torch.randint(0, 400, (1, 10))
    lm(input_ids=ids, labels=ids).loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lm.parameters())


@pytest.mark.parametrize('model_type', sorted(MODELS))
def test_cq_expert_bank_matches_transformers(model_type):
    """The CQ expert bridge with exact (dense) per-expert layers reproduces the original
    model, and passes gradients to the input."""
    model = MODELS[model_type]().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if '.experts.' in n and p.dim() == 3:
                p.normal_(0, 0.05)
    ids = torch.randint(0, 400, (2, 9))
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    params = {n: p for n, p in model.named_parameters() if p.dim() == 3 and '.experts.' in n}
    groups = {n: {e: f'{n}.expert_{e:04d}' for e in range(p.shape[0])} for n, p in params.items()}
    in_out = model_type == 'ergo'   # Ergo stores experts [E, in, out]

    def make_linear(record, module_name):
        src, _, eid = record.rpartition('.expert_')
        w = params[src][int(eid)].detach()
        w = w.t() if in_out else w
        layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        layer.weight.data.copy_(w)
        return layer

    replaced = cq_experts.install(model, groups, make_linear)
    assert replaced == set(params)
    with torch.no_grad():
        got = model(input_ids=ids).logits
    assert (got - ref).abs().max().item() < 1e-4
    model.requires_grad_(False)
    x = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    model(inputs_embeds=x).logits.float().pow(2).mean().backward()
    assert x.grad.norm() > 0


def test_split_expert_records():
    index = {'format': 'cq_safetensors_shards_v1', 'layers': {
        'model.layers.1.mlp.experts.up_proj.expert_0001': {'meta': {'slice_index': 1, 'matrix_shape': [64, 128],
                                                                   'source_state_key': 'model.layers.1.mlp.experts.up_proj'}},
        'model.layers.1.self_attn.qkv_proj': {'meta': {'matrix_shape': [256, 128]}}}}
    rest, groups = cq_experts.split_expert_records(index)
    assert list(rest['layers']) == ['model.layers.1.self_attn.qkv_proj']
    assert groups == {'model.layers.1.mlp.experts.up_proj': {1: 'model.layers.1.mlp.experts.up_proj.expert_0001'}}
    assert cq_experts.is_replaced('model.layers.1.mlp.experts.up_proj', {'model.layers.1.mlp.experts.up_proj'})
    assert cq_experts.is_replaced('model.layers.1.mlp.experts.up_proj.expert_0003.weight',
                                  {'model.layers.1.mlp.experts.up_proj'})


@pytest.fixture(scope='module')
def checkpoints(tmp_path_factory):
    """Each tiny model saved in its released (original) layout and converted to BF16."""
    root = tmp_path_factory.mktemp('ckpt')
    out = {}
    for name, make in MODELS.items():
        model = make().to(torch.bfloat16)
        orig = root / f'{name}-orig'
        model.save_pretrained(orig, save_original_format=True)
        conv = root / f'{name}-bf16'
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'convert_to_bf16.py'), str(orig), str(conv)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        out[name] = (model, orig, conv, r.stdout)
    return out


def test_ergo_converts_by_streaming(checkpoints):
    model, _, conv, log = checkpoints['ergo']
    assert 'tensors in BF16' in log and '[1/1]' in log   # streamed, shard by shard
    reloaded = transformers.ErgoForCausalLM.from_pretrained(conv, dtype=torch.float32)
    ids = torch.randint(0, 400, (1, 10))
    with torch.no_grad():
        diff = (reloaded(input_ids=ids).logits - model.float()(input_ids=ids).logits).abs().max().item()
    assert diff < 1e-3


def test_inkling_converts_by_full_load(checkpoints):
    model, _, conv, log = checkpoints['inkling2_loop']
    assert 'parameters in BF16' in log
    reloaded = transformers.AutoModelForMultimodalLM.from_pretrained(conv, dtype=torch.float32)
    ids = torch.randint(0, 400, (1, 10))
    with torch.no_grad():
        diff = (reloaded(input_ids=ids).logits - model.float()(input_ids=ids).logits).abs().max().item()
    assert diff < 1e-3


@pytest.mark.parametrize('name', ['ergo', 'inkling2_loop'])
def test_quantizer_targets_and_orientation(checkpoints, name):
    from lib.utils import cq_quantizer as Q
    from lib.utils import model_layouts
    _, _, conv, _ = checkpoints[name]
    state = Q.StreamingSafeTensorState(str(conv))
    excludes = ['lm_head', 'embed', 'embedding', 'norm', 'ln_f', 'layernorm'] + model_layouts.extra_excludes(name)
    targets = Q.discover_native_vllm_quantization_targets_from_state(state, excludes, verbose=False, model_type=name)
    names = {t.target_name.split('.expert_')[0] for t in targets}
    assert not any(x in n for n in names for x in ('gate.linear', '.mlp.gate', 'vision', 'message_gate', 'lm_head'))
    experts = [t for t in targets if t.slice_index is not None]
    assert experts, 'no routed-expert targets'
    for t in experts:
        w = Q._get_target_weight_from_state(state, t, device='cpu', dtype=torch.float32)
        src = state.get_tensor(t.state_key, device='cpu', dtype=None)[t.slice_index].float()
        assert tuple(w.shape) == tuple(t.matrix_shape)
        assert torch.equal(w, src.t() if t.transpose_source else src)
    if name == 'ergo':
        up = next(t for t in experts if t.target_name.endswith('experts.up_proj.expert_0000'))
        assert up.transpose_source and up.matrix_shape == (64, 128)     # [out=I, in=H]
    else:
        gu = next(t for t in experts if 'gate_up_proj' in t.target_name)
        assert not gu.transpose_source and gu.matrix_shape == (128, 128)  # [2I, H]


@pytest.mark.parametrize('model_type', sorted(MODELS))
def test_rejected_experts_run_in_full_precision(model_type):
    """Experts without a CQ record (rejected by the quantizer) come from full-precision fallbacks,
    stored as the checkpoint stores them; the model output is unchanged."""
    model = MODELS[model_type]().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if '.experts.' in n and p.dim() == 3:
                p.normal_(0, 0.05)
    ids = torch.randint(0, 400, (2, 9))
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    params = {n: p for n, p in model.named_parameters() if p.dim() == 3 and '.experts.' in n}
    in_out = model_type == 'ergo'
    rejected = {1, 4}
    groups = {n: {e: f'{n}.expert_{e:04d}' for e in range(p.shape[0]) if e not in rejected}
              for n, p in params.items()}
    # what the build writes to the residual checkpoint for rejected experts: the stored slice
    fallback_names = [f'{n}.expert_{e:04d}.weight' for n in params for e in rejected]
    keys = cq_experts.fallback_keys(fallback_names, set(params))
    fallback = {}
    for key, (src, eid) in keys.items():
        fallback.setdefault(src, {})[eid] = params[src][eid].detach().clone()

    def make_linear(record, module_name):
        src, _, eid = record.rpartition('.expert_')
        w = params[src][int(eid)].detach()
        w = w.t() if in_out else w
        layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        layer.weight.data.copy_(w)
        return layer

    cq_experts.install(model, groups, make_linear, fallback=fallback, dtype=torch.float32)
    assert cq_experts.install.dense_count == len(params) * len(rejected)
    with torch.no_grad():
        got = model(input_ids=ids).logits
    assert (got - ref).abs().max().item() < 1e-4


def test_missing_expert_without_fallback_is_an_error():
    model = tiny_ergo()
    params = {n: p for n, p in model.named_parameters() if p.dim() == 3 and '.experts.' in n}
    groups = {n: {e: f'{n}.expert_{e:04d}' for e in range(p.shape[0]) if e != 2} for n, p in params.items()}
    with pytest.raises(ValueError, match='neither a CQ record nor a full-precision fallback'):
        cq_experts.plan_banks(model, groups, {})
