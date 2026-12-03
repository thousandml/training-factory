# cq-quant 0.4.1

ThousandML CQ integration for vLLM. GGUF is not supported.

The integration layer is visible Python source, while the sensitive runtime
operator metadata/bridge and authenticated CUDA implementation are distributed
as compiled Linux extension modules.

Install a customer source bundle with:

```bash
pip install .
```

Then serve normally:

```bash
vllm serve thousandml/Llama-3.1-8B-Instruct-CQ-4bit --quantization cq
```

Serve fine-tuned GCMP adapters on the same base, chosen per request by model name:

```bash
CQ_GCMP_ADAPTERS="support=/adapters/support,sql=/adapters/sql" \
  vllm serve thousandml/Llama-3.1-8B-Instruct-CQ-4bit --quantization cq
# request: {"model": "sql", "messages": [...]}
```

One adapter for every request: `CQ_GCMP_ADAPTER=/adapters/support`.
