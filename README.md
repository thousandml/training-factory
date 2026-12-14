# Training Factory

**GCMP is a drop-in replacement for LoRA. It matches LoRA's accuracy with 14–55× fewer trainable parameters, and one GPU can serve 256 GCMP adapters as fast as it serves one.**

[Website](https://www.thousandml.com) · [Models](https://huggingface.co/thousandml) · [Issues](https://github.com/thousandml/training-factory/issues)

<a href="https://www.nvidia.com/en-us/startups/"><img src="docs/assets/nvidia-inception-program-badge-rgb-for-screen.svg" alt="NVIDIA Inception Program" height="72"></a>

**ThousandML is a member of the NVIDIA Inception program.**

> **Source-available, not open source.** The integrations, scripts and tools here are readable
> Python, but the GCMP and CQ cores and the license check are compiled binaries, so you are running
> code you can't read. [Compiled components](docs/COMPILED_COMPONENTS.md) lists every binary, the one
> network request they make (the license check, which sends no data, prompts or models), and how
> to check the files' checksums and network traffic yourself. Free during early access; see
> [LICENSE.md](LICENSE.md).

Training Factory fine-tunes open LLMs on your own GPUs, starting from the data you already have. It has five parts:

- **GCMP adapters.** 2.9M trainable parameters for a 27B model, where LoRA r=32 needs ~159M. Adapter files are ~5.8 MB for GCMP vs ~319 MB for LoRA r=32, both in bf16 (55× smaller). GCMP works on full-precision (BF16/FP16) models and on 4-bit bases.
- **CQ 4-bit quantization** (optional). It needs no calibration data. On Qwen3.8-27B, the CQ base matches the full-precision model on all 9 benchmarks we ran, in an 18 GB checkpoint.
- **vLLM serving.** One base model serves many GCMP adapters, on a CQ 4-bit base or a full-precision (BF16/FP16) one. Each request picks its adapter, and requests for different adapters share a batch.
- **Data preparation.** `thousandml data` turns raw exports into training files on your own machine: help-desk tickets (Zendesk, Intercom or any CSV), chat logs, Slack, email, WhatsApp, call transcripts, PDFs and Word documents, spreadsheets, databases and image folders. It masks personal data, checks every row, splits train and eval, and estimates the GPU cost before you train. See [Prepare your data](#prepare-your-data).
- **The `thousandml` CLI.** One command trains an adapter on a GPU in your own cloud account (RunPod, AWS, GCP, Azure, Lambda, Kubernetes and others), and one more serves it behind an OpenAI-compatible endpoint. Your data and adapters never leave your account.

## GCMP at a glance (Qwen3.8-27B)

| | GCMP | LoRA r=32 | LoRA r=8 |
|---|---:|---:|---:|
| Trainable parameters | **2.9M** | ~159M | ~40M |
| Adapter file (bf16)¹ | **~5.8 MB** | ~319 MB | ~80 MB |
| BF16 base: benchmark accuracy | tied | tied | tied |
| BF16 base: held-out answer loss ↓ | **1.471** | 1.480 | 1.555 |
| NF4 base: GSM8K | **83.3** | 79.3 | – |
| 256 adapters on one A40 (CQ base): output tok/s | **~84** (same as 1 adapter) | can't start (host RAM) | 59.5 default, 74.4 tuned |
| 256 adapters on one 80 GB GPU (BF16 base): output tok/s | **665** | – | 329 default, 441 tuned |
| Swap one tenant for a new one, p50 | **0.43 s** | – | 5.4 s |
| p99 time to first token, 256 tenants, long-tail traffic | **1.2 s** | – | 91 s |

¹ The 14–55× is trainable parameters; file sizes follow it at the same dtype. Our trainers saved both GCMP and the Unsloth LoRA in fp32 (11.6 MB vs ~637 MB), and both are half that in bf16 (5.8 MB vs ~319 MB). Storing GCMP in bf16 costs nothing: held-out answer loss is identical to the fp32 file on CQ (1.5033 vs 1.5033) and NF4 (1.4582 vs 1.4582). New GCMP adapters are saved in bf16 by default (`--save-dtype`); convert older fp32 ones with `python training/to_bf16.py <adapter_dir> <output_dir>`.

Each row is explained, with significance tests, in [Results](#results). [Reproduce the benchmarks](#reproduce-the-benchmarks) has every command.

## Quick start

There are three ways to start. Pick one:

| | You need | Good for |
|---|---|---|
| [**A. Your own cloud, one command**](#a-your-own-cloud-with-the-thousandml-cli) | a cloud account (RunPod, AWS, GCP, ...); no GPU of your own | trying it in minutes, training and serving without setting up a machine |
| [**B. Docker**](#b-docker) | an NVIDIA GPU and Docker | serving a CQ model with no installation |
| [**C. Install on your machine**](#c-install-on-your-machine) | an NVIDIA GPU, Linux or WSL2 | full control, the benchmarks, your own scripts |

### A. Your own cloud with the `thousandml` CLI

The CLI runs on your laptop (Linux, macOS or WSL2; no GPU needed). It starts a GPU in your cloud account with [SkyPilot](https://github.com/skypilot-org/skypilot), runs the job inside our image, and stops the machine when you tell it to. ThousandML never sees your data, your adapters or your credentials.

```bash
python3 -m venv ~/venv-tml && source ~/venv-tml/bin/activate
pip install "thousandml[runpod]"                 # or [aws], [gcp], [azure], [kubernetes]
thousandml check                                  # shows which clouds your credentials can use
```

If your data is still a raw export (tickets, chats, email, documents), turn it into a training file first. This runs on your laptop and nothing is uploaded:

```bash
pip install "thousandml[data]"
thousandml data inspect ./exports/                         # what is it? suggested recipe + three converted examples
thousandml data convert ./exports/ --out all.jsonl         # asks before writing
thousandml data redact all.jsonl --out clean.jsonl         # mask emails, phones, card numbers, keys
thousandml data check clean.jsonl --model Qwen/Qwen3-8B    # schema, duplicates, lengths, chat-template preview
thousandml data split clean.jsonl --out .                  # train.jsonl + eval.jsonl, no overlap
```

Details in [Prepare your data](#prepare-your-data). Then train a GCMP adapter on it (JSONL, `{"text": ...}` or `{"messages": [...]}` per line):

```bash
thousandml train my-first --model Qwen/Qwen3-8B --data ./train.jsonl --output ./adapters \
  --max-steps 200 --cloud runpod --gpus A40:1 --disk 100
rsync -Pavz my-first:/outputs/my-first ./adapters/      # copy the adapter home (it's a few MB)
thousandml down my-first                               # stop the GPU
```

Serve it behind an OpenAI-compatible endpoint, then call it with the adapter's name:

```bash
thousandml serve my-api --model Qwen/Qwen3-8B --adapters ./adapters --cloud runpod --gpus A40:1 --disk 100 --single
URL=$(sky status --endpoint 8000 my-api)
curl -s $URL/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "my-first", "messages": [{"role": "user", "content": "Hi"}]}'
thousandml down my-api
```

The CLI picks the CQ 4-bit base automatically when `thousandml/<model>-CQ-4bit` exists, and NF4 otherwise. `"model": "base"` answers with no adapter. With a bucket (`--output s3://...`), training stops the machine on its own and the adapter lands in the bucket.

**Tested end to end on RunPod** (one A40 48 GB, Qwen3-8B, CQ 4-bit base, GCMP, 20 steps on a 50-row file):

| Step | Result |
|---|---|
| `thousandml train` to a running GPU | about 6 min, mostly pulling the image onto a fresh machine; about a minute when you reuse the machine |
| Training, 20 steps (batch 1 × 4) | 58 s, 2.6 s/step, loss 4.73 → 0.83 |
| Peak GPU memory in training | 6.8 GiB |
| Adapter | 2.9 MB, 1.4M trainable parameters over 252 projections |
| `thousandml serve` | base and adapter behind one endpoint, model loads in 3 s (5.9 GiB) |

All flags, buckets, autoscaling and the full option list: [docs/CLOUD.md](docs/CLOUD.md).

### B. Docker

Serve any CQ model with vLLM, with nothing installed but Docker and the NVIDIA Container Toolkit:

```bash
docker run --rm --gpus all -p 8000:8000 -e HF_TOKEN="$HF_TOKEN" \
  docker.io/thousandml/cq:4bit-main \
  vllm serve thousandml/Qwen3.8-27B-CQ-4bit --quantization cq
```

On WSL2, add `-e VLLM_WSL2_ENABLE_PIN_MEMORY=1`. Models vLLM can't serve yet (Qwen4, Ergo, Inkling 2 Mini) run through Transformers in a second image:

```bash
docker run --rm --gpus all -p 8000:8000 -e HF_TOKEN="$HF_TOKEN" -v cq-models:/models \
  thousandml/cq:4bit-hf serve-cq thousandml/Qwen4-35B-A3B-CQ-4bit
```

| Image | What's inside |
|---|---|
| `thousandml/cq:4bit-main` | vLLM with the CQ plugin and GCMP serving |
| `thousandml/cq:4bit-hf` | Transformers serving (`serve-cq MODEL`), for architectures vLLM doesn't run yet |
| `thousandml/training-factory:latest` | everything: training (CQ, NF4, BF16), GCMP, vLLM. The CLI runs this one |

### C. Install on your machine

**Requirements:** Linux x86-64 or WSL2, an NVIDIA GPU, Conda and Python 3.12. The native kernels ship compiled and need a ThousandML license check. It's free during early access.

```bash
git clone https://github.com/thousandml/training-factory.git
cd training-factory
./install.sh

hf download thousandml/Qwen3.8-27B-CQ-4bit --local-dir ./models/Qwen3.8-27B-CQ-4bit
```

**Train a GCMP adapter** on the CQ base (fits a 48 GB GPU):

```bash
python training/train.py \
  --model ./models/Qwen3.8-27B-CQ-4bit \
  --data train.jsonl \
  --output ./outputs/my-gcmp \
  --kernel-module cq.cq_kernels \
  --adapter gcmp
```

**Serve it:**

```bash
CQ_GCMP_ADAPTER=./outputs/my-gcmp \
vllm serve ./models/Qwen3.8-27B-CQ-4bit --quantization cq --max-model-len 8192
```

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "./models/Qwen3.8-27B-CQ-4bit",
  "messages": [{"role": "user", "content": "Explain fine-tuning in one sentence."}],
  "max_tokens": 128,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

**No quantization.** GCMP doesn't need CQ. To train on the original 16-bit model (27B needs an 80 GB GPU):

```bash
python training/train_unsloth_16bit_gcmp.py \
  --model Qwen/Qwen3.8-27B --dtype bfloat16 \
  --train-data train.jsonl --output ./outputs/my-gcmp-bf16
```

Serve it with plain vLLM, no `--quantization` flag:

```bash
CQ_GCMP_ADAPTER=./outputs/my-gcmp-bf16/final_adapter \
vllm serve Qwen/Qwen3.8-27B --max-model-len 8192 --max-num-batched-tokens 4096
```

**Several GPUs.** All three trainers (CQ, 16-bit and NF4) support two multi-GPU modes:

```bash
# Data parallel: the model fits on one GPU; each GPU trains on different batches (faster).
torchrun --nproc_per_node=4 training/train.py --model ./models/Qwen3.8-27B-CQ-4bit \
  --data train.jsonl --output ./outputs/my-gcmp --kernel-module cq.cq_kernels --adapter gcmp

# Split model: the model is too big for one GPU; its layers are spread over all visible GPUs.
python training/train_unsloth_16bit_gcmp.py --split-model \
  --model Qwen/Qwen3.8-27B --dtype bfloat16 --train-data train.jsonl --output ./outputs/my-gcmp-bf16
```

In data parallel the effective batch is batch size × gradient accumulation × number of GPUs, so
lower `--grad-accum` to keep the same batch as on one GPU. The 16-bit and NF4 trainers use Unsloth
on one GPU, and standard Hugging Face loading with `--split-model` or `torchrun` (Unsloth runs one
GPU per process), so per-GPU speed is lower in those modes. `--loader unsloth` tries Unsloth under
`torchrun`. With `--split-model` the GPUs take turns, so it lets you train bigger models, not train
faster.

## Prepare your data

Most fine-tuning projects stall before training starts. Company data arrives as help-desk exports, email archives, Slack folders, call transcripts, PDFs and spreadsheets, and someone has to turn it into clean training examples. `thousandml data` does that work as software, on your own machine or in your own cloud account.

**ThousandML never sees your data.** Every command runs where you run it. Text leaves your machine only if you point a command at a model endpoint with `--endpoint`, and that is an endpoint you run (for example `thousandml serve` in your account, or a local vLLM). When you need help from us, send the output of `thousandml data report`: counts and histograms only, no example text.

```bash
pip install "thousandml[data]"     # Excel, Parquet, PDF, databases, buckets. The rest needs only the standard library
```

### The pipeline

```
ingest  ->  inspect  ->  convert  ->  redact  ->  check  ->  split  ->  estimate  ->  thousandml train
                                         \-> report (share this, not the data)
```

```bash
thousandml data ingest  s3://acme-ml/exports/zendesk.zip --out raw/   # copy, download, unzip, or a SQL query
thousandml data inspect raw/                                          # detect the format, suggest a recipe, preview
thousandml data convert raw/ --out data/all.jsonl                     # run it; settings saved to data/all.mapping.yaml
thousandml data redact  data/all.jsonl --out data/clean.jsonl
thousandml data check   data/clean.jsonl --model Qwen/Qwen3-8B --max-length 2048
thousandml data split   data/clean.jsonl --out data/
thousandml data estimate data/train.jsonl --model Qwen/Qwen3-8B --gpu A40 --epochs 2
thousandml train support-v1 --model Qwen/Qwen3-8B --data data/train.jsonl --eval-data data/eval.jsonl \
  --output s3://acme-ml/adapters --cloud aws --gpus A10G:1
```

`inspect` shows the columns, the author values and speakers it found, the recipe it suggests and three converted examples, then prints the exact `convert` command. `convert` shows a preview and asks before writing.

### What it reads

| Your data | Recipe | What you set |
|---|---|---|
| A table with question and answer columns (CSV, Excel, JSON, JSONL, Parquet, SQL) | `qa-pairs`, `faq` | `--map prompt=question,response=answer`. A field can be a template: `--map 'prompt={subject}\n\n{body}'` |
| Labeled text (intents, routing, sentiment, categories) | `classification` | `--map text=utterance,label=intent` |
| Help-desk or chat export, one row per message | `support-tickets` | thread, time, author and text columns, and which authors are agents (`role_map`) |
| Zendesk ticket export | `zendesk` | nothing: requester = user, agents = assistant, internal notes skipped, solved tickets only |
| Intercom conversations export | `intercom` | nothing: notes and events skipped |
| Chat logs with a list of messages per conversation | `chat-logs`, `sharegpt` | field names, if they differ |
| Slack workspace export | `slack` | `--set assistant_users=[U02ABC,jane]`; each thread becomes a conversation |
| Email (.mbox, .eml) | `email-threads` | `--set assistant_addresses=["@acme.com"]`; quoted history and signatures removed |
| WhatsApp "Export chat" files | `whatsapp` | `--set assistant_names=["Acme Support"]` |
| Call or meeting transcripts (.vtt, .srt, .txt) | `call-transcripts` | which speakers are agents, if not labeled |
| Documents (PDF, Word, PowerPoint, HTML, Markdown) | `docs-to-text` | nothing: text chunks for continued training |
| Documents, as chat examples | `docs-to-qa` | `--endpoint`: a model you run writes grounded Q&A pairs |
| Images for image adapters | `image-folder` | captions from `.txt` files, one fixed caption, or auto-captions from a vision model you run |

`thousandml data recipes` lists them. `thousandml data recipes support-tickets > my.yaml` prints one to edit; use it with `--recipe my.yaml`. `--set` changes any setting, for example `--set 'where={status: [solved, closed]}'` to keep only solved tickets, and `--system "You are Acme support."` adds a system prompt to every example.

Every conversation is cleaned the same way: consecutive messages from one side are merged, bot and internal messages dropped, and the example ends on an agent reply. Conversations without a real exchange and exact duplicates are removed, and `convert` prints how many and why. Every run saves its settings next to the output, so next month's export goes through the same steps with `--mapping data/all.mapping.yaml`.

### The commands

| Command | What it does |
|---|---|
| `ingest` | Copies a file or folder, downloads from `s3://`, `gs://`, `az://` or `https://`, unzips archives, or runs `--query` on a database (`sqlite:///` built in; Postgres, MySQL and others through SQLAlchemy) |
| `inspect` | Detects the format and suggests a recipe, with a preview |
| `convert` | Writes chat (`{"messages"}`), plain text for continued training (`--to text`), or prompt + response as one text for base models (`--to completion`) |
| `synth` | Q&A examples from documents, written by a model you run |
| `redact` | Masks emails, phone numbers, card numbers (checksum-verified), IBANs, US SSNs, IP addresses and API keys; `--names` adds person names and places (`pip install "thousandml[pii]"`); `--pattern` adds your own rules |
| `check` | Validates every row, flags duplicates, examples that end on a user message and rows over `--max-length`; with `--model` it counts real tokens and shows examples in the model's chat template |
| `split` | Train and eval files with no duplicate and no question in both |
| `estimate` | Steps, training tokens, hours and GPU cost for a model and GPU type (rough, about ±2×) |
| `report` | JSON + HTML summary with no example text, safe to share |

Everything, including the privacy model and the settings of each recipe: [docs/DATA.md](docs/DATA.md).

## Results

### Setup

All accuracy results use the same model, data, evaluation code, prompts and questions. Differences come only from the base model and the adapter.

| | |
|---|---|
| Model | Qwen3.8-27B |
| Bases | BF16 (no quantization); NF4 (bitsandbytes, Unsloth's prequantized checkpoint); CQ 4-bit |
| Adapters | GCMP; LoRA r=32; LoRA r=8; VeRA r=256. All of them adapt the same 7 projections: q, k, v, o, gate, up and down |
| Training | Alpaca, 500 steps, batch 2 × gradient accumulation 4, length 512, LR 2e-5, seed 42 |
| Trainers | Unsloth for BF16 and NF4; Training Factory for CQ |
| Benchmarks | lm-evaluation-harness, greedy decoding, thinking off. GSM8K 300 questions, IFEval 200, SQuAD / ARC-Challenge / WinoGrande / BoolQ 500 each, HellaSwag 1,000, MMLU 1,140, TruthfulQA MC2 817 |
| Loss | Per-token loss on 2,600 held-out Alpaca rows, with the same tokenizer and formula for every case. *Answer loss* counts response tokens only |
| Statistics | Paired exact McNemar test per benchmark; paired bootstrap 95% CI for losses. At these sample sizes, differences of about 5 points are detectable and differences of 1 point are not |

### 1. GCMP vs LoRA and VeRA, full-precision base

On the BF16 base, GCMP, LoRA r=32, LoRA r=8 and VeRA are tied on all 9 benchmarks, and GCMP has the lowest held-out loss.

| Benchmark | BF16 base | LoRA r=32 | LoRA r=8 | VeRA | **GCMP** |
|---|---:|---:|---:|---:|---:|
| Trainable params | – | 159M | 40M | 2.89M | **2.9M** |
| GSM8K | 68.3 | 90.3 | 91.0 | 90.3 | 89.0 |
| IFEval | 80.5 | 82.5 | 79.5 | 82.0 | 81.5 |
| SQuAD completion | 74.6 | 77.6 | 76.8 | 77.8 | 76.0 |
| ARC-Challenge | 58.8 | 61.2 | 62.0 | 61.0 | 61.8 |
| HellaSwag | 73.7 | 73.7 | 73.7 | 73.4 | 73.8 |
| WinoGrande | 75.8 | 77.0 | 75.6 | 77.4 | 76.0 |
| BoolQ | 87.4 | 89.6 | 90.2 | 89.8 | 89.2 |
| MMLU | 83.9 | 84.4 | 84.6 | 84.6 | 84.6 |
| TruthfulQA MC2 | 54.2 | 51.8 | 52.8 | 52.0 | 51.4 |
| Answer loss ↓ | 1.678 | 1.480 | 1.555 | 1.489 | **1.471** |
| Final validation loss ↓ | – | 1.2434 | 1.2579 | 1.2488 | **1.2385** |

- **GCMP vs LoRA r=32:** no significant difference on any benchmark (smallest p = 0.22). GCMP's answer loss is lower by 0.009, and the 95% CI excludes zero. Its validation loss was lower at all 10 checkpoints.
- **GCMP vs LoRA r=8:** no significant difference (smallest p = 0.13). LoRA r=8 and r=32 are also tied, so the fair size comparison is with r=8: GCMP uses about 14× fewer parameters.
- **GCMP vs VeRA:** no significant difference (smallest p = 0.15). VeRA is the closest alternative, with the same size and quality, and it currently trains 2× faster. vLLM can't serve VeRA adapters, though.
- **Every adapter vs the base:** GSM8K rises by 21–23 points (p < 1e-10). TruthfulQA drops by 1.4–2.8 points for every adapter, which is an effect of Alpaca training rather than of any one adapter.

### 2. GCMP on 4-bit bases

| Benchmark | NF4 base | NF4 + LoRA r=32 | **NF4 + GCMP** | CQ base | CQ + LoRA r=32 | **CQ + GCMP** |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 56.3 | 79.3 | **83.3** | 65.0 | 58.7 | 82.7 |
| IFEval | 82.5 | 83.5 | 84.0 | 82.0 | 78.5 | 79.0 |
| SQuAD completion | 71.6 | 74.8 | 75.6 | 74.6 | 71.4 | 75.6 |
| ARC-Challenge | 58.2 | 60.8 | 61.8 | 59.8 | 62.2 | 62.0 |
| HellaSwag | 73.6 | 73.4 | 73.3 | 73.5 | 72.0 | 73.1 |
| WinoGrande | 77.0 | 76.6 | 76.8 | 78.0 | 78.6 | 77.2 |
| BoolQ | 85.2 | 88.0 | 87.8 | 88.0 | 90.2 | 90.4 |
| MMLU | 83.9 | 84.0 | 83.7 | 84.0 | 83.2 | 84.0 |
| TruthfulQA MC2 | 55.0 | 52.8 | 52.2 | 53.7 | 53.3 | 52.7 |
| Answer loss ↓ | 1.654 | 1.464 | **1.458** | 1.669 | 1.517 | 1.503 |

- **NF4 base, GCMP vs LoRA r=32:** GCMP is 4.0 points higher on GSM8K (p = 0.043), and the two are tied everywhere else (p ≥ 0.36). GCMP also has the lower answer and validation loss.
- **CQ + GCMP vs the CQ base:** GSM8K +17.7 (p = 6e-10).
- **CQ + GCMP vs NF4 + GCMP:** tied on GSM8K (82.7 vs 83.3, p = 0.89). CQ is 2.6 points higher on BoolQ (p = 0.015) and 5.0 points lower on IFEval (p = 0.053, borderline). These two use different trainers, so this compares the full stacks, not only the base formats.
- **4-bit vs full precision after GCMP:** NF4 + GCMP and CQ + GCMP are both about 6 points below BF16 + GCMP on GSM8K (p ≈ 0.01). CQ's base-model lead over NF4 does not carry over after fine-tuning in this test.
- **CQ + GCMP vs CQ + LoRA r=32 (same trainer and settings):** GCMP is 24.0 points higher on GSM8K (p = 2e-14) and 4.2 higher on SQuAD (p = 0.005), and tied on the other benchmarks. Its answer loss is also lower (−0.013, CI excludes 0).
- **Read the CQ + LoRA result with care:** CQ + LoRA scores *below* the CQ base on GSM8K (58.7 vs 65.0, p = 0.056), while NF4 + LoRA with the same settings reaches 79.3. Its validation loss also rose during training (1.29 → 1.36). Both point to a remaining problem in the CQ trainer's LoRA path rather than to LoRA itself, so we don't claim GCMP beats LoRA by 24 points in general. GCMP on CQ works out of the box; we're investigating the LoRA path.

### 3. Serving many adapters on one GPU

The setup is one A40 48 GB, vLLM, the CQ base and 32 concurrent requests. Every request picks a random adapter, so each batch mixes tenants. The adapters are perturbed copies of a trained adapter.

| Setup | Adapters | GPU adapter slots | p95 TTFT (s) | p95 latency (s) | KV cache (tokens) | Ready to serve |
|---|---:|---:|---:|---:|---:|---:|
| **GCMP** | 256 | all resident | **2.18** | **49.0** | **72,362** | **~6 min** |
| LoRA r=8, tuned | 256 | 64 | 2.38 | 53.9 | 43,349 | ~41 min |
| LoRA r=8, default | 256 | 16 | 47.5 | 93.4 | 88,064 | ~30 min |
| LoRA r=32, default | 64 | 16 | 53.1 | 105.4 | 43,349 | ~18 min |
| LoRA r=32, 32 slots | 64 | 32 | – | – | −1.42 GiB | never starts |
| LoRA r=32, default | 256 | 16 | – | – | – | runs out of host RAM |
| Base, no adapter | – | – | 1.55 | 44.0 | 111,274 | – |

- **GCMP throughput is flat** at about 84 output tok/s from 1 to 256 adapters, with no tuning.
- **Default multi-LoRA** (r=8) falls to about 60 tok/s by 64 adapters. Raising it to 64 GPU slots recovers 74 tok/s, but the slots take memory up front and the KV cache drops from 88k to 43k tokens.
- **LoRA r=32** can't run 32 slots on a 48 GB GPU. With 256 adapters it needs about 82 GB of host RAM, because vLLM keeps every registered adapter in CPU memory; 256 GCMP adapters take about 1.5 GB in bf16 (3 GB in fp32).
- **Startup:** vLLM registers LoRA adapters one at a time, about 6 s each at r=8 and about 18 s at r=32.
- **With a single adapter,** LoRA is about 9% faster than GCMP (91 vs 83 tok/s).

### 3b. Serving many adapters on a full-precision base

The same test on the original BF16 Qwen3.8-27B, no quantization: one 80 GB GPU, vLLM, 32 concurrent requests to random adapters, 128 output tokens, `--max-num-batched-tokens 4096`. GCMP and LoRA adapters were both stored in bf16.

| Adapters | GCMP tok/s | LoRA r=8, default (16 slots) | LoRA r=8, 32 slots | LoRA r=8, 64 slots |
|---:|---:|---:|---:|---:|
| 1 | 586¹ | **864** | – | – |
| 16 | 668 | 680 | – | – |
| 64 | **693** | 414 | – | – |
| 256 | **665** | 329 | 428 | 441 |

| At 256 adapters | GCMP | LoRA r=8, default | LoRA r=8, 64 slots |
|---|---:|---:|---:|
| TTFT p95 | **0.60 s** | 7.8 s | 1.32 s |
| Latency p95 | **6.3 s** | 14.2 s | 9.7 s |
| KV cache (tokens) | **111,274** | 134,485 | 77,141 |
| Ready to serve | **~5 min** | ~18 min | ~8 min² |

- **GCMP stays flat from 16 to 256 adapters** (665–693 tok/s) with no tuning. Default multi-LoRA loses 52% over the same range.
- **At 256 adapters GCMP is 2.0× default LoRA and 1.5× the best-tuned LoRA**, and tuned LoRA leaves 31% less KV cache (77k vs 111k tokens). The gap is larger than on the CQ base, where tuned LoRA came within 12%.
- **With one adapter LoRA is faster** (864 vs about 670 tok/s), and GCMP costs about 35% against the bare BF16 model (1,041 tok/s). On a fast base, GCMP's per-layer serving path is a larger share of each step; optimizing it is in progress.
- GCMP's KV cache shrinks slowly as adapters are added (139k at 16, 111k at 256) because each adapter's GPU copy is kept in fp32.

¹ First server of the run; its warm-up shows in a 7.7 s TTFT p95, the same spike the bare base had. ² Later runs reused vLLM's compile cache, so startup times are only roughly comparable.

### 4. Tenant turnover over 45 minutes

This test uses the same GPU and base. Open-loop Poisson traffic runs at 0.45 req/s with 128 output tokens, for 45 minutes per run. LoRA r=8 gets 64 GPU slots and 64 adapters cached in host RAM.

- **Skew:** 256 adapters with Zipf(1.1) popularity: a few busy tenants and a long tail of rare ones.
- **Churn:** 64 adapters. Every 20 s, one tenant leaves and a new one takes its place, after the slot has been drained. LoRA uses vLLM's runtime unload/load API. GCMP replaces the adapter in place.

| Metric | GCMP skew | LoRA r=8 skew | GCMP churn | LoRA r=8 churn |
|---|---:|---:|---:|---:|
| Requests ok / failed | 1,219 / 0 | 1,218 / 1 | 1,386 / 0 | 1,352 / 2 |
| TTFT p50 / p99 (s) | **0.70 / 1.18** | 6.90 / 91.1 | **0.82 / 1.25** | 7.26 / 56.9 |
| TTFT p99, rarest half of tenants (s) | **1.17** | 92.8 | **1.24** | 56.3 |
| Latency p99 (s) | **48.5** | 162.7 | **50.0** | 112.1 |
| Swap time p50 / p95 (s) | – | – | **0.43 / 0.72** | 5.39 / 11.8 |
| New tenant's first request, TTFT p95 (s) | – | – | **1.21** | 41.4 |
| KV cache usage, max | 62% | 98% | 56% | 98% |
| GPU memory drift over 45 min | +3 MB | +6 MB | 0 | +3 MB |

Most of LoRA's latency comes from capacity. Its GPU slots shrink the KV cache to 43k tokens, which sat about 98% full, so busy tenants waited as long as rare ones. Neither system showed memory leaks or fragmentation.

### 5. The CQ base model

| Base model | GSM8K | IFEval | SQuAD | ARC-C | BoolQ | MMLU | HellaSwag | WinoGrande | TruthfulQA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 (full precision) | 68.3 | 80.5 | 74.6 | 58.8 | 87.4 | 83.9 | 73.7 | 75.8 | 54.2 |
| **CQ 4-bit** | 65.0 | 82.0 | 74.6 | 59.8 | 88.0 | 84.0 | 73.5 | 78.0 | 53.7 |
| NF4 4-bit | 56.3 | 82.5 | 71.6 | 58.2 | 85.2 | 83.9 | 73.6 | 77.0 | 55.0 |

- **CQ vs BF16:** no significant difference on any benchmark.
- **NF4 vs BF16:** NF4 is 12.0 points lower on GSM8K (p = 3e-6) and 3.0 points lower on SQuAD (p = 0.049).
- **CQ vs NF4:** CQ is 8.7 points higher on GSM8K (p = 0.0005) and 2.8 points higher on BoolQ (p = 0.02).

| Fidelity vs BF16 (WikiText-2) | CQ 4-bit | NF4 |
|---|---:|---:|
| Checkpoint size | **18 GB** | 22.4 GB |
| Mean KL divergence ↓ | **0.0282** | 0.0330 |
| 99th-percentile KL ↓ | **0.976** | 1.181 |
| Top-1 agreement ↑ | **92.42%** | 91.95% |

### 6. Training speed and memory

All runs: 500 steps, batch 2 × 4, length 512.

| Base + adapter | Trainer | GPU | s/step ↓ | Peak memory |
|---|---|---|---:|---:|
| BF16 + LoRA r=32 | Unsloth | 80 GB | 1.37 | 53.7 GiB |
| BF16 + LoRA r=8 | Unsloth | 80 GB | **1.31** | 52.0 GiB |
| BF16 + VeRA | Unsloth | 80 GB | 1.33 | 51.4 GiB |
| BF16 + GCMP | Unsloth + GCMP | 80 GB | 2.74 | 51.7 GiB |
| NF4 + LoRA r=32 | Unsloth | A40 48 GB | **3.20** | 23.8 GiB |
| NF4 + GCMP | Unsloth + GCMP | A40 48 GB | 5.60 | **21.5 GiB** |
| CQ + LoRA r=32 | Training Factory | A40 48 GB | 7.07 | 24.4 GiB |
| CQ + GCMP | Training Factory | A40 48 GB | 9.05 | 22.0 GiB |

GCMP uses the least memory on each base but currently takes about 2× LoRA's step time. Kernel work to close that gap is in progress. The CQ trainer is slower than Unsloth.

> **About losses in training logs:** the CQ trainer and Unsloth tokenize, mask and average the loss differently, so their logged losses aren't on the same scale. To compare runs, use the same-formula losses and the benchmarks above.

## Reproduce the benchmarks

Every number above comes from the scripts in `training/`. The steps below run them in order.

| Step | What it produces | GPU | Rough time |
|---|---|---|---|
| 1. Setup | environment, models | any | 30 min |
| 2. Train 9 adapters | `outputs/` | 48 GB for 4-bit, 80 GB for BF16 | 25–75 min per adapter |
| 3. Downstream evaluation | `eval_downstream/<case>/` | 48 GB for 4-bit, 80 GB for BF16 | a few hours per case; CQ is the slowest |
| 4. Comparison report | `report/compare.md`, `report/training.md` | none | 1 min |
| 5. Serving scaling benchmark | `scaling/results/summary.md` | 48 GB | several hours (mostly LoRA startup) |
| 6. Turnover benchmark | `scaling/turnover/summary.md` | 48 GB | ~5 h |
| 7. Fact-recall test | `recall/summary.md` | 48 GB | ~4 h for all five runs |

Sections 1, 2, 5 and 6 of the results ran on RunPod A40 48 GB machines; the BF16 runs used A100/H100 80 GB GPUs.

### Step 1. Setup (on every machine)

```bash
git clone https://github.com/thousandml/training-factory.git
cd training-factory
./install.sh
bash training/setup_eval_machine.sh            # lm-evaluation-harness and eval dependencies

# The CQ base. NF4 (unsloth/Qwen3.8-27B-unsloth-bnb-4bit) and BF16 (Qwen/Qwen3.8-27B)
# are downloaded from Hugging Face automatically when first used.
hf download thousandml/Qwen3.8-27B-CQ-4bit --local-dir ./models/Qwen3.8-27B-CQ-4bit

# Every script below reads these
export ROOT=$PWD
export ADAPTERS=$PWD/outputs
export CQ_MODEL=$PWD/models/Qwen3.8-27B-CQ-4bit
```

Check that the kernels load before you start a long run:

```bash
python -c "import torch, cq.cq_kernels; print('CUDA:', torch.cuda.is_available())"
```

### Step 2. Train the adapters

All runs use `training/examples/alpaca_train.jsonl` and `training/examples/alpaca_val.jsonl`, 500 steps, batch 2 × gradient accumulation 4, length 512, LR 2e-5 and seed 42. Keep the output folder names: the evaluation script looks for adapters under these names.

**CQ base, 48 GB GPU** (Training Factory):

```bash
COMMON="--model $CQ_MODEL \
  --data training/examples/alpaca_train.jsonl --eval-data training/examples/alpaca_val.jsonl \
  --kernel-module cq.cq_kernels --targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --batch-size 2 --grad-accum 4 --max-length 512 --max-steps 500 --learning-rate 2e-5 \
  --seed 42 --eval-steps 50 --comparison-logs --benchmark --benchmark-warmup-steps 10"

python training/train.py $COMMON --adapter gcmp --gcmp-scale 1.0 \
  --output ./outputs/qwen38-27b-cq-gcmp-v2-fix

python training/train.py $COMMON --adapter lora --rank 32 --alpha 32 --lora-dropout 0 \
  --output ./outputs/qwen38-27b-cq-r32-v8-fix
```

**NF4 base, 48 GB GPU** (Unsloth):

```bash
NF4="--model unsloth/Qwen3.8-27B-unsloth-bnb-4bit \
  --train-data training/examples/alpaca_train.jsonl --eval-data training/examples/alpaca_val.jsonl \
  --max-steps 500 --max-length 512 --eval-steps 50 --save-steps 100 --seed 42 --benchmark-warmup-steps 10"

python training/train_unsloth_nf4.py $NF4 --adapter gcmp --output ./outputs/qwen38-27b-unsloth-nf4-alpaca-gcmp-v1
python training/train_unsloth_nf4.py $NF4 --adapter lora --output ./outputs/qwen38-27b-unsloth-nf4-r32-v5
```

**BF16 base, 80 GB GPU** (Unsloth). This trains LoRA r=32, LoRA r=8, VeRA and GCMP with identical settings:

```bash
VERA_LR=<lr> bash training/run_unsloth_16bit.sh              # all four
bash training/run_unsloth_16bit.sh gcmp lora                  # or selected ones: lora | lora8 | vera | gcmp
```

Each run saves `comparison_config.json` (every setting used), `comparison_summary.json` (step time, peak memory) and validation losses by step.

If you train on one machine and evaluate on another, copy the whole adapter folders into `$ADAPTERS` on the evaluation machine with the same names.

### Step 3. Evaluate

```bash
bash training/run_downstream.sh 4bit    # 48 GB GPU: cq_base cq_lora cq_gcmp nf4_base nf4_lora nf4_gcmp
bash training/run_downstream.sh bf16    # 80 GB GPU: bf16_base bf16_lora bf16_lora_r8 bf16_vera bf16_gcmp

bash training/run_downstream.sh 4bit cq_gcmp nf4_gcmp     # selected cases only
SUITE=full bash training/run_downstream.sh 4bit           # every question instead of the subset above
```

Each case runs three stages and saves them in `eval_downstream/<case>/`:

| Stage | Output | What it is |
|---|---|---|
| `loss` | `loss.json` | same-formula text loss and answer loss on 2,600 held-out rows |
| `gen` | `metrics.json`, `predictions.jsonl` | generated answers, ROUGE/BLEU and a 90-item answer key |
| `tasks` | `tasks/<task>.json` | the lm-evaluation-harness benchmarks |

A stage that already finished is skipped, so you can rerun the same command after an interruption.

**Make sure each case is using the right adapter.** Each run writes a `== <case>  base=...  adapter=...` line to `eval_downstream/<case>/run.log`, and the script stops a case whose adapter folder doesn't exist. If you named a folder differently, point the script at it with `CQ_LORA`, `CQ_GCMP`, `NF4_LORA`, `NF4_GCMP`, `BF16_LORA`, `BF16_LORA8`, `BF16_VERA` or `BF16_GCMP`:

```bash
CQ_GCMP=/path/to/my-cq-gcmp bash training/run_downstream.sh 4bit cq_gcmp
```

To rerun a case from scratch (for example, after replacing its adapter), move its folder away first: `mv eval_downstream/cq_lora eval_downstream/cq_lora_old`.

Quick health checks while it runs:

```bash
tail -f eval_downstream/<case>/run.log
cat eval_downstream/<case>/loss.json           # adapters land at about 1.46–1.56 answer loss; bases at about 1.65–1.68
grep -c '###' eval_downstream/<case>/predictions.jsonl   # should be close to 0; a large count means broken outputs
```

### Step 4. Build the report

On one machine:

```bash
python training/compare_cases.py eval_downstream --output report
```

Across machines, pack the results on each one (no weights or checkpoints), copy the archives to one place, and combine them:

```bash
NAME=gpu40 bash training/collect_results.sh      # on the 48 GB machine -> results_gpu40_<date>.tar.gz
NAME=gpu80 bash training/collect_results.sh      # on the 80 GB machine -> results_gpu80_<date>.tar.gz

bash training/report_all.sh results_gpu40_*.tar.gz results_gpu80_*.tar.gz
```

| File | Contents | README section |
|---|---|---|
| `report/compare.md` | a table per case; paired GCMP vs LoRA/VeRA, adapter vs base and CQ vs NF4 vs BF16 tests, with McNemar p-values and bootstrap CIs | 1, 2, 5 |
| `report/training.md` | every training run: validation loss by step, s/step, peak memory | 6 |

[`training/DOWNSTREAM_EVAL.md`](training/DOWNSTREAM_EVAL.md) explains every metric.

### Step 5. Serving scaling benchmark

This needs one 48 GB GPU, the CQ base, one trained GCMP adapter and one trained CQ LoRA r=32 adapter. The script makes 256 perturbed copies of each; the r=8 copies are the r=32 adapter cut to rank 8. Speed doesn't depend on the adapter's values, so any trained adapter works.

```bash
# prompt file (also created by step 3)
mkdir -p eval_downstream
python training/prepare_eval_data.py training/examples/alpaca_val.jsonl eval_downstream/alpaca_val_eval.jsonl

export MODEL=$CQ_MODEL WORK=$PWD/scaling
export GCMP_SRC=$ADAPTERS/qwen38-27b-cq-gcmp-v2-fix
export LORA_SRC=$ADAPTERS/qwen38-27b-cq-r32-v8-fix

bash training/run_adapter_scaling.sh                          # base, GCMP, LoRA r=32 and r=8 at 1/16/64/256 adapters
CONFIGS="gcmp lora8" NS="64 256" bash training/run_adapter_scaling.sh   # a subset
```

The script sweeps vLLM's `--max-loras` (GPU slots) at the largest adapter count: `SWEEP8="32 64"` for r=8 and `SWEEP32="32"` for r=32. The results go to `scaling/results/summary.md` (tok/s, latency, TTFT and KV cache size), with one JSON per case and the server log next to each. Registering 256 LoRA adapters can take 30–40 minutes, so the script waits up to 90 minutes for the server (`WAIT_TRIES`, in 10-second steps).

**Full-precision base (section 3b),** on an 80 GB GPU: set `BASE=bf16`, which drops `--quantization cq`, and cap the prefill batch. Use adapters trained on that model (the Unsloth 16-bit runs from step 2), converted to bf16 first:

```bash
for src in outputs/qwen38-27b-unsloth-bf16-alpaca-gcmp-v1/final_adapter outputs/qwen38-27b-unsloth-bf16-r32-v1/final_adapter; do
  dst="${src%/final_adapter}-bf16store"; cp -r "$src" "$dst"; python training/to_bf16.py "$src" "$dst"
done
export BASE=bf16 MAX_BATCHED=4096 MODEL=Qwen/Qwen3.8-27B WORK=$PWD/scaling_bf16
export GCMP_SRC=$PWD/outputs/qwen38-27b-unsloth-bf16-alpaca-gcmp-v1-bf16store
export LORA_SRC=$PWD/outputs/qwen38-27b-unsloth-bf16-r32-v1-bf16store
CONFIGS="base gcmp lora8" bash training/run_adapter_scaling.sh
```

**Host RAM:** 256 LoRA r=32 adapters need about 82 GB of host RAM. On a pod with a lower memory limit (`cat /sys/fs/cgroup/memory.max`), that case stalls part way through registration.

### Step 6. Turnover benchmark

Run this on the same machine and settings as step 5. It reuses the adapter copies from step 5 when they exist.

```bash
bash training/run_turnover.sh                                 # GCMP and LoRA r=8, skew and churn, 45 min each (~5 h)
KINDS="gcmp" MODES="churn" bash training/run_turnover.sh      # one case
DURATION=600 bash training/run_turnover.sh                    # 10-minute smoke test
```

| Setting | Default | Meaning |
|---|---|---|
| `DURATION` | 2700 | seconds per run |
| `RATE` | 0.45 | requests per second (open-loop Poisson) |
| `ZIPF` | 1.1 | tenant popularity skew |
| `SKEW_N` / `CHURN_N` | 256 / 64 | adapters in the skew / churn runs |
| `CHURN_EVERY` | 20 | seconds between tenant swaps |
| `LORA_CPU` | 64 | LoRA adapters cached in host RAM |
| `LORA_SLOTS8` / `LORA_SLOTS32` | 64 / 16 | LoRA GPU slots |

The results go to `scaling/turnover/summary.md`, with `result.json` and the raw per-request data for each run. The script samples GPU memory, KV cache usage and host memory every 5 s. LoRA swaps use vLLM's runtime adapter API (`VLLM_ALLOW_RUNTIME_LORA_UPDATING`). GCMP swaps go through `training/gcmp_swap_ext.py`, which the script loads as a vLLM worker extension.

### Step 7. Fact-recall test

This test checks whether an adapter stores a fact or only memorizes the sentence it was trained on.

**The data.** [`training/examples/recall/`](training/examples/recall) holds 300 invented product codes, each with an invented price (for example `SV-7858-U` costs `$6,227.43`). The base model can't guess these, so a correct answer has to come from the adapter. Every fact appears in training with 5 phrasings.

**The scoring.** Recall is measured on paraphrased questions the adapter never saw, such as "What would one SV-7858-U set me back?". A reply counts as correct only when the first dollar amount in it equals the true price exactly.

- The *val* paraphrases are used only to pick each method's learning rate.
- The *test* paraphrases give the reported number.
- 100 codes that were never trained measure how often an adapter makes up a price.

The data was made with `python training/make_recall_data.py` (fixed seed), so everyone tests on the same facts.

Run it on the same machine and CQ base as step 5:

```bash
bash training/run_recall.sh                                 # 5 runs: GCMP at 2e-5 and 1e-4, LoRA r=16 at 1e-4 and 2e-4, LoRA r=64 at 1e-4
RUNS="gcmp_2e-5 lora16_1e-4" bash training/run_recall.sh    # selected runs (<method>_<lr>; method is gcmp or lora<rank>)
STEPS=200 RUNS="gcmp_2e-5" bash training/run_recall.sh      # quick smoke test
```

Every run uses the same base, data, seed, 1,000 steps (about 10 epochs), batch 8 × gradient accumulation 2 and length 256. The script trains each adapter into `recall/adapters/<run>/`, then serves the GCMP adapters (with the base model) and the LoRA adapters on two separate vLLM servers, and scores every question.

| File | Contents |
|---|---|
| `recall/summary.md` | recall on the training phrasing, val and test paraphrases, and made-up prices on unseen codes, for every run; then the best learning rate per method (picked on val, reported on test) |
| `recall/results/<group>.json` | every question, reply and score |
| `recall/logs/` | training and server logs |

How to read the results:

- **Training phrasing vs test paraphrase.** A large gap between the two means the adapter memorized wording rather than the fact.
- **Capacity.** To test capacity, rebuild the data with more facts and scale `STEPS` to keep about 10 epochs: `python training/make_recall_data.py --out recall_data_3k --facts 3000`, then `DATA=$PWD/recall_data_3k STEPS=9400 bash training/run_recall.sh`.

## Training options

Training data is JSONL, with either plain text or chat messages. [`thousandml data`](#prepare-your-data) builds it from raw exports, and `thousandml data check FILE --model MODEL` validates a file before you spend GPU time on it:

```json
{"text": "Question: When does the warranty expire? Answer: Check the purchase date."}
{"messages": [{"role": "user", "content": "Summarize LoRA."}, {"role": "assistant", "content": "It trains small adapters on a frozen base."}]}
```

| Option | Default | Notes |
|---|---|---|
| `--adapter` | `gcmp` | `gcmp` or `lora` (PEFT LoRA) |
| `--targets` | all attention + MLP projections | comma-separated projection names |
| `--rank`, `--alpha`, `--lora-dropout` | 16, 32, 0.05 | LoRA only |
| `--gcmp-scale` | 1.0 | GCMP output scale |
| `--save-dtype` | `bf16` | GCMP: dtype of the final adapter file (`bf16` or `fp32`). Checkpoints stay fp32, so `--resume` is exact. Also in the Unsloth scripts |
| `--learning-rate` | 2e-4 | the benchmarks used 2e-5 |
| `--batch-size`, `--grad-accum` | | effective batch = product |
| `--max-length`, `--max-steps` / `--epochs` | | |
| `--eval-data`, `--eval-steps` | | validation loss during training |
| `--resume` | | continue from a checkpoint |

Run `python training/train.py --help` for every option. Adapters are saved on their own (`adapter_config.json` and `adapter_model.safetensors`). Don't merge them into the CQ base.

GCMP also trains on non-CQ bases through Unsloth: `training/train_unsloth_16bit_gcmp.py` for BF16/FP16 and `training/train_unsloth_nf4.py --adapter gcmp` for NF4. vLLM serves those full-precision adapters directly (see [Serving](#serving)). The evaluation scripts also load them in Transformers, for example `python training/downstream_eval.py --backend unsloth --model Qwen/Qwen3.8-27B --adapter ./outputs/my-gcmp-bf16/final_adapter --output-dir eval/my-gcmp-bf16`.

## Serving

**One adapter:** set `CQ_GCMP_ADAPTER`, as in the quick start. `CQ_GCMP_ADAPTER_SCALE` overrides the adapter's scale.

**Which base:** adapters trained on CQ (`training/train.py`) are served on the CQ model with `--quantization cq`. Adapters trained on a full-precision model (`train_unsloth_16bit_gcmp.py`) are served on that same model with no `--quantization` flag. Everything below works on both. All adapters on one server must be of the same kind; a mismatch stops the server at startup instead of silently serving the base model.

**Full-precision check (Qwen3.8-27B, BF16, one 80 GB GPU):** the BF16 GCMP adapter served by vLLM lowers held-out answer loss from 1.623 to 1.436 on 200 rows, the same improvement the Transformers evaluation measured (1.678 → 1.471 on all 2,600 rows, with a slightly different loss formula). Multi-adapter speed on a full-precision base is in [Results, section 3b](#3b-serving-many-adapters-on-a-full-precision-base).

**Memory on full-precision bases:** GCMP adds a small fp32 buffer per layer during prefill, so keep `--max-num-batched-tokens` at about 4096 on a model that nearly fills the GPU (the default 16384 ran out of memory with BF16 27B on 80 GB).

**Many adapters on one server:**

```bash
CQ_GCMP_ADAPTERS="support=./outputs/support,sql=./outputs/sql" \
vllm serve ./models/Qwen3.8-27B-CQ-4bit --quantization cq
```

Choose the adapter per request with the model name (`"model": "sql"`), or keep the base model name and pass `"vllm_xargs": {"gcmp_adapter": "sql"}`. `/v1/models` lists the adapters. All of them stay on the GPU, so no slot setting needs tuning.

Per-request selection runs on vLLM's V1 model runner. vLLM 0.27 and newer pick their V2 runner by default for many models, so the CQ plugin sets `VLLM_USE_V2_MODEL_RUNNER=0` whenever `CQ_GCMP_ADAPTERS` is set. Don't override it to `1`, or every request will use the default adapter.

**GPU memory on one card:** CQ layers use scratch buffers while vLLM captures CUDA graphs, which vLLM's memory profiling doesn't count. If startup fails with an out-of-memory error during `Capturing CUDA graphs`, pass `--gpu-memory-utilization 0.85` (the CLI does this by default).

**Swapping a tenant without a restart:** start vLLM with `VLLM_SERVER_DEV_MODE=1 PYTHONPATH=training` and `--worker-extension-cls gcmp_swap_ext.GCMPSwap`, then replace the adapter in an existing slot:

```bash
curl localhost:8000/collective_rpc -H 'Content-Type: application/json' \
  -d '{"method": "gcmp_swap", "args": ["sql", "./outputs/sql-v2"]}'
```

**LoRA adapters** use vLLM's standard flags:

```bash
vllm serve ./models/Qwen3.8-27B-CQ-4bit --quantization cq \
  --enable-lora --max-lora-rank 32 --lora-modules my-lora=./outputs/my-lora
```

**Multiple GPUs:** CQ models support pipeline parallelism in vLLM, but not tensor parallelism. GCMP adapters work across pipeline stages.

```bash
CQ_GCMP_ADAPTER=./outputs/my-gcmp \
vllm serve ./models/Qwen3.8-27B-CQ-4bit --quantization cq --pipeline-parallel-size 2
```

Qwen3.x models start in thinking mode. Pass `"chat_template_kwargs": {"enable_thinking": false}`, or start vLLM with `--reasoning-parser qwen3`.

## Models

| Model | Hugging Face | Size | Serve with |
|---|---|---:|---|
| Qwen3.8-27B | [thousandml/Qwen3.8-27B-CQ-4bit](https://huggingface.co/thousandml/Qwen3.8-27B-CQ-4bit) | 18 GB | vLLM |
| Qwen3-8B | [thousandml/Qwen3-8B-CQ-4bit](https://huggingface.co/thousandml/Qwen3-8B-CQ-4bit) | | vLLM |
| Llama-3.1-8B-Instruct | [thousandml/Llama-3.1-8B-Instruct-CQ-4bit](https://huggingface.co/thousandml/Llama-3.1-8B-Instruct-CQ-4bit) | | vLLM |
| Llama-3.3-70B-Instruct | [thousandml/Llama-3.3-70B-Instruct-CQ-4bit](https://huggingface.co/thousandml/Llama-3.3-70B-Instruct-CQ-4bit) | | vLLM |
| Qwen3-Coder-Next | [thousandml/Qwen3-Coder-Next-CQ-4bit](https://huggingface.co/thousandml/Qwen3-Coder-Next-CQ-4bit) | | vLLM |
| Qwen4-35B-A3B | [thousandml/Qwen4-35B-A3B-CQ-4bit](https://huggingface.co/thousandml/Qwen4-35B-A3B-CQ-4bit) | 61 GB | Transformers (`serve-cq`); 22 GB of GPU memory, 64 GB of RAM |
| Inkling 2 Mini | [thousandml/Inkling-2-Mini-CQ-4bit](https://huggingface.co/thousandml/Inkling-2-Mini-CQ-4bit) | 15.4 GB | Transformers (`serve-cq`); one 48 GB GPU |
| Amazon Ergo | [thousandml/Ergo-CQ-4bit](https://huggingface.co/thousandml/Ergo-CQ-4bit) | 645 GB | Transformers, multi-GPU |

[All models →](https://huggingface.co/thousandml)

To quantize your own model, run these from the repo root:

```bash
# 1. Quantize (calibration-free)
./quantize-model YOUR_ORG/MODEL --output-dir ./models/MODEL-CQ-4bit

# 2. Build the CQ checkpoint in that folder. --no-upload keeps it local.
python build_convert_upload.py \
  --model YOUR_ORG/MODEL \
  --quantized-model-dir ./models/MODEL-CQ-4bit \
  --repo-id YOUR_USERNAME/MODEL-CQ-4bit \
  --no-upload
```

The folder is then ready for `--model` in training and for `vllm serve --quantization cq`. Without `--no-upload`, step 2 also uploads the checkpoint to `--repo-id` (run `hf auth login` first). If step 2 fails after the shards are built, rerun it with `--skip-convert`.

### Amazon Ergo, Inkling 2 Mini and Qwen4 (preview)

Ready-made CQ checkpoints of all three are in the table above, so you only need the steps below to quantize them yourself. Every expert matrix in them passed CQ's -22 dB error check; the few that didn't (1,445 experts in Ergo) are kept in full precision instead of being forced into 4 bits.

Both are mixture-of-experts models. CQ quantizes their routed experts one expert at a time, and the CQ trainer keeps those experts frozen in CQ while the adapters train on the attention layers (and on Ergo's dense and shared-expert layers). The 16-bit and 4-bit trainers pick the right layers automatically (`--targets auto`, see `training/model_presets.py`).

First convert the release to a plain BF16 checkpoint. Inkling 2 Mini ships in NVFP4/MXFP8 and is decoded on load (about 55 GB of RAM). Ergo's BF16 release is converted one tensor at a time, so its 2.2 TB never has to fit in memory:

```bash
python tools/convert_to_bf16.py thinkingmachines/Inkling-2-Mini ./models/Inkling-2-Mini-bf16
python tools/convert_to_bf16.py Amazon-FMR/Ergo-bf16 ./models/Ergo-bf16-hf
```

For Ergo you can skip the 2.2 TB BF16 copy entirely: `python tools/quantize_by_shard.py Amazon-FMR/Ergo-bf16 --output ./models/Ergo-CQ-4bit --work ./ergo_work --repo-id YOUR_ORG/Ergo-CQ-4bit` downloads, converts, quantizes and deletes one shard at a time, so it needs about 700 GB of disk in total. Otherwise, quantize and build as above with the BF16 folder as the model, and train with `train.py` (CQ), `train_unsloth_16bit_gcmp.py` or `train_unsloth_nf4.py`. Full Ergo needs about 600 GB of GPU memory even in CQ, so plan on 8× H200 and `--split-model`.

Serving: the CQ vLLM plugin does not cover these architectures yet (vLLM itself only supports them in special builds or newer releases). Until it does, `training/serve_cq_hf.py` serves a CQ checkpoint with a GCMP adapter through Transformers, with an OpenAI-compatible `/v1/chat/completions` endpoint; the `thousandml/cq:4bit-hf` Docker image runs it with no installation (see [Docker](#b-docker)). It is slow (one request at a time) and meant for trying a fine-tuned model. Qwen4 needs `--trust-remote-code` for its tokenizer, which `serve-cq` adds automatically.

`training/test_new_models.sh` runs the whole path on 1-2 H100s: on the real Inkling 2 Mini, and on a small random Ergo with the real architecture.

## ComfyUI

GCMP works inside ComfyUI on any model ComfyUI supports (SD1.5, SDXL, Flux, Wan, Qwen-Image and
others), through ComfyUI's own nodes:

```bash
cd ComfyUI/custom_nodes && git clone https://github.com/thousandml/training-factory
```

- **Load:** put GCMP files in `models/loras` and use the regular Load LoRA nodes or **Load GCMP
  Adapter**. The adapter is merged into the weights when the model loads: normal speed, no extra
  VRAM, strength slider works.
- **Train:** the built-in **Train LoRA** node gets **GCMP** as an `algorithm` (use bypass mode and
  learning rate 5e-5).
- **Convert your LoRAs:** `comfyui/lora_to_gcmp.py` makes a GCMP adapter from a LoRA without its
  training data.

Setup, workflows and one-command GPU tests for SDXL, Krea 2 (train on RAW, generate with Turbo),
MOSS-Image and MiniMax H3 Image: [comfyui/README.md](comfyui/README.md).
Currently Linux x86-64 with Python 3.12.

**Content policy:** GCMP may not be used for sexual, nude or suggestive content of any kind, or for
violent, hateful or illegal content (license Section 12). GCMP image training checks every training
image and caption first and refuses to train on flagged data (`training/gcmp_safety.py`).

**AI Toolkit:** GCMP is also a network type for [AI Toolkit](https://github.com/ostris/ai-toolkit)
(`network: type: gcmp`), and the files it saves load in ComfyUI the same way. Setup:
[aitoolkit/README.md](aitoolkit/README.md).

## Image models (preview): MOSS-Image

GCMP now trains on [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image), a 5B text-to-image
model (Apache-2.0), with the same data, layers and training loop as LoRA. The first test used
the 5-image DreamBooth dog set on one A40:

| Adapter | Adapter file | Learned the subject | Held-out loss ↓ | Train s/step | Generation s/image |
|---|---:|:---:|---:|---:|---:|
| LoRA r=16 | 77.7 MB | ✓ | 0.818 | 3.3 | 74 |
| LoRA r=32 | 155.4 MB | ✓ | 0.845 | 3.3 | 74 |
| **GCMP** | **2.9 MB** | ✓ | **0.806** | 9.0 | 229 |

GCMP learned the same dog as LoRA from a file 27–54× smaller. In this run all three adapters
overfit (1,000 steps on 4 photos), and the held-out loss uses only one image. A 200-step rerun
fixed the overfitting, with held-out loss 0.805 (GCMP), 0.804 (LoRA r=16) and 0.805 (LoRA r=32).

Two more tests, both with all three adapters at the same settings:
- **Four subjects in one adapter** (three similar dogs and a cat): too short to answer the
  blending question; every adapter learned the cat but not clearly the dogs. GCMP had the fewest
  blended pairs (1/12 vs 2/12 and 5/12), within noise for 12 images. A longer run is next.
- **Latex balloons (niche concept):** a tie (85% for all three adapters, 88% for the base model).
  MOSS-Image already draws these shapes, so this test couldn't separate the adapters.

GCMP trains about 2.7× slower per step than LoRA. GCMP can now be merged into the weights
(`--merge`); the merged model is a plain MOSS-Image model, so generation should run at the
base model's speed with no extra VRAM (the earlier 229 s/image was GCMP applied as separate
layers; the GPU benchmark for this is `run_adapter_benchmark.sh`). Existing LoRAs can be converted to GCMP
without their training data (`run_lora_to_gcmp.sh`). Images, details and the reproduce
commands are in [training/diffusion/README.md](training/diffusion/README.md#results).

```bash
bash training/diffusion/install_diffusion.sh
python training/diffusion/prepare_moss_data.py --hf_dataset diffusers/dog-example \
  --caption "a photo of sks dog" --out data/dog
DATA=data/dog/train EVAL=data/dog/eval PROMPTS=training/diffusion/dog_prompts.txt \
  bash training/diffusion/run_moss_compare.sh
```

## Limitations

- **Scope of the results:** one model (Qwen3.8-27B), one dataset (Alpaca), one seed per case. The benchmark subset detects differences of about 5 points, not 1. GCMP ran at LoRA's learning rate, with no sweep. DROP is left out because every model scored about 0.02 on it.
- **Speed:** GCMP training takes about 2× LoRA's step time. With a single adapter, serving is about 9% slower than LoRA. The CQ trainer is slower than Unsloth, and its validation losses (about 1.28–1.29) are still a little above the NF4 and BF16 runs (about 1.24).
- **Serving tests:** synthetic adapter copies, short prompts and 128-token outputs, on an A40 with the CQ base. Long contexts would put more weight on the KV cache. The full-precision speed test (section 3b) used an 80 GB GPU with the same synthetic setup; the turnover test has only been run on CQ.
- **Tenant swaps:** a GCMP swap reuses an existing adapter slot, so adding a new name still needs a restart, and the swap hook uses vLLM's development endpoint. LoRA can register new names at runtime.
- **Parallelism and bases:**

  | | 1 GPU | Pipeline parallel | Tensor parallel |
  |---|:-:|:-:|:-:|
  | Training (any base) | ✓ | ✓ `--split-model`; data parallel with `torchrun` | – |
  | vLLM serving, CQ base + GCMP or LoRA | ✓ | ✓ | – |
  | vLLM serving, full-precision base + GCMP | ✓ | untested | – |
  | Full-precision base + GCMP in Transformers | ✓ | – | – |

  CQ MoE models use TP=1 with expert parallelism. MoE expert weights and non-CQ dense layers are not adapted.
- **Data preparation:** redaction is a helper, not a compliance guarantee; rules miss unusual formats and name detection is statistical, so spot-check samples. Files are read into memory, which is fine up to a few million messages. Export formats differ between accounts and versions; if a bundled recipe doesn't fit, print it and edit the field names.
- **Your workload:** measure quality, speed and memory on your own data before relying on these numbers.

## Troubleshooting

```bash
python -c "import torch, cq.cq_kernels; print('CUDA:', torch.cuda.is_available())"
```

- **Kernel import:** the module is `cq.cq_kernels`, not `cq_kernels`.
- **Native binaries:** they must match your Python (3.12), CUDA and PyTorch versions.
- **License:** set `THOUSANDML_LICENSE_KEY` / `THOUSANDML_LICENSE_URL` if your distribution needs a license.
- **`thousandml` on RunPod waits forever at "Waiting for instances to be ready":** SkyPilot 0.14 can't read RunPod's new port API. The CLI patches SkyPilot automatically before each launch; if you call `sky` directly, run `thousandml check` once first.
- **`Could not load the library 'mslk.so'` on import:** an older `thousandml/training-factory` image. Pull the latest image, or run `pip uninstall -y mslk` inside it.
- **Windows line endings:** if you get a `bash\r` error, run `sed -i 's/\r$//' install.sh`.
- **"Stale file handle" on a network disk:** don't edit a script while it's running from that disk. Run a copy from `/tmp`.

## Citation

```bibtex
@software{thousandml2026trainingfactory,
  author       = {{ThousandML}},
  title        = {Training Factory: Fine-Tuning with GCMP Adapters on Full-Precision and CQ 4-bit Models},
  organization = {ThousandML},
  year         = {2026},
  url          = {https://github.com/thousandml/training-factory}
}
```

## Contributing

Bug reports, hardware measurements, model-compatibility reports and independent benchmark runs are welcome. Please open an [issue](https://github.com/thousandml/training-factory/issues).

**ThousandML: Making Every Bit Count.**

<sub>© 2026 NVIDIA, the NVIDIA logo, and CUDA are trademarks and/or registered trademarks of NVIDIA Corporation in the U.S. and other countries.</sub>

