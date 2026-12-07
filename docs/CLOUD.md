# Run Training Factory on your own cloud

`thousandml` is a small CLI that trains and serves CQ models with GCMP or LoRA adapters on **your** cloud account: AWS, GCP, Azure, RunPod, Lambda, Kubernetes and 15+ others. It runs on [SkyPilot](https://github.com/skypilot-org/skypilot). Your data, adapters and GPUs stay in your account; ThousandML never sees them.

## Setup (5 minutes)

The CLI runs on your own computer (Linux, macOS or WSL2). It needs no GPU.

```bash
python3 -m venv ~/venv-tml && source ~/venv-tml/bin/activate
pip install "thousandml[runpod]"                 # or [aws], [gcp], [azure], [kubernetes]
thousandml check                               # confirms your cloud credentials work

export HF_TOKEN=...                    # optional: faster downloads, and private Hugging Face models
```

To use the latest code from the repo instead, run `pip install "./cli[runpod]"` from a checkout.

Each cloud needs its credentials set up once, in SkyPilot's usual way. For RunPod: create an API key in the RunPod console, then run `runpod config` and paste it. `thousandml check` lists every cloud and says what's missing for each one.

## Train an adapter

```bash
thousandml train support-v1 \
  --data s3://my-bucket/support/train.jsonl \
  --output s3://my-bucket/adapters \
  --adapter gcmp --max-steps 500
```

- **Data:** each row is `{"text": ...}` or `{"messages": [...]}`. A local file path works too.
- **Base precision:** see the next section. By default you get CQ 4-bit if it exists for your model, and NF4 otherwise.
- **GPU:** SkyPilot picks the cheapest available one from `A100-80GB, H100, L40S, A40`. Use `--gpus H100:1` to choose, and `--spot` for spot pricing.
- **Output:** the adapter lands in `s3://my-bucket/adapters/support-v1/`.
- **Teardown:** the cluster shuts down when training finishes. Add `--keep` to leave it running.
- **Local output folder:** with `--output ./adapters` the adapter is written on the cloud machine, so the CLI keeps the machine running and prints the command to copy it home: `rsync -Pavz support-v1:/outputs/support-v1 ./adapters/ && thousandml down support-v1`.
- **LoRA:** `--adapter lora --rank 16` trains a LoRA baseline instead.

## Choose the base: CQ, NF4 or full precision

Pass the model's normal Hugging Face id with `--model`. Then choose what the adapter trains on top of with `--precision`:

| `--precision` | Base the adapter trains on | Default GPUs |
|---|---|---|
| `auto` (default) | CQ if `thousandml/<model>-CQ-4bit` exists, otherwise NF4 | 48 GB or more |
| `cq` | ThousandML CQ 4-bit; stops with an error if there is no CQ checkpoint for the model | 48 GB or more |
| `nf4` | bitsandbytes NF4 4-bit: Unsloth's pre-quantized checkpoint if one is published, otherwise quantized when loaded | 48 GB or more |
| `bf16` | Full precision, no quantization | 80 GB or more |

```bash
thousandml train support-v1 --model Qwen/Qwen3.8-27B --data ... --output ...                     # CQ (auto)
thousandml train support-v1 --model Qwen/Qwen3.8-27B --precision bf16 --data ... --output ...    # full precision
thousandml train support-v1 --model mistralai/Mistral-7B-v0.3 --data ... --output ...          # no CQ yet -> NF4
```

The CLI prints the base it chose before it starts a machine. GCMP and LoRA work on all three bases. Each adapter folder gets a `thousandml.json` that records its base. The GPU defaults above assume a model the size of Qwen3.8-27B; pass `--gpus` for other sizes.

## Serve every adapter behind one endpoint

```bash
thousandml serve prod --adapters s3://my-bucket/adapters --replicas 1-4
```

- **Adapters:** every sub-folder of `--adapters` that has `adapter_config.json` is loaded at startup. All of them share one copy of the base model.
- **Endpoint:** an OpenAI-compatible API. Choose the adapter per request with `"model": "<adapter-name>"`; `"model": "base"` uses no adapter.
- **Autoscaling:** `--replicas 1-4` adds replicas as traffic grows. A fixed number such as `--replicas 1` turns it off.
- **Base:** pass the same `--model` and `--precision` you trained with. Adapters trained on a different base are skipped, with a message in the logs.
- **What vLLM can serve:**

  | Base | GCMP adapters | LoRA adapters |
  |---|---|---|
  | CQ | yes | yes |
  | BF16 | yes (adapters trained on that BF16 model) | yes |
  | NF4 | not yet | yes |

  Put GCMP and LoRA adapters in separate folders and serve them as two services.

```bash
sky serve status prod                  # shows the endpoint URL
curl http://<endpoint>/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"support-v1","messages":[{"role":"user","content":"Hi"}]}'
```

**One plain machine for testing:** `--single` skips SkyPilot's service controller and autoscaling and runs vLLM on one GPU machine. Its endpoint is `sky status --endpoint 8000 <name>`:

```bash
thousandml serve test-api --model Qwen/Qwen3-8B --adapters ./adapters --gpus A40:1 --single
curl $(sky status --endpoint 8000 test-api)/v1/models
thousandml down test-api
```

## Other commands

```bash
thousandml status            # clusters and services
thousandml logs support-v1   # follow training logs
thousandml down prod         # stop a service or cluster
thousandml train ... --dry-run   # print the SkyPilot YAML without launching
```

## Common options

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `Qwen/Qwen3.8-27B` | The model's normal Hugging Face id (a CQ or NF4 checkpoint id also works) |
| `--precision` | `auto` | `cq`, `nf4` or `bf16` (see above) |
| `--gpus` | depends on precision | Any one of these, e.g. `A100-80GB:1,A40:1` |
| `--cloud` | cheapest | `aws`, `gcp`, `azure`, `runpod`, ... |
| `--spot` | off | Use spot or preemptible GPUs |
| `--disk` | 200 GB | Boot disk size |
| `--image` | `thousandml/training-factory:latest` | Container image |

Serving only:

| Flag | Default | Meaning |
|---|---|---|
| `--single` | off | One plain machine instead of a service (no autoscaling) |
| `--replicas` | `1` | A number, or a range like `1-4` for autoscaling |
| `--max-model-len` | 8192 | Longest prompt + answer, in tokens |
| `--gpu-memory-utilization` | 0.85 | Share of GPU memory vLLM may use. It leaves room for CQ's buffers during CUDA graph capture; lower it if startup runs out of memory |
| `--vllm-args` | | Extra `vllm serve` flags. Use `=` because they start with dashes: `--vllm-args="--enforce-eager"` |

## Tested clouds

| Cloud | Train | Serve | Notes |
|---|:-:|:-:|---|
| RunPod | ✓ | ✓ | A40 48 GB, Qwen3-8B CQ + GCMP. The first launch on a host spends about 6 minutes pulling the image |

The CLI only uses standard SkyPilot features (a Docker image, file mounts, one port), so other SkyPilot clouds should work the same way. If you run it on one we haven't listed, please tell us in an [issue](https://github.com/thousandml/training-factory/issues), whether it worked or not.

**RunPod and SkyPilot 0.14:** SkyPilot reads RunPod's new port API, which can leave a running pod's SSH and service ports empty. SkyPilot then waits forever at "Waiting for instances to be ready", and `sky status --endpoint` times out. The CLI patches the installed SkyPilot before every launch to read the ports from RunPod's other API; you'll see a one-time note when it does. It pins `skypilot>=0.14.3,<0.15`.

---

## Maintainers: build and push the image

The CLI runs everything inside one image that holds training, CQ kernels, GCMP and vLLM. Build it from the repo root after pulling the LFS binaries:

```bash
git lfs pull
docker build -f docker/Dockerfile.full -t thousandml/training-factory:latest -t thousandml/training-factory:$(date +%F) .
docker push thousandml/training-factory:$(date +%F)
docker push thousandml/training-factory:latest
docker build -f docker/Dockerfile.hf -t thousandml/cq:4bit-hf . && docker push thousandml/cq:4bit-hf
```

The build fails if vLLM can't find the CQ quantization method or the GCMP multi-adapter op, or if `from transformers import Trainer` fails. The dated tag lets users pin a known-good image with `--image docker:thousandml/training-factory:<date>`.

## Maintainers: publish the CLI

Bump `version` in `cli/pyproject.toml` (PyPI never accepts the same version twice), then:

```bash
cd cli && rm -rf dist build *.egg-info
python -m build && twine check dist/*
twine upload dist/*            # username __token__, password: your PyPI API token
```
