# thousandml

Fine-tune and serve open LLMs on **your own cloud account** with one command. `thousandml` starts a GPU on RunPod, AWS, GCP, Azure, Kubernetes or another [SkyPilot](https://github.com/skypilot-org/skypilot) cloud, trains a GCMP adapter (or LoRA) on your data, and serves it behind an OpenAI-compatible endpoint. Your data, adapters and credentials stay in your account.

```bash
pip install "thousandml[runpod]"        # or [aws], [gcp], [azure], [kubernetes]
thousandml check                        # shows which clouds your credentials can use
```

Train on a JSONL file (`{"text": ...}` or `{"messages": [...]}` per line):

```bash
thousandml train my-first --model Qwen/Qwen3-8B --data ./train.jsonl --output ./adapters \
  --max-steps 200 --cloud runpod --gpus A40:1 --disk 100
rsync -Pavz my-first:/outputs/my-first ./adapters/
thousandml down my-first
```

Start from raw data instead. `thousandml data` turns help-desk exports, email, Slack, WhatsApp, call transcripts, documents, spreadsheets and image folders into that format, on your machine:

```bash
thousandml data inspect ./exports/            # what is it? suggested recipe + three converted examples
thousandml data convert ./exports/ --out train_all.jsonl
thousandml data redact train_all.jsonl --out clean.jsonl && thousandml data check clean.jsonl --model Qwen/Qwen3-8B
thousandml data split clean.jsonl --out data/
```

Recipes, options and the privacy model: [docs/DATA.md](https://github.com/thousandml/training-factory/blob/main/docs/DATA.md).

Serve it and choose the adapter per request by name:

```bash
thousandml serve my-api --model Qwen/Qwen3-8B --adapters ./adapters --cloud runpod --gpus A40:1 --disk 100 --single
curl $(sky status --endpoint 8000 my-api)/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "my-first", "messages": [{"role": "user", "content": "Hi"}]}'
thousandml down my-api
```

Tested on RunPod with one A40: Qwen3-8B on the CQ 4-bit base, 20 GCMP training steps in 58 s, 6.8 GiB peak GPU memory, a 2.9 MB adapter.

All options, buckets and autoscaling: [docs/CLOUD.md](https://github.com/thousandml/training-factory/blob/main/docs/CLOUD.md). Results and the rest of Training Factory: [github.com/thousandml/training-factory](https://github.com/thousandml/training-factory).

The CLI itself is plain Python. The training and serving image it runs contains compiled ThousandML components and is free during early access; see the repository's [LICENSE.md](https://github.com/thousandml/training-factory/blob/main/LICENSE.md).
