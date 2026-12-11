# Preparing training data: `thousandml data`

Most fine-tuning projects stall before training starts. Company data arrives as help-desk exports, email archives, Slack folders, call transcripts, PDFs and spreadsheets, and someone has to turn it into clean training examples. `thousandml data` does that work as software that runs on your own machine or in your own cloud account.

**ThousandML never sees your data.** Every command runs where you run it. The only time text leaves your machine is when you point a command at a model endpoint with `--endpoint`, and that endpoint is one you run (for example `thousandml serve` in your account, or a local vLLM). When you need help from us, send the output of `thousandml data report`: it contains counts and histograms only, no example text.

```bash
pip install "thousandml[data]"      # Excel, Parquet, PDF, databases and buckets; the rest is standard library
```

## The pipeline

```
ingest  ->  inspect  ->  convert  ->  redact  ->  check  ->  split  ->  estimate  ->  train
                                         \-> report (share this, not the data)
```

```bash
thousandml data ingest  s3://acme-ml/exports/zendesk.zip --out raw/   # copy, download, unzip, or SQL
thousandml data inspect raw/                                          # what is it? suggested recipe + preview
thousandml data convert raw/ --out data/all.jsonl                     # uses the detected recipe; asks before writing
thousandml data redact  data/all.jsonl --out data/clean.jsonl         # mask emails, phones, cards, keys
thousandml data check   data/clean.jsonl --model Qwen/Qwen3-8B --max-length 2048
thousandml data split   data/clean.jsonl --out data/                  # train.jsonl + eval.jsonl, no overlap
thousandml data estimate data/train.jsonl --model Qwen/Qwen3-8B --gpu A40 --epochs 2
thousandml train support-v1 --model Qwen/Qwen3-8B --data data/train.jsonl --eval-data data/eval.jsonl --output s3://acme-ml/adapters
```

## What the trainer reads

One JSON object per line, in one of two shapes:

```json
{"messages": [{"role": "system", "content": "You are Acme support."}, {"role": "user", "content": "How do I reset my password?"}, {"role": "assistant", "content": "Go to Settings > Security and click Reset."}]}
{"text": "Plain text for continued training on company documents."}
```

Chat rows keep their messages. The trainer applies the model's own chat template, so the same file works for Qwen, Llama, Gemma and other models. Vision models also accept `{"type": "image", "path": "..."}` parts inside `content`.

## Sources and recipes

A **recipe** says how one kind of raw data becomes training rows. `thousandml data inspect` picks one for you and fills in the fields it could recognize; you can always choose one yourself with `--recipe`.

| What you have | Recipe | Notes |
|---|---|---|
| A table with question and answer columns (CSV, Excel, JSON, JSONL, Parquet, SQL) | `qa-pairs`, `faq` | `--map prompt=question,response=answer`. A field can be a template: `--map 'prompt={subject}\n\n{body}'` |
| Labeled text (intents, routing, sentiment, categories) | `classification` | `--map text=utterance,label=intent`. The instruction lists every label found |
| Help-desk or chat export with one row per message | `support-tickets` | `thread`, `order`, `role`, `text` columns plus a `role_map` (customer -> user, agent -> assistant, bot -> drop) |
| Zendesk ticket export | `zendesk` | Requester is the user, other authors are agents, internal notes skipped, solved/closed tickets only by default |
| Intercom conversations export | `intercom` | Notes, assignments and other events skipped |
| One row per conversation with a list of messages (OpenAI-style logs, chat widgets) | `chat-logs` | Fields of the message list are set with `--map messages=...,role=...,text=...` |
| ShareGPT data | `sharegpt` | |
| Slack workspace export | `slack` | `--set assistant_users=[U02ABC,jane]`. Each thread becomes a conversation |
| Email archives (.mbox, .eml) | `email-threads` | `--set assistant_addresses=["@acme.com"]`. Threads rebuilt from headers, quoted history and signatures removed |
| WhatsApp "Export chat" files | `whatsapp` | `--set assistant_names=["Acme Support"]`. A gap of 6 hours starts a new conversation |
| Call or meeting transcripts (.vtt, .srt, .txt with "Speaker: text") | `call-transcripts` | `role_map` maps speaker labels or names |
| Documents (PDF, Word, PowerPoint, HTML, Markdown, text) | `docs-to-text` | Plain-text chunks for continued training (the model learns the content) |
| Documents, when you want chat examples | `docs-to-qa` | A model you run writes grounded Q&A pairs from each chunk (`--endpoint`). Same as `thousandml data synth` |
| Plain text column | `text` | Continued training |
| Images for image adapters | `image-folder` | Same-name `.txt` captions, a metadata table, one fixed caption, or auto-captions from a vision model you run |

List them with `thousandml data recipes`. Print one with `thousandml data recipes support-tickets`, save it, edit it and pass the file: `--recipe my-recipe.yaml`.

### Changing a recipe from the command line

- `--map key=value,...` sets field names, for example `--map thread=case_id,text=body_text`.
- `--set key=value` sets any parameter, parsed as YAML: `--set 'where={status: [solved, closed]}'`, `--set 'role_map={agent: assistant, customer: user, bot: drop}'`, `--set min_answer_chars=40`.
- `--system "You are Acme support."` adds a system prompt to every example.
- `where` keeps only matching rows. A value that starts with `!` excludes, e.g. `where={channel: "!internal"}`.

### Cleanup applied to every conversation

Consecutive messages from the same side are merged. Empty and dropped messages are removed, and so are leading assistant greetings. The conversation is cut so that it ends on an assistant reply. Conversations without a real exchange are dropped. Settings: `min_assistant_turns`, `min_answer_chars`, `max_messages`, `keep_leading_assistant`. Exact duplicate examples are removed. `convert` prints how many rows were dropped and why.

### Re-running a conversion

Every `convert` saves the settings it used next to the output (`OUT.mapping.yaml`). Next month's export goes through the same steps with:

```bash
thousandml data convert raw-february/ --mapping data/all.mapping.yaml --out data/feb.jsonl
```

### Help from a model you run (optional)

Three steps can use a model at an OpenAI-compatible endpoint that you run:

- `docs-to-qa` and `thousandml data synth` write question and answer pairs grounded in each document chunk.
- `image-folder` auto-captions images that have no caption (needs a vision model).
- `inspect` asks the model to suggest a mapping when it cannot recognize a table's columns.

```bash
thousandml serve helper --model Qwen/Qwen3-8B --single                 # or: vllm serve Qwen/Qwen3-8B
thousandml data synth docs/ --endpoint http://HOST:8000/v1 --out data/synthetic.jsonl
```

The CLI warns when the endpoint is not on a private network. Generated answers can be wrong; read a sample before training.

## Commands

| Command | What it does |
|---|---|
| `ingest SOURCE --out DIR` | Copies a file or folder, downloads from `s3://`, `gs://`, `az://` or `https://`, extracts zip and tar archives (with path checks), or runs `--query` against a database URL (`sqlite:///file.db` built in; `postgresql://`, `mysql://` and others with SQLAlchemy and the driver) and saves the rows as CSV. |
| `inspect SOURCE` | Detects the source type, shows the columns (fill rate, length, distinct values, an example), recognized author values and speakers, suggests a recipe and settings, previews three converted examples and prints the convert command. `--save FILE` writes the suggestion as a mapping file. |
| `convert SOURCE` | Runs a recipe (detected, `--recipe`, or `--mapping`), shows three examples and asks before writing. `--to chat` (default for conversations), `--to text` (continued training) or `--to completion` (prompt and response as one text, for base models). `--limit N` for a quick try. |
| `synth DOCS --endpoint URL` | Shortcut for the `docs-to-qa` recipe. |
| `redact FILE --out FILE` | Masks emails, phone numbers, card numbers (Luhn-checked), IBANs, US SSNs, IP addresses and API keys. `--names` also masks person names and places with Microsoft Presidio (`pip install "thousandml[pii]"`). `--pattern ACCOUNT=ACC-\d{8}` adds your own rules. Writes counts (never values) to `OUT.redact.json`. |
| `check FILE` | Validates every row against the training format, flags duplicates, examples that end on a user message, the same question with different answers and rows longer than `--max-length`. With `--model` it counts tokens with the real tokenizer and shows the first examples rendered with the model's chat template. Exits 1 when there are errors. |
| `split FILE --out DIR` | Removes duplicates, shuffles and writes `train.jsonl` and `eval.jsonl` (10% capped at 500 by default). Eval rows whose first question also appears in train are dropped, so the eval score is honest. |
| `estimate FILE` | Steps, training tokens, time and GPU cost for a model, GPU type and settings. Uses 6 × parameters × tokens, an assumed utilization (`--mfu`, default 0.3) and the current GCMP training overhead. MoE models count active parameters. Rough, about ±2×; run `--max-steps 20` to measure. |
| `report FILE` | Writes `FILE.report.json` and `.html` with counts, token statistics, a length histogram, turns per example, issues and redaction counts. No example text. This is what to send ThousandML for support. |
| `recipes [NAME]` | Lists the recipes or prints one. |

## Limits

- Files are read into memory. That is fine for exports up to a few million messages; larger sources should be split, or queried in parts with `ingest --query`.
- Redaction is a helper, not a compliance guarantee. Rules miss unusual formats, and name detection is statistical. Spot-check samples, and keep your own review process for regulated data.
- Conversation exports vary between accounts and versions. If a bundled recipe does not fit, print it, edit the field names and use the file.
- Image datasets keep one image per example. Aspect-ratio bucketing is left to the image trainer.

## Planned

- `thousandml eval`: compare the base model and the fine-tune on your held-out set.
- Streaming conversion for very large sources.
- More presets: Freshdesk, Help Scout, HubSpot, Salesforce cases, Microsoft Teams.
- Multimodal chat conversion (image + text conversations).
