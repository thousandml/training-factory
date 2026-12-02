# Compiled components: what they are, what they do, how to check them

Training Factory is **source-available, not open source.** Most of this repository is readable
Python and shell: the ComfyUI nodes, the AI Toolkit extension, the training and benchmark scripts,
the training-data safety check (`training/gcmp_safety.py`) and the CLI. A few parts are shipped
only as compiled binaries, because they contain ThousandML's proprietary methods. You cannot read
their source, so this page says exactly what they do and how you can check them yourself.

## The compiled files

| File | What it does |
|---|---|
| `training/gcmp.*.so` | GCMP adapter math: applying an adapter, its gradients, building its dense weight change |
| `training/_cq_training_license.*.so` | The license check (see below) |
| `training/cq_linear.*.so`, `kernel_backend.*.so`, `runtime_geometry.*.so`, `checkpoint_layout.*.so` | CQ 4-bit quantization: layers, kernels and checkpoint layout (LLM training only) |
| `inference/cq/cq_kernels.*.so`, `inference/cq/runtime_ops.*.so` | GPU kernels for serving CQ models and GCMP adapters in vLLM, and the same license check |
| `lib/utils/_cq_core.*.so` | CQ quantization core (LLM only) |

The ComfyUI and AI Toolkit integrations only use `gcmp` and `_cq_training_license`.

## Network: the only connection the compiled code makes

The license check is the only network code in the compiled files. It sends one HTTPS request when
GCMP or CQ first runs in a process, then renews it about every 5 minutes while the process keeps
running:

```
GET https://api.thousandml.com/v1/cq/license
Accept: application/json
User-Agent: thousandml-cq-quantizer/1        (thousandml-cq-runtime/1 from the vLLM kernels)
X-ThousandML-License-Key: <your key>         (only if THOUSANDML_LICENSE_KEY is set)
```

There is no request body and no query string. It does not send your images, captions, prompts,
datasets, model weights, adapters, outputs, file names, hostname, user name or hardware details.
Like any web request, the server sees your IP address.

The server answers with a short-lived signed lease (`authorized`, `expires_at`, `license_id`,
`signature`). The binary checks the Ed25519 signature with a public key built into it, so a fake
server can't grant a license, and nothing else in the answer is used. Redirects are not followed.
`THOUSANDML_LICENSE_URL` changes the address (for example, for an on-premises license server).

Other network traffic you may see comes from open Python code, not from the binaries: Hugging Face
downloads of models and of the image classifiers used by the training-data check
(`training/gcmp_safety.py`), and ComfyUI or AI Toolkit themselves.

## Check it yourself

**The files are the ones we released.** Every release has a `SHA256SUMS` file:

```bash
bash tools/make_checksums.sh --check
```

**What the binaries connect to.** Watch the network while GCMP trains or loads, for example:

```bash
# Linux: every outgoing connection made by the process (needs strace)
strace -f -e trace=connect -o gcmp_net.log python main.py      # inside ComfyUI
grep -v 'AF_UNIX' gcmp_net.log
```

or watch with `tcpdump`, Wireshark, or a firewall such as Little Snitch or OpenSnitch. Apart from
Hugging Face and ComfyUI/AI Toolkit's own traffic, you should only see `api.thousandml.com`.

**Isolation.** If you prefer not to run compiled code next to your main setup, run it in a
separate virtual environment, a container or a cloud GPU.

## Reporting

If a compiled file does anything not described here, please report it publicly on the
[issue tracker](https://github.com/thousandml/training-factory/issues) or at contact@thousandml.com.
