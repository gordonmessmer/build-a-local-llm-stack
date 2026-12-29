# Tutorial: A Local Coding Agent on Fedora with an AMD GPU

This tutorial builds a complete local LLM stack on Fedora using only containers. It works the same way on Fedora Workstation and on Fedora Atomic desktops (Silverblue, Kinoite, and others), because everything it uses, Podman and Toolbx, comes preinstalled on both. Nothing is installed on the host system.

By the end, you will have:

- **llama.cpp** (`llama-server`) running in a ROCm container as a background service that starts when you log in
- **Qwen3.8-27B**, an open-weight model with strong coding and tool-calling ability, running entirely on your GPU
- **Goose**, a terminal coding agent, installed in a Toolbx container and connected to your local model

If you haven't already, read the companion [decision guide](local-llm-stack-decision-guide.md). It explains the terms used here (quantization, KV cache, context window, and so on) and the alternatives at each layer of the stack.

> **Thank you, AMD.** Partners at AMD are generously supporting testing and development of ROCm and AI tools in Fedora, including donations of hardware to the Fedora Project.

<!-- DRAFT: Not yet tested. Items marked VERIFY need confirmation on real hardware. -->

---

## The stack

| Layer | Choice | Why |
|---|---|---|
| Hardware | AMD Radeon GPU with 24–32 GB of VRAM, using ROCm | Enough memory to hold a 27B model and a long context entirely on the GPU |
| Inference engine | llama.cpp (`llama-server`) | Best fit for a single user; supports KV cache quantization and GGUF models |
| Management | Podman Quadlet (a systemd user service) | Works identically on Workstation and Atomic desktops; no extra tools to install |
| Model | Qwen3.8-27B, Q4_K_M quantization (~17 GB) | Strong coding and agentic results for its size; memory-efficient context; Apache 2.0 license |
| Client | Goose, in a Toolbx container | Terminal agent with tool use and MCP extensions; packaged in Fedora |

```
┌──────────────────────── your Fedora host ────────────────────────┐
│                                                                  │
│  ┌── Toolbx container ──┐        ┌── Podman container ────────┐  │
│  │  goose               │  HTTP  │  llama-server (ROCm)       │  │
│  │  (your projects in   ├───────►│  localhost:8080            │  │
│  │   your home dir)     │        │  Qwen3.8-27B on the GPU    │  │
│  └──────────────────────┘        └──────────┬─────────────────┘  │
│                                             │ /dev/kfd, /dev/dri │
│                                       ┌─────┴─────┐              │
│                                       │ AMD GPU   │              │
│                                       └───────────┘              │
└──────────────────────────────────────────────────────────────────┘
```

---

## What you need

- **Fedora 44 or later**, Workstation or an Atomic desktop.
- **An AMD Radeon GPU with 24–32 GB of VRAM**, such as the Radeon RX 7900 XTX (24 GB) or Radeon AI PRO R9700 (32 GB). The llama.cpp ROCm image supports RDNA2 (gfx1030), RDNA3 (gfx1100–gfx1102), RDNA3.5 (gfx1150, gfx1151), and RDNA4 (gfx1200, gfx1201) GPUs, among others. With a 16 GB GPU, follow along but choose a smaller model in [Step 3](#step-3-create-the-llama-server-service).
- **About 35 GB of free disk space**: roughly 8 GB to download the ROCm container image (more once unpacked) and 17 GB for the model.
- **A fast internet connection** for the first download.
- Comfort with copying commands into a terminal and editing text files.

Commands in this tutorial run as your normal user unless they start with `sudo`.

---

## Step 1: Check that the GPU is ready

Fedora's kernel includes the `amdgpu` driver, so there's nothing to install. The container needs two device files from the host:

- `/dev/kfd`: the ROCm compute interface
- `/dev/dri/renderD*`: the GPU render node

Check that they exist:

```
ls -l /dev/kfd /dev/dri/renderD*
```

You should see output similar to:

```
crw-rw-rw-. 1 root render 234,   0 Dec 13 09:12 /dev/kfd
crw-rw-rw-. 1 root render 226, 128 Dec 13 09:12 /dev/dri/renderD128
```

The `crw-rw-rw-` permissions mean any local user can open the devices, which is Fedora's default. If you see `crw-rw----` instead, add yourself to the `render` group (on Atomic desktops, copy the group into `/etc/group` first, as the decision guide describes), then log out and back in.

<!-- VERIFY: Default device permissions on a Fedora system with an AMD GPU (expected 0666 per systemd's group-render-mode default). -->

If you have more than one `renderD` device, you probably have both an integrated GPU (in your CPU) and a discrete GPU. That's fine; see [Troubleshooting](#troubleshooting) if the wrong one gets used.

The service you'll create in Step 3 turns off SELinux labeling for its one container, because ROCm needs access that Fedora's default policy doesn't give containers.

<details>
<summary>Why ROCm needs an SELinux change, and the alternative</summary>

Fedora's SELinux policy lets containers *open* `/dev/kfd`, but not memory-map it, which ROCm requires. If ROCm can't map the device, llama.cpp fails with a confusing out-of-memory message. There are two ways to allow it:

1. **Disable SELinux labeling for this one container** (`SecurityLabelDisable=true` in the service file). This is what this tutorial does, and what RamaLama does for its GPU containers. The container still runs rootless, with all Linux capabilities dropped, and its server is only reachable from your own computer.
2. **Allow all containers to use all devices**, system-wide:

   ```
   sudo setsebool -P container_use_devices on
   ```

   This avoids disabling labeling, but applies to every container on the system.

Option 1 limits the change to the one container that needs it.

</details>

---

## Step 2: Download the engine image

The llama.cpp project publishes official container images. The ROCm image is large (about 8 GB), so download it before creating the service. That way the first service start won't time out:

```
podman pull ghcr.io/ggml-org/llama.cpp:server-rocm
```

Then check that ROCm inside the container can see your GPU:

```
podman run --rm \
  --device /dev/kfd --device /dev/dri \
  --security-opt label=disable \
  ghcr.io/ggml-org/llama.cpp:server-rocm --list-devices
```

You should see your GPU listed with its name and memory size, for example:

```
Available devices:
  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)
```

<!-- VERIFY: --list-devices output format with the ROCm image. -->

If no ROCm device appears, see [Troubleshooting](#troubleshooting) before continuing.

<details>
<summary>About image tags</summary>

`server-rocm` always points to the newest build. llama.cpp also publishes pinned tags: stable releases such as `server-rocm-v1.2.0`, and numbered prerelease builds such as `server-rocm-b13209`. If you want to control exactly when the engine changes, use a stable release tag. Note that the upstream project builds its GPU images automatically but does not test them on GPUs, so a pinned tag that works for you is valuable.

</details>

---

## Step 3: Create the llama-server service

[Quadlet](https://docs.podman.io/en/latest/markdown/podman-systemd.unit.5.html) lets you describe a container in a small text file, and systemd then manages it like any other service. User Quadlet files live in `~/.config/containers/systemd/`.

Create the directory:

```
mkdir -p ~/.config/containers/systemd
```

Create `~/.config/containers/systemd/llama-server.container`:

```ini
[Unit]
Description=llama.cpp server (ROCm) with Qwen3.8-27B

[Container]
Image=ghcr.io/ggml-org/llama.cpp:server-rocm
ContainerName=llama-server

# GPU access (see Step 1 for why SELinux labeling is disabled)
AddDevice=/dev/kfd
AddDevice=/dev/dri
SecurityLabelDisable=true

# Hardening
# VERIFY: model download and loading work with all capabilities dropped
DropCapability=all
NoNewPrivileges=true

# Only reachable from this computer
PublishPort=127.0.0.1:8080:8080

# Store downloaded models in a volume
Volume=llm-models:/models
Environment=LLAMA_CACHE=/models

# Model and settings
# VERIFY: Quadlet accepts backslash line continuations in Exec=
Exec=-hf unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M \
     --no-mmproj \
     --alias qwen3.8-27b \
     --ctx-size 65536 \
     --n-gpu-layers all \
     --flash-attn on \
     --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

[Service]
# Allow time for the image to be pulled if it is not already present
TimeoutStartSec=900
Restart=on-failure

[Install]
WantedBy=default.target
```

<details>
<summary>What each setting does</summary>

| Setting | Meaning |
|---|---|
| `-hf unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` | Download the Q4_K_M quantization from this Hugging Face repository on first start. Qwen doesn't publish its own GGUF files for this model; unsloth's conversion is widely used. Its `UD-Q4_K_M` file is unsloth's "dynamic" variant of Q4_K_M, which keeps the most sensitive layers at higher precision. Other conversions, such as `ggml-org/Qwen3.8-27B-GGUF`, work too (its plain Q4_K_M is about 19 GB, which leaves less room for context on a 24 GB GPU). |
| `--no-mmproj` | Skip the vision component (~0.9 GB). Remove this option if you want to send images to the model. |
| `--alias qwen3.8-27b` | The model name clients use to refer to this model. |
| `--ctx-size 65536` | Allocate a 64K-token context window. See the table below. |
| `--n-gpu-layers all` | Put the whole model on the GPU. |
| `--flash-attn on` | Use flash attention (faster, less memory; required for a quantized V cache). |
| `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` | Sampling settings that Qwen recommends for this model in thinking mode. |
| `PublishPort=127.0.0.1:8080:8080` | Only programs on this computer can reach the server. |
| `Volume=llm-models:/models` | Store downloaded models in a Podman volume named `llm-models`, which Podman creates the first time the service starts. Models in the volume survive container updates, so they're only downloaded once. |

</details>

### Choosing the context size

The settings above suit a 24 GB GPU. With a 32 GB GPU, use `--ctx-size 131072` for a longer context, and use the same number for `GOOSE_CONTEXT_LIMIT` in Step 5.

<details>
<summary>How to fit the context to your GPU</summary>

The context window is the most important setting to fit to your GPU. Qwen3.8-27B needs about 64 KiB of KV cache per token at f16, half that at `q8_0`. The model itself takes about 17 GB, and llama.cpp needs another 1–2 GB of working memory. If your desktop also runs on this GPU, leave about 1 GB for it.

| Your VRAM | Suggested settings | KV cache size | Total (approx.) |
|---|---|---|---|
| 24 GB | `--ctx-size 65536` (f16 cache, the default) | ~4 GiB | ~22 GB |
| 24 GB, longer sessions | `--ctx-size 131072 --cache-type-k q8_0 --cache-type-v q8_0` | ~4 GiB | ~22 GB |
| 32 GB | `--ctx-size 131072` (f16 cache) | ~8 GiB | ~26 GB |
| 32 GB, maximum | `--ctx-size 262144 --cache-type-k q8_0 --cache-type-v q8_0` | ~8 GiB | ~26 GB |

Qwen recommends a context of at least 128K tokens to get the most out of the model's thinking mode, but 64K is plenty for most agent tasks. If you have a 16 GB GPU, replace the model with `unsloth/Qwen3.6-35B-A3B-GGUF` and offload some experts to the CPU (`--n-cpu-moe 10`, adjusting the number until it fits), or use a smaller model such as Gemma 4 12B.

</details>

<!-- VERIFY: Actual VRAM use at each setting with `--no-mmproj`; whether q8_0 KV is slower than f16 on RDNA4 in current builds (an issue about this was fixed in September 2026). -->

---

## Step 4: Start the service and download the model

Tell systemd about the new file, then start the service:

```
systemctl --user daemon-reload
systemctl --user start llama-server
```

On the first start, llama-server downloads the model (about 17 GB). Watch its progress in the log:

```
journalctl --user -u llama-server -f
```

When the model has loaded, you'll see lines similar to these (press Ctrl+C to stop watching):

```
load_tensors: offloaded 65/65 layers to GPU
...
main: server is listening on http://0.0.0.0:8080 - starting the main loop
```

The address `0.0.0.0` is inside the container; the `PublishPort` setting limits it to `127.0.0.1` on your host.

<!-- VERIFY: Exact log lines for a ROCm load of Qwen3.8-27B. -->

The service starts automatically when you log in, because of the `[Install]` section in its file.

<details>
<summary>Running the server when you aren't logged in</summary>

Quadlet services are enabled by their `[Install]` section, so you don't need `systemctl enable`. If you want the server running even when you aren't logged in (for example, on a headless machine), enable *lingering* for your user:

```
sudo loginctl enable-linger $USER
```

</details>

### Check that it works

Check the server's health:

```
curl http://localhost:8080/health
```

The response should be `{"status":"ok"}`. While the model is still loading, the server reports that it's unavailable instead.

List the available models:

```
curl http://localhost:8080/v1/models
```

The response should include `"id":"qwen3.8-27b"`.

Ask a question through the OpenAI-compatible API:

```
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "What is 17 times 6? Answer with just the number."}]
  }'
```

The reply is JSON. Look for `"content":"102"`. Because Qwen3.8 thinks before answering, the response also contains a `reasoning_content` field with the model's reasoning.

You can also open **http://localhost:8080** in a web browser. llama-server includes a simple chat interface, which is handy for quick tests.

### Check that it's running on the GPU

The log line `offloaded 65/65 layers to GPU` means the whole model is on the GPU. You can also check how much video memory is in use, without installing anything:

```
cat /sys/class/drm/card*/device/mem_info_vram_used
```

This prints the bytes of VRAM in use for each GPU. With the model loaded, it should be around 20–22 billion on a 24 GB card.

<!-- VERIFY: Layer count for Qwen3.8-27B (64 transformer layers + output = 65?). -->

---

## Step 5: Install Goose in a Toolbx container

[Toolbx](https://containertoolbx.org/) creates a Fedora container that shares your home directory, network, and user account, so it feels like part of your system. It's the standard way to install command-line tools on Atomic desktops, and it works the same on Workstation.

Create and enter a toolbox for your AI tools:

```
toolbox create ai
toolbox enter ai
```

Your prompt changes to show that you're inside the toolbox. Install Goose from the Fedora repositories:

```
sudo dnf install goose
goose --version
```

Fedora currently packages Goose 1.45. Upstream Goose releases are newer, and the online documentation describes the newest version, so some options there may not apply.

### Connect Goose to llama-server

Goose can talk to any OpenAI-compatible server. Configure it with environment variables. Because Toolbx shares your home directory, you can put them in a file that your shell reads at startup. Fedora's default `~/.bashrc` reads every file in `~/.bashrc.d/`:

```
mkdir -p ~/.bashrc.d
nano ~/.bashrc.d/goose-local.sh
```

Add these lines:

```bash
# Goose: use the local llama-server
export GOOSE_PROVIDER=openai
export OPENAI_HOST=http://localhost:8080
export OPENAI_API_KEY=local        # placeholder; llama-server doesn't check it
export GOOSE_MODEL=qwen3.8-27b
export GOOSE_CONTEXT_LIMIT=65536   # match --ctx-size in llama-server.container
export GOOSE_MODE=approve          # ask before every action
```

Save the file (in nano, press Ctrl+O, Enter, then Ctrl+X), then load it into your current shell:

```
source ~/.bashrc.d/goose-local.sh
```

<details>
<summary>What each setting does</summary>

- **`GOOSE_PROVIDER=openai`** with **`OPENAI_HOST`**: use Goose's OpenAI provider, but send requests to your local server instead of OpenAI.
- **`OPENAI_API_KEY`**: Goose requires a value, but llama-server doesn't check it unless you start it with `--api-key`.
- **`GOOSE_CONTEXT_LIMIT`**: tells Goose how big the context window is, so it can summarize the conversation before it overflows. Keep it equal to `--ctx-size`.
- **`GOOSE_MODE`**: how much Goose does without asking. `approve` asks before every tool call; `smart_approve` asks only before actions that change things; `auto` never asks. Start with `approve` until you trust the setup.

Setting the API key in an environment variable also keeps Goose from needing the system keyring, which isn't always reachable from inside a container.

</details>

<!-- VERIFY: Goose 1.45 starts with only these environment variables, without prompting to run `goose configure`. -->

---

## Step 6: Give Goose its first task

Make a scratch directory for testing, still inside the toolbox:

```
mkdir -p ~/goose-test && cd ~/goose-test
goose session
```

Goose starts with its built-in *developer* extension, which provides tools to read and write files and run shell commands. Try a task with clear steps and a result you can check:

```
Create a Python module fizzbuzz.py with a function fizzbuzz(n) that returns the
FizzBuzz sequence from 1 to n as a list of strings. Then create test_fizzbuzz.py
with unittest tests for it, and run the tests.
```

Because `GOOSE_MODE` is `approve`, Goose asks for confirmation before it writes each file and before it runs the tests. Read each request before approving it. When it's done, Goose should report that the tests pass.

Leave the session with `exit` or Ctrl+D, then check the result yourself:

```
ls
python3 -m unittest -v
```

<!-- VERIFY: Goose 1.45 enables the developer extension by default; otherwise use `goose session --with-builtin developer`. -->

<details>
<summary>What to expect</summary>

- **Thinking takes time.** Qwen3.8 reasons before every answer and every tool call. On an RX 7900 XTX, expect generation speeds of roughly 30–40 tokens per second, plus a few seconds of prompt processing at the start of each turn.
- **Long sessions slow down.** Each turn sends the whole conversation back to the model. llama-server reuses work from earlier turns where it can, but with hybrid models such as Qwen3.8 it sometimes has to reprocess the full prompt.
- **Small steps work best.** Local models are capable but less reliable than the largest cloud models. Break big tasks into smaller ones and check the results.

</details>

<!-- VERIFY: Measured tokens/s on RX 7900 XTX and R9700. -->

---

## Customizing the stack

To change any llama-server setting, edit `~/.config/containers/systemd/llama-server.container`, then reload and restart:

```
systemctl --user daemon-reload
systemctl --user restart llama-server
```

<details>
<summary>Turn thinking off for faster replies</summary>

Thinking improves accuracy on hard problems but makes every response slower. To turn it off for all requests, add `--reasoning off` to `Exec=` and switch to Qwen's recommended settings for non-thinking mode:

```ini
Exec=-hf unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M \
     --no-mmproj \
     --alias qwen3.8-27b \
     --ctx-size 65536 \
     --n-gpu-layers all \
     --flash-attn on \
     --reasoning off \
     --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5
```

As a middle ground, `--reasoning-budget 2048` limits how many tokens the model may spend thinking. Qwen3.8 doesn't support the `/think` and `/no_think` prompt commands used by earlier Qwen models.

</details>

<details>
<summary>Try a different model</summary>

Replace the `-hf` line (and the `--alias`, and `GOOSE_MODEL` to match), and use the sampling settings each model's card recommends. For example:

| Model | `-hf` value | Notes |
|---|---|---|
| Muse Glimmer 1.5 30B | `unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL` | Dense; stronger coding results; ~16 GB. Its very small KV cache fits a 128K context on a 24 GB GPU without `q8_0`. Very new (December 2026). Sampling: `--temp 1.0 --top-p 0.95 --top-k 64` |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | MoE; fast, newer, with much stronger coding results. About 24 GB in GPU memory, so 32 GB GPUs only. Also add `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, which leaves its 11.5 GB n-gram embedding table on disk. Same sampling settings as Qwen3.8-27B |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M` | MoE; much faster, somewhat less capable; ~24 GB, so best on 32 GB GPUs |
| Gemma 4 26B-A4B | `unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M` | MoE; fast; very small KV cache allows long contexts |
| gpt-oss-20b | `ggml-org/gpt-oss-20b-GGUF` | MoE; ~14 GB; fits 16 GB GPUs |

<!-- VERIFY: Repository names and quantization tags for the alternative models; Muse Glimmer 1.5 and Qwen4-35B-A3B work in llama.cpp v1.2.0 with ROCm; Qwen4's n-gram table stays out of GPU memory with these flags. -->

Downloaded models stay in the `llm-models` volume. To see how much space they use:

```
podman system df -v | grep llm-models
```

</details>

<details>
<summary>Use the Vulkan backend instead of ROCm</summary>

llama.cpp also publishes a much smaller Vulkan image (about 0.3 GB). On some GPUs, Vulkan is as fast as ROCm or more stable. To try it, change the image and remove the ROCm device:

```ini
Image=ghcr.io/ggml-org/llama.cpp:server-vulkan
AddDevice=/dev/dri
```

Remove the `AddDevice=/dev/kfd` line. Vulkan only needs `/dev/dri`, which Fedora's default SELinux policy already allows containers to use, so you may also be able to remove `SecurityLabelDisable=true`.

<!-- VERIFY: Vulkan image works without SecurityLabelDisable on Fedora. -->

</details>

<details>
<summary>Keep the engine up to date</summary>

Podman can update the container automatically when a new image is published. Add this line to the `[Container]` section:

```ini
AutoUpdate=registry
```

Then enable Podman's update timer, which checks once a day:

```
systemctl --user enable --now podman-auto-update.timer
```

If an update causes problems, switch `Image=` to a pinned tag that worked.

</details>

<details>
<summary>Require an API key</summary>

The server only listens on `127.0.0.1`, so other computers can't reach it. Other users and programs on the same computer can. To require a key, add `--api-key` followed by a secret of your choice to `Exec=`, and set the same value in `OPENAI_API_KEY` for Goose.

</details>

---

## Troubleshooting

<details>
<summary>Show troubleshooting tips</summary>

**The service fails to start, or times out.**
Check the log with `journalctl --user -u llama-server -e`. If the image wasn't downloaded beforehand, run `podman pull ghcr.io/ggml-org/llama.cpp:server-rocm` and start the service again. If systemd reports that the unit doesn't exist, check the file name and location, then run `systemctl --user daemon-reload`. You can see what Quadlet generated with `/usr/libexec/podman/quadlet -dryrun -user`.

**An out-of-memory or "memory critical" error, even though the GPU has plenty of free memory.**
This usually means SELinux blocked ROCm from mapping `/dev/kfd`. Check that the service file includes `SecurityLabelDisable=true`. To confirm, look for recent denials with `sudo ausearch -m avc -ts recent`.

**The model doesn't fit (a real out-of-memory error).**
Reduce `--ctx-size`, add `--cache-type-k q8_0 --cache-type-v q8_0`, close other programs that use the GPU, or choose a smaller model.

**No ROCm device found, or the wrong GPU is used.**
If your system has both an integrated and a discrete AMD GPU, ROCm may try to use both, which can cause crashes. Limit it to the discrete GPU by adding this line to the `[Container]` section (the number is the device's position in the `--list-devices` output from Step 2):

```ini
Environment=HIP_VISIBLE_DEVICES=0
```

If your GPU isn't on the supported list, you may be able to use `HSA_OVERRIDE_GFX_VERSION` (see the decision guide), or switch to the Vulkan image.

**The output is garbled or nonsense.**
Try the Vulkan image. If Vulkan output is correct, the problem is in the ROCm path for your GPU; please report it (see below).

**Goose can't connect.**
Make sure you're inside the toolbox and the server is healthy: `curl http://localhost:8080/health`. Check that the environment variables are set: `env | grep -E 'GOOSE|OPENAI'`. If they're missing, run `source ~/.bashrc.d/goose-local.sh`.

**Goose shows tool calls as text instead of running them.**
Occasionally, a Qwen model writes a tool call without the markers llama-server needs to recognize it, so it appears in the reply instead. This is a known llama.cpp issue. Try again, or update to a newer image.

**Responses are very slow.**
Check that the whole model is on the GPU (the `offloaded ... layers to GPU` line in the log). If only some layers are offloaded, the model plus context doesn't fit; reduce the context size. Also consider turning thinking off for routine tasks.

</details>

---

## A word on safety

- **The agent acts as you.** Goose can read and change any file your user account can, and run any command. A toolbox is a convenience, not a security boundary: it shares your home directory. Keep `GOOSE_MODE=approve` until you're comfortable, work in project directories under version control, and review changes before committing them.
- **The model can be confidently wrong.** Check code and commands, especially anything that deletes data or touches the system.
- **Your data stays local.** Once the model is downloaded, prompts and files never leave your computer. The server is only reachable from `localhost`.

---

## Removing everything

<details>
<summary>Show how to remove the stack</summary>

To remove the whole stack:

```
# Stop the service and remove the Quadlet files
systemctl --user stop llama-server
rm ~/.config/containers/systemd/llama-server.container
systemctl --user daemon-reload

# Remove the downloaded models and the engine image
podman volume rm llm-models
podman rmi ghcr.io/ggml-org/llama.cpp:server-rocm

# Remove the toolbox and Goose configuration
toolbox rm --force ai
rm -r ~/.bashrc.d/goose-local.sh ~/.config/goose ~/.local/share/goose
```

</details>

---

## Share your results

The Fedora AI/ML SIG wants to hear how this works on your hardware. Post your results on [Fedora Discussion](https://discussion.fedoraproject.org/) with the `ai-ml-sig` tag, or join `#ai-ml:fedoraproject.org` on Matrix. Include your GPU model, VRAM, context size, KV cache type, and the tokens per second that llama-server reports in its log.

---

## References

- llama.cpp container images: https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md
- llama-server options: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Podman Quadlet documentation: https://docs.podman.io/en/latest/markdown/podman-systemd.unit.5.html
- Qwen3.8-27B model card: https://huggingface.co/Qwen/Qwen3.8-27B
- unsloth Qwen3.8-27B GGUF files: https://huggingface.co/unsloth/Qwen3.8-27B-GGUF
- Toolbx: https://containertoolbx.org/
- Goose documentation: https://goose-docs.ai/
- Goose OpenAI-compatible providers: https://goose-docs.ai/docs/getting-started/providers/
- RamaLama (for comparison; generates similar Quadlet files): https://github.com/containers/ramalama
- container-selinux policy: https://github.com/containers/container-selinux
