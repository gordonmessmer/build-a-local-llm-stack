# Choosing a Local LLM Stack on Fedora: A Decision Guide

Running a large language model (LLM) on your own computer keeps your prompts and data on your machine, works offline, and costs nothing per token. It also involves a surprising number of choices. This guide breaks those choices into layers, explains the vocabulary you will run into along the way, and describes how each choice affects speed, accuracy, and the hardware you need.

This is a decision guide, not a step-by-step tutorial. A companion tutorial will walk through one complete stack (AMD GPU, ROCm, containers, and a terminal agent) from start to finish.

> **Information current as of December 2026.** Local AI moves quickly. Model names, default settings, and package versions in this guide will age; the concepts will not. Commands shown here are illustrative; check the documentation for the version you install.

---

## Contents

1. [Key terms](#1-key-terms)
2. [How memory and speed work](#2-how-memory-and-speed-work)
3. [The layers of a local LLM stack](#3-the-layers-of-a-local-llm-stack)
4. [Layer 0: Hardware and GPU drivers](#4-layer-0-hardware-and-gpu-drivers)
5. [Layer 1: Inference engine](#5-layer-1-inference-engine)
6. [Layer 2: Management layer](#6-layer-2-management-layer)
7. [Layer 3: Model](#7-layer-3-model)
8. [Layer 4: Client](#8-layer-4-client)
9. [Tuning settings worth knowing](#9-tuning-settings-worth-knowing)
10. [Example stacks](#10-example-stacks)
11. [Security and privacy notes](#11-security-and-privacy-notes)
12. [Getting help and contributing results](#12-getting-help-and-contributing-results)
13. [Sources](#13-sources)

---

## 1. Key terms

You do not need to memorize these, but most of the choices later in this guide come back to them.

### Models and their size

**Large language model (LLM).** A neural network trained to predict the next piece of text. Everything an LLM "knows" is stored in its weights.

**Weights / parameters.** The numbers that make up the model. Model sizes are quoted in billions of parameters: "27B" means about 27 billion. More parameters generally means more knowledge and better reasoning, and always means more memory.

**Open-weight model.** A model whose weights you can download and run yourself. "Open weight" is not the same as "open source": the training data and code are usually not published, and licenses vary (see [Licenses](#licenses)).

**Dense model.** A model that uses every parameter to produce every token. A 27B dense model does 27 billion parameters' worth of math per token.

**Mixture of Experts (MoE).** A model split into many smaller "expert" sub-networks, where a router picks only a few experts for each token. MoE models are described with two numbers: total and active parameters. For example, Gemma 4 26B-A4B has about 26B total parameters but only about 4B *active* per token. You need memory for all of the parameters, but each token only costs as much compute and memory bandwidth as the active ones. That makes MoE models much faster than dense models of the same total size, and makes them run surprisingly well on CPUs and unified-memory systems.

**Distillation / distilled model.** A smaller model trained to imitate a larger one. Distills inherit some of the larger model's style and skills, but they are often built on a different, smaller base model, so a name like "*X*-distill" tells you more about how the model was trained than about its architecture.

### Tokens and context

**Token.** The unit of text a model reads and writes. A token is often a word fragment; in English, one token averages roughly ¾ of a word. Speed is measured in tokens per second, and memory limits are measured in tokens.

**Context window (context length).** The maximum number of tokens the model can consider at once: the system prompt, tool definitions, your conversation history, any files an agent has read, and the reply being generated. When a conversation exceeds the context window, older content must be dropped or summarized. A model has a *native* (maximum) context length set during training, but the inference engine decides how much you actually *allocate*, and that allocation costs memory.

**System prompt.** Instructions the client sends at the start of every conversation (for example "You are a coding assistant; you can use these tools..."). It consumes part of your context window every time.

**KV cache (key-value cache).** As a model reads tokens, it computes intermediate values (keys and values) for each token in each attention layer. The engine stores them in the KV cache so it does not have to recompute the whole conversation for every new token. The KV cache grows with every token in the context, so a long context window can use as much memory as the model itself. How much memory each token needs varies enormously between models (see [section 2](#kv-cache-memory-varies-a-lot-between-models)).

**Prompt processing (prefill) and token generation (decode).** Inference has two phases. *Prefill* reads your input (the prompt, files, chat history) and fills the KV cache; it is limited mostly by raw compute. *Decode* generates the reply one token at a time; it is limited mostly by memory bandwidth. Agents that read large files spend a lot of time in prefill, which is why "time to first token" can be long even when generation speed is good.

### Making models smaller

**Precision.** How many bits store each weight. Models are usually trained and published in 16-bit formats (**FP16** or **BF16**), which take 2 bytes per parameter.

**Quantization.** Storing weights with fewer bits to save memory and increase speed, at some cost in accuracy. Common levels:

| Format | Approx. bits per weight | Size of a 27B model | Quality vs. 16-bit |
|---|---|---|---|
| BF16 / FP16 | 16 | ~54 GB | Reference |
| Q8_0 / FP8 | ~8.5 / 8 | ~29 GB | Practically identical |
| Q6_K | ~6.6 | ~22 GB | Very close |
| Q5_K_M | ~5.7 | ~19 GB | Close |
| **Q4_K_M** | **~4.8** | **~17 GB** | **Small loss; the common default** |
| Q3_K_M | ~3.9 | ~13 GB | Noticeable loss, especially for code |
| Q2_K / IQ2 | ~2.5–3 | ~9–10 GB | Large loss; last resort |

A useful rule of thumb: **a bigger model at 4-bit usually beats a smaller model at 8-bit** for the same memory. Below 4 bits, quality drops faster, and precise tasks such as code syntax and tool calling degrade first.

Quantization formats you may see:

- **K-quants** (`Q4_K_M`, `Q5_K_S`, ...) and **I-quants** (`IQ4_XS`, `IQ3_M`, ...): GGUF formats used by llama.cpp and tools built on it. `_S`, `_M`, and `_L` mean small, medium, and large variants of the same level. I-quants squeeze more quality into fewer bits, but can be slower on some hardware.
- **imatrix / "dynamic" quants:** Quantizations that use sample data to decide which weights deserve more bits. Community uploaders often publish these, and they usually beat plain quants of the same size.
- **QAT (quantization-aware training):** The model vendor trained the model expecting it to be quantized, so the 4-bit version loses less quality. Some Gemma tags are QAT builds.
- **MXFP4:** A 4-bit floating-point format. gpt-oss is published natively in MXFP4, so there is no "unquantized" version to compare against.
- **FP8, AWQ, GPTQ:** Formats commonly used with vLLM and other server-oriented engines.

**KV cache quantization.** A separate setting from weight quantization. It stores the KV cache at 8-bit (`q8_0`) or 4-bit (`q4_0`) instead of 16-bit (`f16`). `q8_0` halves context memory with a very small quality cost; `q4_0` quarters it with a larger cost. This is one of the most effective ways to fit a longer context on limited hardware.

### Files and formats

**GGUF.** A single-file model format used by llama.cpp, Ollama, RamaLama, LM Studio, and others. A GGUF file holds the quantized weights plus the metadata needed to run the model, including its chat template.

**Safetensors.** The standard format for publishing full-precision (and some quantized) model weights on Hugging Face. vLLM and SGLang load safetensors directly.

**Chat template.** The model-specific formatting that marks which text came from the system, the user, the assistant, or a tool. If the template is wrong, the model may ramble, ignore instructions, or fail at tool calling. Engines read the template from the model file (llama.cpp uses the Jinja templating language for this).

### Hardware

**VRAM.** Memory on a discrete graphics card. Fast (often 500–1000+ GB/s) but limited (8–32 GB on consumer cards).

**Unified memory.** Memory shared between the CPU and an integrated GPU, as on AMD Ryzen AI Max ("Strix Halo") systems. Slower than discrete-GPU VRAM but available in much larger amounts (up to 128 GB), which makes it attractive for large MoE models.

**Memory bandwidth.** How fast data can be read from memory, in GB/s. During token generation, the engine must read every active weight once per token, so bandwidth sets an upper limit on generation speed (see [section 2](#generation-speed-is-mostly-about-memory-bandwidth)).

**Offloading.** Running some of a model's layers (or some MoE experts) on the CPU from system RAM when the model does not fit in VRAM. This lets you run larger models, but the parts on the CPU run at system-RAM speed.

**Backend / compute API.** The interface an engine uses to talk to the GPU:

- **ROCm / HIP:** AMD's open-source GPU compute platform. Available in Fedora's repositories.
- **CUDA:** NVIDIA's proprietary compute platform. Not part of Fedora.
- **Vulkan:** A cross-vendor graphics and compute API supported by AMD, Intel, and NVIDIA drivers. Slower than ROCm or CUDA for some workloads, but works almost everywhere with the drivers Fedora already ships.

**Flash attention.** A faster, more memory-efficient way to compute attention. Most engines now enable it automatically when the hardware supports it. In llama.cpp, a quantized V (value) cache requires flash attention.

### Using models

**Inference.** Running a trained model to produce output, as opposed to training it.

**Sampling parameters.** Settings such as *temperature* that control how random the model's choices are. Model cards usually recommend values; the defaults in your tools may differ.

**Reasoning / thinking models.** Models that write out a chain of reasoning (often inside `<think>` tags) before giving their answer. Thinking improves accuracy on hard problems but consumes many tokens, which costs time and context space. Many current models let you turn thinking on or off, or set a *reasoning effort* level.

**Tool calling (function calling).** The ability of a model to respond with a structured request ("call the `read_file` tool with path `main.c`") instead of plain text. The client runs the tool and feeds the result back. Tool calling requires three things to work together: a model trained for it, a correct chat template, and a server that exposes a tool-calling API.

**Agent / agent harness.** A client that runs a loop: send the task to the model, execute the tools the model asks for (reading files, running shell commands, editing code), feed the results back, and repeat until the task is done. Coding agents are the most common kind.

**MCP (Model Context Protocol).** An open protocol for connecting agents to external tools and data sources ("MCP servers"), such as a GitHub integration or a database. MCP is now governed by the Linux Foundation's Agentic AI Foundation. Every MCP tool you enable adds its description to the context, so more tools means less room for your actual work.

**OpenAI-compatible API.** A de facto standard HTTP API (`/v1/chat/completions` and related endpoints) originally defined by OpenAI. Almost every local server speaks it, and almost every client can connect to it. This shared API is what lets you mix and match layers of the stack.

---

## 2. How memory and speed work

Two questions decide most of the choices in a local stack: *will it fit?* and *will it be fast enough?*

### What has to fit

```
model weights + KV cache + engine overhead  ≤  memory available to the GPU
```

- **Model weights** are fixed once loaded. Estimate them as `parameters × bits per weight ÷ 8`. At Q4_K_M, that is roughly **0.6 GB per billion parameters** (a 27B model is about 17 GB). For MoE models, count *total* parameters, not active ones.
- **KV cache** grows with the context you allocate: `context length × KV bytes per token`.
- **Overhead** for compute buffers is typically 0.5–2 GB, and more with large batch sizes.

If everything fits in VRAM, the model runs at full GPU speed. If it does not, the engine either refuses to load the model or offloads part of it to system RAM, and speed drops (dramatically for dense models, more gracefully for MoE models).

### KV cache memory varies a lot between models

Traditional transformer models store keys and values for every token in every layer. Many newer architectures save memory by using *sliding-window attention* (most layers only look at recent tokens), *linear attention* or *state-space* layers (which keep a fixed-size summary instead of a growing cache), or by sharing keys and values across attention heads (*grouped-query attention*, GQA). As a result, the memory needed for the same context length can differ by more than ten times:

| Model | Attention design | KV cache per token (f16) | 32K context | 128K context |
|---|---|---|---|---|
| Granite 4.2 30B | Full attention on all 64 layers (GQA) | ~256 KiB | ~8 GiB | ~32 GiB |
| Qwen3.8-27B | Full attention on 16 of 64 layers; linear attention on the rest | ~64 KiB | ~2 GiB | ~8 GiB |
| Qwen3.6-35B-A3B | Full attention on 10 of 40 layers; linear attention on the rest | ~20 KiB | ~0.6 GiB | ~2.5 GiB |
| Muse Glimmer 1.5 30B | Three of every four layers use a 2,048-token sliding window | ~13 KiB + ~80 MiB fixed | ~0.5 GiB | ~1.7 GiB |
| Gemma 4 26B-A4B | Most layers use a 1,024-token sliding window | ~10 KiB + ~200 MiB fixed | ~0.5 GiB | ~1.5 GiB |

These figures are calculated from each model's published configuration. Actual usage depends on how well the engine supports each architecture's memory-saving tricks. KV cache quantization at `q8_0` roughly halves all of them.

**What this means for you:** "model size" alone does not tell you whether a model fits. Granite 4.2 30B and Muse Glimmer 1.5 30B have the same number of parameters, but Granite needs about twenty times as much memory for the same context. A model that is slightly larger on disk may fit a far longer context than a smaller one with a traditional design.

### Generation speed is mostly about memory bandwidth

To generate each token, the engine reads every *active* weight from memory once. That gives a useful upper bound:

```
max tokens per second  ≈  memory bandwidth ÷ size of active weights
```

| Hardware (approx. bandwidth) | 27B dense at Q4 (~17 GB read per token) | MoE with ~4B active at Q4 (~2.5 GB per token) |
|---|---|---|
| Dual-channel DDR5 desktop or laptop (~80–100 GB/s) | ~5 tokens/s | ~30–40 tokens/s |
| Ryzen AI Max / Strix Halo unified memory (~256 GB/s) | ~15 tokens/s | ~80–100 tokens/s |
| Radeon RX 7900 XTX (~960 GB/s) | ~55 tokens/s | Much faster (if it fits) |

Real-world numbers are lower than these ceilings, but the ratios hold. This is why MoE models are popular on CPU-only and unified-memory systems, and why a discrete GPU with high bandwidth is the best home for dense models.

Prompt processing (prefill) is different: it is limited by compute and benefits most from a real GPU. On CPU-only systems, reading a large file can take minutes even when generation speed is acceptable.

### Accuracy trade-offs, summarized

| Choice | Saves | Costs |
|---|---|---|
| Smaller model (fewer parameters) | Memory, increases speed | Knowledge, reasoning, reliability with tools |
| Lower weight quantization | Memory, increases speed | Accuracy; large losses below 4-bit |
| KV cache quantization | Context memory | Small accuracy loss at q8_0, more at q4_0 |
| Smaller allocated context | Memory | Agents can't hold large files or long sessions; tool calls may fail silently |
| MoE instead of dense | Increases speed | Needs memory for all total parameters; usually less capable than a dense model of the same total size |
| Turning off thinking | Time and tokens | Accuracy on hard problems |

---

## 3. The layers of a local LLM stack

It helps to think of a local stack as layers. Each layer talks to the one below it, mostly through standard file formats (GGUF, safetensors) and standard APIs (the OpenAI-compatible API).

```
┌───────────────────────────────────────────────────────────────┐
│ Layer 4: Client          Chat app, terminal agent, or editor  │
├───────────────────────────────────────────────────────────────┤
│ Layer 3: Model           Qwen, Gemma, gpt-oss, Granite, ...   │
├───────────────────────────────────────────────────────────────┤
│ Layer 2: Management      Ollama, RamaLama, Lemonade, ...      │
├───────────────────────────────────────────────────────────────┤
│ Layer 1: Inference engine  llama.cpp, vLLM, ...               │
├───────────────────────────────────────────────────────────────┤
│ Layer 0: Hardware & drivers  ROCm, Vulkan, CUDA, CPU          │
└───────────────────────────────────────────────────────────────┘
```

| Layer | Also called | What it does |
|---|---|---|
| **Hardware and drivers** | Compute backend | Gives software access to the GPU (or uses the CPU) |
| **Inference engine** | Runtime, model server, backend | Loads weights, manages the KV cache, does the math, serves an API |
| **Management layer** | Model manager, model runner, orchestrator | Downloads and stores models, starts and stops the engine, picks GPU builds, sets defaults |
| **Model** | Weights, checkpoint | The thing that actually generates text |
| **Client** | Frontend, interface, agent harness | What you interact with: chat window, terminal agent, or editor |

**Most popular tools fit cleanly into one layer.** Ollama, RamaLama, and Lemonade are management layers, and all of them run llama.cpp as their engine (RamaLama can also run vLLM). So if you choose Ollama, you are also choosing llama.cpp, and most of what this guide says about llama.cpp applies to you.

A few tools do span layers, and that is fine:

- **LM Studio** bundles an engine, a manager, and a graphical client in one app.
- **Alpaca**, a graphical chat app, can install and manage its own Ollama instance.
- **llama.cpp's `llama-server`** can act as a simple manager (its "router" mode loads and unloads models on demand) and includes a basic web chat page.

A simple way to decide: **pick the client you want to use and the hardware you have, then choose the engine and manager that connect them best.**

---

## 4. Layer 0: Hardware and GPU drivers

### Which backend should I use?

| Your hardware | Recommended backend | Notes |
|---|---|---|
| AMD Radeon RX 6000 / 7000 / 9000, Radeon PRO, Ryzen AI Max (Strix Halo) | **ROCm** | Best performance on supported AMD GPUs; available in Fedora's repositories and in container images |
| AMD integrated graphics (Radeon 780M, 890M) | ROCm or Vulkan | Fedora's ROCm builds include many recent iGPUs; Vulkan is a good fallback |
| Intel Arc or Intel integrated graphics | Vulkan (or CPU) | Results on some Intel iGPUs have been unreliable; check your output |
| NVIDIA GeForce / RTX | CUDA (or Vulkan) | Requires the proprietary driver from RPM Fusion; see below |
| No usable GPU | CPU | Works for small models and MoE models; slow for long inputs |

### AMD and ROCm on Fedora

ROCm is open source, and Fedora includes it in its repositories, maintained by the Fedora AI/ML and Heterogeneous Computing (HC) special interest groups. You can also get ROCm inside container images (for example, the engine images RamaLama and vLLM publish), in which case the host only needs the kernel driver that Fedora already ships.

Fedora builds its ROCm libraries for more GPUs than AMD's official support list, including:

- RDNA2: Radeon RX 6800/6900 and some others (gfx1030–gfx1036)
- RDNA3: Radeon RX 7000 series and the Radeon 780M iGPU (gfx1100–gfx1103)
- RDNA3.5: Ryzen AI 300 and Ryzen AI Max / Strix Halo (gfx1150–gfx1153)
- RDNA4: Radeon RX 9000 series and Radeon AI PRO R9700 (gfx1200/gfx1201)
- Instinct data-center GPUs (gfx90a, gfx942, gfx950, and others)

Some libraries have narrower target lists. If your chip is not on the list (for example, the RX 6600 is gfx1032), the environment variable `HSA_OVERRIDE_GFX_VERSION` can tell ROCm to treat it as a supported chip of the same generation (`10.3.0` for RDNA2, `11.0.0` for RDNA3). This is a workaround, not a guarantee.

**Device access.** ROCm needs access to `/dev/kfd` and `/dev/dri/renderD*`. AMD's documentation recommends adding your user to the `render` and `video` groups:

```
sudo usermod -a -G render,video $LOGNAME
```

On Fedora Atomic desktops (Silverblue, Kinoite, and others), system groups live in `/usr/lib/group`, so you must copy the group entry to `/etc/group` first:

```
grep -E '^render:' /usr/lib/group | sudo tee -a /etc/group
grep -E '^video:' /usr/lib/group | sudo tee -a /etc/group
sudo usermod -a -G render,video $LOGNAME
```

Log out and back in for group changes to take effect.

**Unified-memory systems (Strix Halo).** The amount of system memory the integrated GPU may use can be limited by firmware settings and kernel parameters. To run very large models, you may need to raise that limit. The companion tutorial will cover this in detail.

> **Thank you, AMD.** Partners at AMD are generously supporting testing and development of ROCm and AI tools in Fedora, including donations of hardware to the Fedora Project.

### Vulkan

Vulkan works with the Mesa drivers Fedora already ships for AMD and Intel GPUs, and with NVIDIA's proprietary driver. It requires no extra compute stack, which makes it the easiest GPU option. For llama.cpp, Vulkan performance is competitive with ROCm on many AMD GPUs, and sometimes better for token generation.

Current Ollama enables its Vulkan backend by default when it is installed (set `OLLAMA_VULKAN=0` to disable it). RamaLama's default container image uses Vulkan on GPUs that don't have a ROCm or CUDA image.

If a model gives nonsense output on an integrated GPU, try running it on the CPU to rule out a driver problem. See [section 9](#9-tuning-settings-worth-knowing) for related troubleshooting.

### NVIDIA (briefly)

NVIDIA's CUDA platform is not part of Fedora. To use an NVIDIA GPU for compute:

1. **Install the proprietary driver from RPM Fusion:** `akmod-nvidia` (the kernel module) and `xorg-x11-drv-nvidia-cuda` (the user-space CUDA driver library, `libcuda.so`, plus `nvidia-smi`).
2. **For containers, install the NVIDIA Container Toolkit** from NVIDIA's repository (or the Fedora AI/ML SIG's Copr). Recent versions automatically generate a CDI (Container Device Interface) specification, which lets Podman expose the GPU with `--device nvidia.com/gpu=all`.

**Why does the host need CUDA libraries if the container has CUDA?** It doesn't need the CUDA *toolkit*. The CUDA runtime and math libraries (cuBLAS and friends) are inside the container image. But the *driver* has two halves: the kernel module and a user-space library, `libcuda.so`. The two must be the exact same version, and the container can't know which kernel module your host is running. So the container toolkit injects the host's own `libcuda.so` into the container at startup. That library comes from `xorg-x11-drv-nvidia-cuda`.

Once the driver is in place, everything else in this guide applies: llama.cpp, vLLM, Ollama, and RamaLama all support CUDA, and RamaLama automatically selects a CUDA container image.

### CPU only

Every engine in this guide can run on a CPU. Expect usable speeds from small dense models (under ~10B) and from MoE models with few active parameters, such as gpt-oss-20b. The [Fedora Magazine article on running a local model with Ollama](https://fedoramagazine.org/run-local-ai-model-fedora-ollama/) walks through a CPU-only setup on a laptop.


---

## 5. Layer 1: Inference engine

The inference engine does the actual work. For a single user on a workstation, the choice is mostly between **llama.cpp** and **vLLM**.

| | **llama.cpp** | **vLLM** |
|---|---|---|
| **Designed for** | Single users; desktops, laptops, mixed CPU and GPU | Serving many concurrent requests from GPUs |
| **Model format** | GGUF (huge selection of community quantizations) | Safetensors: BF16, FP8, AWQ, GPTQ, and others (GGUF support is secondary) |
| **Hardware** | CPU, Vulkan, ROCm, CUDA, Metal, SYCL | NVIDIA GPUs; AMD Instinct, Radeon RX 7900 and RX 9000, and Ryzen AI Max / AI 300 via ROCm |
| **When the model doesn't fit** | Offload layers or MoE experts to the CPU with fine control | Built for models that fit in GPU memory; CPU offload exists but is slow |
| **KV cache** | f16, q8_0, q4_0 and more (`-ctk`, `-ctv`) | FP16/BF16 or FP8; PagedAttention for efficient memory use across many users |
| **Throughput** | Good for one user | Excellent for many simultaneous requests or agents |
| **Installation** | Packages, container images, or build from source | Python package or official ROCm/CUDA container images |
| **Startup time** | Fast | Slower (compiles and profiles at start) |

**Choose llama.cpp if:**

- You are the only user, or one of a few.
- You want to choose from the widest range of models and quantization levels.
- Your model doesn't quite fit in VRAM and you need to offload part of it.
- You want to squeeze in more context with KV cache quantization.
- You use Vulkan, an integrated GPU, or the CPU.

**Choose vLLM if:**

- You have a supported GPU with enough memory to hold the whole model and its context.
- You serve several users or run several agents in parallel, where vLLM's batching gives much higher total throughput.
- You want to run models in their official FP8 or BF16 releases rather than community GGUF conversions.

**Other engines worth knowing about:**

- **SGLang:** A high-throughput server similar to vLLM, focused on data-center GPUs (including AMD Instinct). Worth researching for serving workloads.
- **MLX:** Apple's engine for Apple Silicon. Not relevant on most Fedora systems, but you'll see it mentioned in tools like Ollama and RamaLama.

### Useful llama.cpp features

- **`llama-server`** serves an OpenAI-compatible API and a built-in web chat page.
- **GPU offload (`-ngl`)** controls how many layers go on the GPU. Recent versions choose automatically.
- **MoE offload (`--cpu-moe`, `--n-cpu-moe N`)** keeps MoE expert weights on the CPU while keeping attention and the KV cache on the GPU. This is often the best way to run an MoE model that is slightly too big for your GPU.
- **Router mode** loads and unloads multiple models on demand from a models directory.
- **Tool calling** requires the model's Jinja chat template, enabled with `--jinja` (on by default in current versions).

---

## 6. Layer 2: Management layer

You can run an engine directly, but a management layer makes day-to-day use much easier. It handles downloading models, choosing the right GPU build, starting the server, and setting sensible defaults.

| | **Ollama** | **RamaLama** | **Raw engine** (`llama-server`, `vllm serve`) | **Lemonade Server** | **LM Studio** |
|---|---|---|---|---|---|
| **How it runs** | Background service (systemd); loads models on request | Command-line tool that runs the engine in rootless Podman containers | You start it yourself | Background service | Desktop app with a built-in server |
| **Engines** | llama.cpp (runs `llama-server` underneath) | llama.cpp or vLLM | Whichever you run | llama.cpp (ROCm, Vulkan, CPU) and others | llama.cpp, others |
| **Where models come from** | Ollama library (also Hugging Face GGUF) | Ollama library, Hugging Face, OCI registries, ModelScope | Files you download | Hugging Face | Hugging Face |
| **GPU setup** | Separate ROCm, CUDA, and Vulkan backends | Detects your GPU and pulls a matching container image | You build or install the right one | Installs backends on request | Bundled |
| **License** | MIT | MIT | MIT (llama.cpp), Apache 2.0 (vLLM) | Apache 2.0 | Proprietary (free to use) |
| **Install on Fedora** | Fedora repos or upstream | Fedora repos | Fedora repos (llama.cpp), containers | Upstream RPMs | Flathub, AppImage |
| **Good for** | Simplicity; switching between models often | Containers, Atomic desktops, newest engines, vLLM | Full control, newest features | AMD-focused users | A graphical all-in-one |

### Ollama

Ollama is the most popular way to get started. It runs as a service, downloads models with `ollama pull`, and loads them into memory when a client sends a request (unloading them after 5 minutes idle, by default).

Things to know:

- **It runs llama.cpp underneath.** Ollama starts llama.cpp's `llama-server` for each loaded model and manages it for you. Ollama's own settings (context size, KV cache type, and so on) are passed through to llama.cpp.
- **Ollama changes quickly.** Defaults and even its engine have changed several times during 2025 and 2026. This guide describes current upstream releases; if your version is older, check its documentation (`ollama --version`).
- **The default context is small on most hardware.** Ollama allocates 4,096 tokens on GPUs with less than about 24 GB of VRAM, 32,768 tokens up to about 48 GB, and 262,144 above that. Older versions used smaller fixed defaults. 4K tokens is far too small for agents, and a too-small context makes tool calling fail silently. Set `OLLAMA_CONTEXT_LENGTH` (globally) or `num_ctx` (per model) explicitly.
- **The KV cache defaults to `f16`.** Set `OLLAMA_KV_CACHE_TYPE=q8_0` to halve context memory.
- **Settings live in two places.** Server-wide settings are environment variables, set with `sudo systemctl edit ollama`. Per-model settings go in a *Modelfile*, which you build into a new model name with `ollama create`.

Example service override (`sudo systemctl edit ollama`):

```ini
[Service]
Environment="OLLAMA_CONTEXT_LENGTH=32768"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
Environment="OLLAMA_FLASH_ATTENTION=1"
```

### RamaLama

RamaLama, from the Podman/containers community, treats models like container images. It detects your GPU, pulls a matching engine image (`quay.io/ramalama/rocm` for AMD with ROCm, `quay.io/ramalama/cuda` for NVIDIA, and a Vulkan/CPU image otherwise), and runs the model in a rootless container. `ramalama run` starts an interactive chat with networking disabled; `ramalama serve` starts an OpenAI-compatible server for other clients.

Things to know:

- **The engine version comes from the container image**, so you get recent llama.cpp builds without updating anything else on your system.
- **It can run vLLM** with `--runtime=vllm`.
- **It reads several model sources**, such as `ollama://gemma4:26b`, `hf://` paths to GGUF files on Hugging Face, or `oci://` model images from a container registry.
- **It suits Atomic desktops**: nothing but RamaLama itself (and Podman, already present) needs to be installed on the host.

### RPM packages vs. containers

Both approaches work well on Fedora. The trade-offs:

| | RPM packages (`dnf install ollama llama-cpp`) | Containers (RamaLama, Podman) |
|---|---|---|
| **Updates** | Through `dnf` with the rest of your system; signed by Fedora | Pull new images; RamaLama selects image versions matching its own release |
| **Freshness** | Follows Fedora's release cycle; can lag upstream by months | Tracks upstream closely |
| **GPU stack** | One shared ROCm installation from Fedora | Each image carries its own ROCm or CUDA (several GB each) |
| **Disk usage** | Smaller | Larger |
| **Isolation** | Runs as a system service or your user | Rootless containers; `ramalama run` has no network access |
| **Atomic desktops** | Requires `rpm-ostree install` (layering) or a Toolbx container | Works out of the box |
| **Integration** | systemd service, standard paths | Can generate systemd/Quadlet units |

**Choose RPMs** if you want the simplest, smallest setup that updates with your system and you don't need the newest engine features.

**Choose containers** if you use an Atomic desktop, want the newest llama.cpp or vLLM, want Vulkan builds of llama.cpp, or prefer to keep GPU libraries isolated from the host.

### Other management tools

- **Podman and Quadlet:** The engine projects publish their own container images (for example, `ghcr.io/ggml-org/llama.cpp:server-rocm` and `server-vulkan`). Running one with Podman, described as a Quadlet file so systemd manages it, gives you a background service with no extra tools to install, identical on Workstation and Atomic desktops. You choose and download models yourself. The companion tutorial uses this approach.

- **llama-swap:** A small proxy that starts and stops `llama-server` (or other engines) based on which model a client asks for. Popular with people who use raw engines but want Ollama-style model switching.
- **LocalAI:** An OpenAI-compatible server that supports many backends and model types (text, images, audio).
- **Lemonade Server:** AMD's open-source local AI server. It publishes Fedora RPMs and can install ROCm, Vulkan, or CPU builds of llama.cpp.

---

## 7. Layer 3: Model

### How to read a model name

Model names pack in a lot of information. For example:

```
qwen3.8:27b-q4_K_M          gemma4:26b-a4b-it-q4_K_M       Qwen3.8-27B-Q4_K_M.gguf
└─┬──┘  └┬┘ └──┬─┘          └─┬──┘ └┬┘ └┬┘ └┬┘ └──┬─┘
family  size quant          family total active  quant
                                   params params
                                             └ "it" = instruction-tuned (chat) version
```

Other common suffixes: *Instruct* or *it* (tuned to follow instructions; the version you want for chat and agents), *Base* (not tuned for chat), *Coder* (tuned for code), *Thinking* (reasoning variant), *VL* (vision-language), *distill* (distilled from another model), *MTP* (includes multi-token prediction layers for faster generation).

### What to look for

- **Fit:** weights plus the context you need must fit in your memory (see [section 2](#2-how-memory-and-speed-work)).
- **Tool calling:** required for agents. Check the model card.
- **Context length:** the native maximum, and how much KV cache it costs per token.
- **Thinking mode:** whether you can turn it on and off.
- **Modalities:** text only, or also images (and sometimes audio).
- **License:** see below.
- **Benchmarks:** treat with caution. Most published benchmark numbers come from the model vendors, using different test setups. They're useful for broad comparisons; trying the model on your own tasks is better.

### Example models for a capable workstation

The models below are well suited to a workstation with a 24–32 GB GPU, or a unified-memory system with 64–128 GB. They were chosen to illustrate different trade-offs, not as endorsements. Many other good models exist (see [Other models worth researching](#other-models-worth-researching)).

| | **Muse Glimmer 1.5 30B** | **Gemma 4 26B-A4B** | **Granite 4.2 30B** |
|---|---|---|---|
| **Vendor** | Meta | Google | IBM |
| **Released** | December 2026 | April 2026 | August 2026 |
| **Architecture** | Dense; sliding-window attention on three of every four layers | MoE: ~26B total, ~4B active | Dense, full attention on every layer |
| **Size (4-bit)** | ~16 GB (Meta's own 4-bit GGUF) to ~19 GB (Q4_K_M) | ~18 GB (Q4_K_M) | ~18 GB (Q4_K_M) |
| **Native context** | 1M tokens | 256K tokens | 128K tokens (extendable to 512K) |
| **KV cache per token (f16)** | ~13 KiB (plus fixed ~80 MiB) | ~10 KiB (plus fixed ~200 MiB) | ~256 KiB |
| **Inputs** | Text, images, video | Text, images | Text only |
| **Thinking** | Yes (adjustable effort, from low to the default, xhigh) | Yes | Yes (full, low effort, or off) |
| **Tool calling** | Yes | Yes | Yes |
| **License** | Apache 2.0, with a usage policy | Apache 2.0 | Apache 2.0 |
| **Ollama tag** | `muse-glimmer-1.5:30b` | `gemma4:26b` | `granite4.2:30b` |
| **Best fit** | 24–32 GB GPU, with room for long contexts | 24 GB GPU; or 16 GB GPU with MoE offload; or unified memory | 32 GB GPU (about 64K tokens of context with a `q8_0` cache); a 24 GB GPU only with a short context |
| **Strengths** | The strongest coding-agent results in this group (vendor-reported DeepSWE v1.1: 74.1, against 49.1 for Qwen3.8-27B; Artificial Analysis Intelligence Index: 34, against 20). Trained to run at 4-bit, so Meta's 4-bit release loses little quality. Uses fewer tokens per task than Qwen3.8-27B | Fast: few active parameters and very small KV cache; long contexts are cheap | Transparency: IBM publishes a full list of its training datasets. Built for enterprise use; tested in 12 languages; trained specifically for multi-step tool use |
| **Trade-offs** | Very new, so engine support is still settling; dense, so it needs a fast GPU for good speed; large vision component (~1.7 GB) | Less strong at multi-step coding agents than the best dense models of similar size | Lower coding-agent scores (vendor-reported SWE-bench Verified: 57); full attention on every layer needs about twenty times as much memory per token of context as Muse Glimmer 1.5; text only |

**Why these three?** Muse Glimmer 1.5 has the strongest coding-agent results in this group, and a memory-efficient design that makes long contexts cheap. Gemma 4 26B-A4B shows what a Mixture-of-Experts model with a memory-efficient design offers: speed and cheap long contexts. Granite 4.2 30B represents a different kind of priority: if your organization needs to know what a model was trained on, or prefers a vendor with an enterprise focus, that can outweigh benchmark scores.

**For 64–128 GB of unified memory** (such as Ryzen AI Max systems), MoE models are the best fit, because these systems have lots of memory but less bandwidth than a discrete GPU. Qwen3.6-35B-A3B is a good example: about 20.5 GB at 4-bit, or about 37 GB at 8-bit, with very little memory needed per token of context. Qwen4-35B-A3B (December 2026; Apache 2.0) is a newer and much stronger model of the same size and speed (vendor-reported DeepSWE v1.1: 61.8, against 42.2 for Qwen3.8-27B). About 25 GB of its weights are loaded into memory at 4-bit. It also has an 11.5 GB *n-gram embedding* table, which llama.cpp can leave on disk and read as needed (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`), so it fits a 64 GB system. Larger MoE models, such as Qwen3.5-122B-A10B or gpt-oss-120b, also fit on 128 GB systems. Dense models such as Muse Glimmer 1.5 run slowly on these systems.

**Smaller and larger siblings:**

- **Qwen:** Qwen3.8-27B (August 2026, ~17 GB) is a dense model with a memory-efficient hybrid design and mature engine support; the companion tutorials use it. Qwen3.6-27B (April 2026, ~17 GB) is its predecessor, and is still widely used. Qwen3.6-35B-A3B (~20.5 GB) is a faster MoE alternative. Qwen4-35B-A3B (early December 2026) is the much stronger successor to Qwen3.6-35B-A3B, with a 1M-token context; its download is ~35 GB at 4-bit, but its 11.5 GB n-gram embedding table can stay on disk (see the unified-memory note above). Qwen3.5-122B-A10B (~81 GB) suits 128 GB unified-memory systems.
- **Muse Glimmer:** Muse Glimmer 1.0 30B is the previous version, with the same design; 1.5 is much stronger at the same size.
- **Gemma:** Gemma 4 31B (dense, ~20 GB) trades speed for quality; Gemma 4 12B (~8 GB) suits 12–16 GB GPUs.
- **Granite:** Granite 4.2 8B (~5.3 GB) suits small GPUs and CPUs. The older Granite 4.0 H Small (32B MoE, ~9B active, ~19 GB; October 2025) uses a hybrid Mamba design that needs very little memory per token of context.

### Other models worth researching

| Model | Why you might look at it |
|---|---|
| **OpenAI gpt-oss** (20b and 120b, MoE; Apache 2.0 with usage policy) | Broad general knowledge at MoE speed, with adjustable reasoning effort; text only. gpt-oss-120b (~65 GB, ~5B active) suits 64–128 GB unified memory; gpt-oss-20b (~14 GB, ~3.6B active) runs well on 16 GB GPUs and even on CPUs. Released August 2025 |
| **Devstral Small 2** (24B; Apache 2.0) | Mistral's model built specifically for coding agents; ~15 GB at Q4 |
| **Mistral Small 4** (119B MoE, ~6.5B active; Apache 2.0) | Large MoE for unified-memory systems; vision; adjustable reasoning |
| **GLM-4.7-Flash** (~31B MoE; MIT) | Strong agentic coding results for its size |
| **NVIDIA Nemotron 3.5 Lightning** (30B-A3B) | Hybrid Mamba MoE with up to 1M context; check its license terms |
| **Inkling 2 Mini** (Thinking Machines Lab; 26.4B MoE, 3.4B active; Apache 2.0 with usage policy) | Fast MoE with a new "looped" design and a 1M-token context; vendor-reported coding results similar to Qwen3.8-27B. Its model card warns that it can get stuck in long reasoning loops, and may delete or overwrite files without asking |
| **Olmo 3.1** (AI2; Apache 2.0) | Fully open: training data and code are published, not just weights |
| **Phi-4** family (Microsoft; MIT) | Small models that do well on reasoning for their size |

### Licenses

Most of the models above use OSI-approved licenses (Apache 2.0 or MIT), which allow commercial use, modification, and redistribution. Some models use custom licenses with additional restrictions, such as usage policies, attribution requirements, or limits based on company size. Read the license before you build anything on a model, especially for commercial or redistributed work.

### Where to get models

- **Ollama library** (`ollama.com/library`): curated, easy to pull with Ollama or RamaLama (`ollama://`).
- **Hugging Face**: the primary source for nearly all open models. Official repositories hold safetensors; GGUF conversions are published by the vendors themselves and by community quantizers. Prefer official or well-known uploaders.
- **OCI registries**: some models are published as container-style images, usable with RamaLama (`oci://`) and Podman.

---

## 8. Layer 4: Client

The client is what you actually use. It connects to the server's API (usually the OpenAI-compatible endpoint, such as `http://localhost:11434/v1` for Ollama or `http://localhost:8080/v1` for `llama-server`). Clients fall into three broad categories.

### Terminal coding agents

These run in a terminal and can read files, edit code, and run commands on your behalf.

| | **Goose** | **Pi** | **Aider** | **OpenCode** |
|---|---|---|---|---|
| **License** | Apache 2.0 | MIT | Apache 2.0 | MIT |
| **Install on Fedora** | Fedora repos (`goose`) | Fedora repos (`pi-coding-agent`) or upstream installer | pip/uv | Upstream installer or npm |
| **Governance** | Linux Foundation, Agentic AI Foundation | Independent | Independent | Independent |
| **MCP support** | Yes (extensions are MCP servers) | Yes (recent versions) | No | Yes |
| **Context overhead** | Grows with enabled extensions | Very small (under ~1,000 tokens) | Small | Large (~10K tokens reported) |
| **Approach** | Full-featured agent with extensions, recipes, and a separate desktop app | Minimal: four core tools (read, write, edit, bash) | Edits code through text formats; doesn't need tool calling | Full-featured, with an extensive TUI |
| **Good for** | General-purpose agent work; connecting to other tools via MCP | Small models and small context windows | Weaker models; pair programming in a git repo | Users who want a polished interface and have context to spare |

**Context overhead matters a lot locally.** With a cloud model, a 10,000-token system prompt is free. With a local model at a 16K context, it takes up most of the context window. Lean agents like Pi leave more room for your actual work; feature-rich agents need models with larger contexts and stronger tool calling.

Goose and Pi are both packaged in Fedora, and both connect to local servers through Ollama or OpenAI-compatible endpoints. Other terminal agents, such as OpenAI's Codex CLI, support local models too, but check their API requirements: Codex CLI now requires the newer OpenAI *Responses* API, which recent Ollama supports but plain chat-completions servers may not.

### Graphical chat apps

| App | License | Install | Notes |
|---|---|---|---|
| **Alpaca** | GPL 3.0+ | Flathub | GNOME app; connects to Ollama, or installs and manages its own Ollama instance |
| **Newelle** | GPL 3.0+ | Flathub | GNOME assistant that can also run commands |
| **Jan** | Apache 2.0 | Flathub | Cross-platform; includes its own engine |
| **LM Studio** | Proprietary (free) | Flathub, AppImage | All-in-one: model browser, engine, chat, and server |
| **Open WebUI** | Custom "Open WebUI License" (BSD-based with branding requirements; not OSI-approved) | Container | Browser-based, multi-user, ChatGPT-like interface; good for sharing a server across a household or team |
| **llama.cpp web UI** | MIT | Included with `llama-server` | Simple, no extra install |

### Editor integrations

| Editor | How it connects |
|---|---|
| **Zed** | Built-in Ollama and OpenAI-compatible providers, including local edit prediction |
| **VS Code** | "Bring your own key" model providers, including Ollama (through the Ollama extension) and custom OpenAI-compatible endpoints. Agent mode requires a model with tool calling. Some features still need a GitHub account |
| **Neovim** | Plugins such as codecompanion.nvim support Ollama and OpenAI-compatible servers |

You may still see recommendations for the *Continue* extension; its repository has been archived and it is no longer maintained.

### Choosing a client

- **For chat and occasional questions:** a graphical app such as Alpaca or Jan.
- **To share a model with several people:** Open WebUI in front of Ollama or vLLM.
- **For coding inside your editor:** Zed or VS Code.
- **For agent tasks in a terminal:** Goose for a full-featured agent with MCP; Pi for the leanest context use; Aider for weaker models.

---

## 9. Tuning settings worth knowing

These settings matter most when you're trying to fit a model, or a longer context, onto limited hardware.

| Setting | Ollama | llama.cpp (`llama-server`) | What it does |
|---|---|---|---|
| **Context size** | `OLLAMA_CONTEXT_LENGTH` (server) or `num_ctx` (per model) | `-c`, `--ctx-size` | How many tokens of KV cache to allocate. Bigger means longer sessions and more memory |
| **KV cache type** | `OLLAMA_KV_CACHE_TYPE` (`f16`, `q8_0`, `q4_0`) | `-ctk`, `-ctv` | Quantizes the KV cache. `q8_0` halves context memory with negligible quality loss |
| **Flash attention** | `OLLAMA_FLASH_ATTENTION` (auto by default in recent versions) | `-fa on/off/auto` | Faster, leaner attention. Needed for a quantized V cache |
| **GPU layers** | `num_gpu` | `-ngl` | How many layers go on the GPU; the rest run on the CPU |
| **MoE expert offload** | (automatic) | `--cpu-moe`, `--n-cpu-moe N` | Keeps MoE expert weights in system RAM while attention stays on the GPU |
| **Batch size** | `num_batch` | `-b`, `-ub` | How many tokens are processed per step during prefill. Larger is faster but uses more memory |
| **Max output tokens** | `num_predict` | `-n`, `--n-predict` | Limits reply length. Clients often set their own limit |
| **Threads** | `num_thread` | `-t` | CPU threads for CPU inference |
| **Keep alive** | `OLLAMA_KEEP_ALIVE` (default 5 minutes) | (model stays loaded) | How long an idle model stays in memory |

### Practical tips

- **Fitting a longer context:** First set the KV cache to `q8_0`. If that's still not enough, try `q4_0` (expect some quality loss), a smaller context, or a model with a more memory-efficient attention design.
- **Thinking models getting cut off:** Reasoning models can spend thousands of tokens thinking before they answer. If a client or Modelfile limits output tokens (some benchmarks and tools default to 2,048), the model may run out of budget before producing an answer. Raise the limit (for example, to 8,192 or more), or lower the reasoning effort.
- **Crashes with long contexts on integrated GPUs:** Some users have seen errors such as `DeviceLostError` when running large contexts on integrated graphics. Reducing the batch size (for example, setting `num_batch` to a quarter of its default of 512) can prevent them.
- **Nonsense output:** If output is garbled, test the same model on the CPU. If the CPU output is correct, the problem is in the GPU backend or driver, not the model. With Ollama, `ollama ps` shows whether a model is running on the CPU, GPU, or both.
- **Tool calls failing for no obvious reason:** Usually the context is too small (the tool definitions and system prompt didn't fit), the model doesn't support tool calling, or the server isn't applying the chat template (`--jinja` for llama.cpp).
- **Slow first response:** That's prefill. Large system prompts, many MCP tools, and big files all add to it. On CPU-only systems, trim inputs before giving them to the model.

---

## 10. Example stacks

These combinations illustrate how the layers fit together for different hardware. Sizes assume 4-bit weights and a `q8_0` KV cache.

### Laptop, no discrete GPU (16–32 GB RAM)

| Layer | Choice |
|---|---|
| Hardware | CPU (or iGPU via Vulkan or ROCm, if it gives correct results) |
| Engine + manager | Ollama (RPM) or RamaLama |
| Model | gpt-oss-20b (MoE; fast on CPU) with 32 GB RAM; Gemma 4 12B or Qwen3.5-9B with 16 GB |
| Context | 8K–16K |
| Client | Alpaca for chat; Pi for agent tasks |

Expect slow processing of long inputs. Keep agent tasks small.

### Radeon GPU with 16 GB (for example, Radeon RX 9070 XT)

| Layer | Choice |
|---|---|
| Hardware | ROCm |
| Engine + manager | llama.cpp via RamaLama (ROCm image), or Ollama |
| Model | gpt-oss-20b (fits entirely), or Gemma 4 26B-A4B with some experts offloaded to the CPU |
| Context | 32K |
| Client | Pi or Goose |

### Radeon GPU with 24–32 GB (for example, Radeon RX 7900 XTX or Radeon AI PRO R9700)

| Layer | Choice |
|---|---|
| Hardware | ROCm |
| Engine + manager | llama.cpp in its official ROCm container, run as a Podman Quadlet service (or via RamaLama) |
| Model | Qwen3.8-27B (Q4_K_M, ~17 GB); Muse Glimmer 1.5 30B (~16 GB) for stronger coding results; or Gemma 4 26B-A4B for speed |
| Context | 64K or more (Qwen3.8-27B: ~2 GiB of KV cache at 64K with `q8_0`) |
| Client | Goose |

This is the stack the [companion tutorial](local-llm-stack-tutorial.md) follows, with Goose installed in a Toolbx container.

### Ryzen AI Max / Strix Halo with 64–128 GB unified memory

| Layer | Choice |
|---|---|
| Hardware | Vulkan (currently the most stable option on these systems; ROCm also works and can process prompts faster) |
| Engine + manager | llama.cpp in its official Vulkan container, run as a Podman Quadlet service (or via RamaLama or Lemonade) |
| Model | Qwen3.6-35B-A3B (4-bit on 64 GB, 8-bit on 128 GB), or the newer and stronger Qwen4-35B-A3B; on 128 GB, larger MoE models such as gpt-oss-120b (~65 GB) or Qwen3.5-122B-A10B (~81 GB) also fit |
| Context | 128K–256K |
| Client | Goose or Pi |

Large MoE models are the sweet spot here: lots of memory, moderate bandwidth.

### Serving several users or agents

| Layer | Choice |
|---|---|
| Hardware | One or more GPUs with enough memory for the model plus all users' contexts |
| Engine + manager | vLLM (official ROCm or CUDA container, or RamaLama with `--runtime=vllm`) |
| Model | An FP8 or BF16 release from the model vendor |
| Client | Open WebUI for people; any OpenAI-compatible client for agents |

For a small team sharing one GPU, llama.cpp with several parallel slots is often the more practical engine; see the [team server guide](local-llm-team-server.md).

### NVIDIA GPU

Any of the above stacks works on NVIDIA hardware once the RPM Fusion driver (and, for containers, the NVIDIA Container Toolkit) is installed. Substitute CUDA for ROCm; RamaLama selects its CUDA image automatically.

---

## 11. Security and privacy notes

- **Local means private, if you keep it local.** Most servers listen only on `localhost` by default. If you change that to share a server on your network, use a firewall and, where supported, an API key. The default Ollama and llama.cpp APIs have no authentication.
- **Agents run commands.** A coding agent with shell access can do anything your user account can do. Start agents in a dedicated directory, review what they propose, and consider running them in a container or Toolbx environment. Prefer agents that ask before running commands.
- **Containers add a layer of isolation.** RamaLama runs engines in rootless containers, and `ramalama run` disables networking for the model container.
- **Models can be wrong with confidence.** Small local models, in particular, make mistakes. Check their work, especially code and commands.
- **Download models from sources you trust.** GGUF and safetensors files are data, not code, but the tools that load them are complex software. Stick to official vendor repositories and well-known community uploaders.

---

## 12. Getting help and contributing results

The Fedora AI/ML SIG maintains ROCm, PyTorch, and related packages in Fedora, and wants to hear what works on your hardware.

- **Fedora Discussion:** post with the `ai-ml-sig` tag.
- **Matrix:** `#ai-ml:fedoraproject.org`
- **SIG documentation:** https://docs.fedoraproject.org/en-US/ai-ml/
- **Agent Skills library:** https://forge.fedoraproject.org/ai-ml/skills-library: ready-made instructions (`SKILL.md` files) for agents.

Test results from different hardware help everyone. When you share them, include your GPU, memory, model and quantization, context size, engine, and tokens per second.

---

## 13. Sources

### Models

- Qwen3.6-27B model card: https://huggingface.co/Qwen/Qwen3.6-27B
- Qwen3.8-27B model card: https://huggingface.co/Qwen/Qwen3.8-27B
- Qwen3.6-35B-A3B model card: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- Qwen4-35B-A3B model card: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Gemma 4 announcement: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
- Gemma 4 31B model card: https://huggingface.co/google/gemma-4-31B-it
- gpt-oss-120b model card: https://huggingface.co/openai/gpt-oss-120b
- Granite 4.2 30B model card: https://huggingface.co/ibm-granite/granite-4.2-30b
- Granite 4.2 training datasets: https://github.com/ibm-granite/granite-4.2-language-models
- Mistral Small 4 model card: https://huggingface.co/mistralai/Mistral-Small-4-119B-2603
- Muse Glimmer 1.5 model card: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
- Muse Glimmer 1.5 getting started guide: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md
- Inkling 2 Mini model card: https://huggingface.co/thinkingmachines/Inkling-2-Mini
- Ollama model library: https://ollama.com/library

### Engines and management layers

- llama.cpp server documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- llama.cpp build documentation (backends, `HSA_OVERRIDE_GFX_VERSION`): https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- llama.cpp function calling: https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md
- Model management in llama.cpp: https://huggingface.co/blog/ggml-org/model-management-in-llamacpp
- vLLM ROCm installation: https://github.com/vllm-project/vllm/blob/main/docs/getting_started/installation/gpu.rocm.inc.md
- SGLang on AMD GPUs: https://github.com/sgl-project/sglang/blob/main/docs/platforms/amd_gpu.md
- Ollama FAQ: https://github.com/ollama/ollama/blob/main/docs/faq.mdx
- Ollama context length: https://github.com/ollama/ollama/blob/main/docs/context-length.mdx
- Ollama GPU support: https://github.com/ollama/ollama/blob/main/docs/gpu.mdx
- RamaLama: https://github.com/containers/ramalama
- Lemonade Server: https://lemonade-server.ai/docs/guide/configuration/llamacpp/

### Fedora, ROCm, and NVIDIA

- Fedora packages: https://packages.fedoraproject.org/
- Fedora `llama-cpp` package source: https://src.fedoraproject.org/rpms/llama-cpp
- Fedora Heterogeneous Computing SIG (ROCm GPU targets): https://fedoraproject.org/wiki/SIGs/HC
- Fedora AI/ML SIG: https://fedoraproject.org/wiki/SIGs/AI-ML
- Fedora Silverblue troubleshooting (adding users to groups): https://docs.fedoraproject.org/en-US/fedora-silverblue/troubleshooting/#_unable_to_add_user_to_group
- ROCm release notes: https://rocm.docs.amd.com/en/latest/about/release-notes.html
- RPM Fusion NVIDIA guide: https://rpmfusion.org/Howto/NVIDIA
- NVIDIA Container Toolkit: https://github.com/NVIDIA/nvidia-container-toolkit
- NVIDIA CDI support: https://github.com/NVIDIA/cloud-native-docs/blob/main/container-toolkit/cdi-support.md
- Why CUDA compatibility matters (NVIDIA): https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html

### Clients

- Goose documentation: https://goose-docs.ai/docs/getting-started/installation/
- Goose joins the Agentic AI Foundation: https://goose-docs.ai/blog/2026/04/07/goose-moves-to-aaif/
- Agentic AI Foundation announcement: https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation
- Pi: https://github.com/earendil-works/pi
- Pi model configuration: https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md
- Aider with Ollama: https://aider.chat/docs/llms/ollama.html
- OpenCode providers: https://opencode.ai/docs/providers/
- Codex CLI with Ollama: https://docs.ollama.com/integrations/codex
- Alpaca: https://github.com/Jeffser/Alpaca
- Open WebUI license: https://docs.openwebui.com/license/
- Zed local models: https://zed.dev/docs/ai/use-a-local-model
- VS Code model providers: https://code.visualstudio.com/docs/agent-customization/model-providers
