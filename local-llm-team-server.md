# Deploying a Shared LLM Server for a Small Team on Fedora

This guide sets up one Fedora server with one AMD GPU as a shared, private LLM service for a small team of developers. Team members can:

- **chat in a web browser** through Open WebUI, with their own accounts and chat history
- **connect coding agents and editors** (Goose, Zed, VS Code, and others) to an OpenAI-compatible API with their own API keys

Everything runs in containers managed by systemd, uses HTTPS, and stays on your network.

It builds on two companion documents:

- The [decision guide](local-llm-stack-decision-guide.md) explains the terms and alternatives used here.
- The [single-user tutorial](local-llm-stack-tutorial.md) uses the same building blocks (the llama.cpp ROCm container and Podman Quadlet) on one workstation. If you haven't run a local model before, start there.

> **Thank you, AMD.** Partners at AMD are generously supporting testing and development of ROCm and AI tools in Fedora, including donations of hardware to the Fedora Project.

<!-- DRAFT: Not yet tested. Items marked VERIFY need confirmation on real hardware. -->

---

## Contents

1. [Architecture](#1-architecture)
2. [Sizing: how many people can share one GPU?](#2-sizing-how-many-people-can-share-one-gpu)
3. [Prepare the server](#3-prepare-the-server)
4. [Create the network and secrets](#4-create-the-network-and-secrets)
5. [The inference service](#5-the-inference-service)
6. [The chat service: Open WebUI](#6-the-chat-service-open-webui)
7. [The HTTPS front end: Caddy](#7-the-https-front-end-caddy)
8. [Start everything and test](#8-start-everything-and-test)
9. [Connect clients](#9-connect-clients)
10. [Measure your capacity](#10-measure-your-capacity)
11. [Day-to-day operation](#11-day-to-day-operation)
12. [Privacy and team policy](#12-privacy-and-team-policy)
13. [When to scale up](#13-when-to-scale-up)

---

## 1. Architecture

```
  Team members' computers                         The server (Fedora)
 ┌─────────────────────────┐            ┌──────────────────────────────────────────┐
 │ Browser                 │            │  Caddy  (HTTPS, ports 80/443)            │
 │  https://chat.example.lan ───────────┼─►  chat.example.lan ─► Open WebUI        │
 │                         │            │                          │ (one API key) │
 │ Goose / Zed / VS Code   │            │  llm.example.lan ───┐    ▼               │
 │  https://llm.example.lan ────────────┼────────────────────►└─► llama-server     │
 │  (own API key)          │            │                         (ROCm, GPU)      │
 └─────────────────────────┘            │  private Podman network "llm"            │
                                        └──────────────────────────────────────────┘
```

| Component | Role | Why this choice |
|---|---|---|
| **Fedora Server** (or any Fedora edition) | Host OS | Headless; includes Cockpit for web-based management, which can show and control the services in this guide |
| **Podman Quadlet**, rootful, with `UserNS=auto` | Runs each container as a systemd service | Same approach as the single-user tutorial; each container gets its own isolated range of user IDs, so none of them runs as the host's real root |
| **llama.cpp** (`llama-server`, ROCm image) | Inference engine | Serves several requests at once from GGUF models that fit a single 32 GB card (see [section 13](#13-when-to-scale-up) for vLLM) |
| **Qwen3.6-35B-A3B** (Q4_K_M) | Model | MoE with ~3B active parameters: fast prompt processing and a very small KV cache per user, which is what a shared server needs. Apache 2.0 license |
| **Open WebUI** | Browser chat with user accounts | Mature, multi-user, supports single sign-on |
| **Caddy** | HTTPS reverse proxy | Automatic certificates; streams responses without extra configuration |

The inference server is never reachable directly. Everything goes through Caddy over HTTPS, and llama-server requires an API key on every request except its health check.

### What you need

- **Fedora 44 or later.** Fedora Server is assumed, but any edition works.
- **An AMD GPU with 32 GB of VRAM**, such as the Radeon AI PRO R9700. A 24 GB card also works with fewer slots or less context per slot (see [section 2](#2-sizing-how-many-people-can-share-one-gpu)).
- **32 GB or more of system RAM.** llama-server keeps a cache of recent prompts in system memory (8 GB by default).
- **About 60 GB of free disk space** for container images, the model, and chat data.
- **Two DNS names** that point to the server's IP address. This guide uses `chat.example.lan` and `llm.example.lan`; replace them with your own everywhere they appear. If you don't run local DNS, you can add the names to each client's `/etc/hosts`.
- **A static IP address** (or DHCP reservation) for the server.

---

## 2. Sizing: how many people can share one GPU?

A shared server has to divide two things among its users: GPU memory for context, and GPU time.

### Memory: slots and context

llama-server handles concurrent requests with **slots**. Each slot processes one request at a time; requests beyond the number of slots wait in a queue. Each slot needs KV cache memory for its context.

| GPU | Suggested starting point |
|---|---|
| 32 GB | `--parallel 4 --ctx-size 262144` (4 × 64K) |
| 32 GB, after testing | `--parallel 6 --ctx-size 393216` (6 × 64K) |
| 24 GB | `--parallel 2 --ctx-size 65536` (2 × 32K), or a 3-bit quantization of the model |

llama-server divides the total `--ctx-size` evenly among the slots, so each user's maximum context is `ctx-size ÷ parallel`.

<details>
<summary>How the memory adds up</summary>

Qwen3.6-35B-A3B needs only about **20 KiB of KV cache per token** (at f16), because only 10 of its 40 layers use full attention. On a 32 GB card:

| | Size |
|---|---|
| Model weights (Q4_K_M, without vision) | ~20.5 GB |
| Compute buffers and overhead | ~1.5–2 GB |
| **Left for KV cache** | **~9–10 GB**, room for ~450,000 tokens of context in total |

This guide starts with **4 slots of 64K tokens each** (262,144 tokens in total, about 5 GiB of KV cache), which leaves a comfortable margin. After you [measure your capacity](#10-measure-your-capacity), you might move to 6 slots of 64K, or 4 slots of 96K. [Section 5](#5-the-inference-service) also describes a shared context pool, which divides memory among slots as needed instead of evenly.

</details>

<!-- VERIFY: Actual VRAM use of Qwen3.6-35B-A3B Q4_K_M at each setting on an R9700. -->

### Time: how active your team is

How many *people* a server supports depends more on how they use it than on the hardware:

- **People chatting** in a browser are active perhaps 5–10% of the time. They spend most of it reading and typing.
- **Coding agents** keep the server busy for the whole task, and each step re-sends a long context (often 20,000–50,000 tokens).

Rough estimates for one R9700 running this model:

| Workload | Approximate capacity |
|---|---|
| People chatting | 25–30 people |
| Coding agents running simultaneously | 4–8 |
| Mixed team | ~15 people, several of them running agents |

These are estimates from the card's memory bandwidth and compute, not measurements. [Section 10](#10-measure-your-capacity) shows how to measure your own.

---

## 3. Prepare the server

Install Fedora Server and update it:

```
sudo dnf upgrade --refresh
sudo reboot
```

Podman is installed by default on all Fedora editions. All commands in this guide that manage containers use `sudo`, because the services run as system services (rootful Podman), so they start at boot without anyone logging in.

### Check the GPU

```
ls -l /dev/kfd /dev/dri/renderD*
```

Both should exist with `crw-rw-rw-` permissions (Fedora's default). The containers in this guide use their own user ID ranges, so they rely on these permissions rather than on group membership.

<!-- VERIFY: ROCm works inside a rootful container with UserNS=auto, relying on the devices' 0666 permissions. -->

### Download the container images

The ROCm image is large (about 8 GB), so download all images before creating the services. That way the first start doesn't time out:

```
sudo podman pull ghcr.io/ggml-org/llama.cpp:server-rocm-v1.1.1
sudo podman pull ghcr.io/open-webui/open-webui:v0.14.0
sudo podman pull docker.io/library/caddy:2.11.9
```

This guide uses **pinned version tags** (`v1.1.1`, `v0.14.0`, `2.11.9`) rather than `latest`. Check each project for its current version before you start.

<details>
<summary>Why pinned version tags</summary>

On a shared server, you want to choose when components change, test updates, and be able to roll back. See [Updating](#updating) for how to move to newer versions.

</details>

### Check that ROCm sees the GPU

```
sudo podman run --rm \
  --device /dev/kfd --device /dev/dri \
  --security-opt label=disable --userns=auto \
  ghcr.io/ggml-org/llama.cpp:server-rocm-v1.1.1 --list-devices
```

You should see your GPU listed. If not, see the troubleshooting section of the [single-user tutorial](local-llm-stack-tutorial.md#troubleshooting).

### Open the firewall

Allow HTTPS (TCP and UDP for HTTP/3) and HTTP (which Caddy uses only to redirect to HTTPS):

```
sudo firewall-cmd --permanent --add-service=https --add-service=http3 --add-service=http
sudo firewall-cmd --reload
```

---

## 4. Create the network and secrets

Rootful Quadlet files live in `/etc/containers/systemd/`.

### The private network

Create `/etc/containers/systemd/llm.network`:

```ini
[Network]
NetworkName=llm
```

Containers on this network can reach each other by container name (for example, `http://llama:8080`). Only Caddy publishes ports on the host.

### Where data is stored

The services store their data in four named Podman volumes. You don't need to create them: Podman creates each one the first time a container that uses it starts.

| Volume | Contains | Back up? |
|---|---|---|
| `llm-models` | Downloaded models | No; can be downloaded again |
| `open-webui-data` | User accounts, chat history, settings | **Yes** |
| `caddy-data` | Certificates, including your internal certificate authority's private key | **Yes** |
| `caddy-config` | Caddy's runtime configuration | No |

### API keys

Each person or program that uses the API gets its own key. Using one key per person means you can revoke a single person's access without affecting anyone else.

Create a key file, readable only by root. Each key is a line of its own; lines starting with `#` are comments, which you can use to record who owns each key:

```
sudo install -d -m 700 /root/llm
sudo sh -c '
umask 077
{
  echo "# open-webui (service)"; openssl rand -hex 32
  echo "# alice";                 openssl rand -hex 32
  echo "# bob";                   openssl rand -hex 32
} > /root/llm/api-keys
'
sudo cat /root/llm/api-keys
```

Store the file as a Podman secret, so the container can read it without the file being part of any image or volume:

```
sudo podman secret create llm-api-keys /root/llm/api-keys
```

Open WebUI needs its own copy of its key (the first key in the file), and a secret key for signing login sessions:

```
sudo sed -n '2p' /root/llm/api-keys | sudo podman secret create open-webui-llm-key -
openssl rand -hex 32 | sudo podman secret create open-webui-secret-key -
```

Give each team member their key privately, for example through your password manager.

---

## 5. The inference service

Create `/etc/containers/systemd/llama.container`:

```ini
[Unit]
Description=llama.cpp inference server (ROCm)

[Container]
Image=ghcr.io/ggml-org/llama.cpp:server-rocm-v1.1.1
ContainerName=llama
Network=llm.network
UserNS=auto

# GPU access. See the single-user tutorial for why SELinux labeling is
# disabled for this container.
AddDevice=/dev/kfd
AddDevice=/dev/dri
SecurityLabelDisable=true

# Hardening
DropCapability=all
NoNewPrivileges=true

# Models and API keys
Volume=llm-models:/models
Environment=LLAMA_CACHE=/models
Secret=llm-api-keys,type=mount,target=/run/secrets/llm-api-keys

# VERIFY: Quadlet accepts backslash line continuations in Exec=
Exec=-hf ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M \
     --no-mmproj \
     --alias qwen3.6-35b-a3b \
     --api-key-file /run/secrets/llm-api-keys \
     --parallel 4 \
     --ctx-size 262144 \
     --n-gpu-layers all \
     --flash-attn on \
     --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 \
     --metrics \
     --no-slots \
     --no-webui

[Service]
TimeoutStartSec=900
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

<details>
<summary>What each setting does</summary>

| Setting | Meaning |
|---|---|
| `UserNS=auto` | The container gets its own range of user IDs. Its "root" user has no privileges on the host. |
| `Secret=llm-api-keys,...` | Makes the key file available inside the container at `/run/secrets/llm-api-keys`. |
| `-hf ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M` | Downloads the model (~20.5 GB) on first start. This repository is maintained by the llama.cpp project. |
| `--no-mmproj` | Skips the vision component. Remove it if your team wants to send images (it adds ~0.9 GB). |
| `--api-key-file` | Requires one of the listed keys on every request except `/health`. |
| `--parallel 4 --ctx-size 262144` | Four slots, each with 64K tokens of context (see [section 2](#2-sizing-how-many-people-can-share-one-gpu)). |
| `--temp 0.6 ...` | Default sampling settings Qwen recommends for coding with thinking mode. Clients can override them per request. |
| `--metrics` | Enables a Prometheus `/metrics` endpoint (requires an API key). |
| `--no-slots` | Disables the `/slots` endpoint, which shows details about requests in progress. Other users shouldn't see them. |
| `--no-webui` | Disables llama-server's built-in chat page; your team uses Open WebUI instead. |

</details>

<details>
<summary>Optional: a shared context pool</summary>

With the settings above, each slot has a fixed 64K-token limit. llama-server can instead give all slots one *unified* pool of KV cache (`--kv-unified`), so one user can take a long context while others use short ones. You can cap any single request's share with `--kv-unified-per-slot`:

```
--parallel 4 --kv-unified --kv-unified-per-slot 131072 --ctx-size 262144
```

This lets any single request use up to 128K tokens, as long as the 256K total isn't exhausted. It uses memory more efficiently, but makes performance less predictable when many people need long contexts at once. Start with fixed slots, and switch if your team regularly needs longer contexts.

</details>

<!-- VERIFY: Behavior when the unified pool is exhausted (requests deferred vs. evicted). -->

<details>
<summary>Thinking mode on a shared server</summary>

Qwen3.6 thinks before answering by default. That improves accuracy, but every thinking token occupies GPU time other people are waiting for. Clients can turn thinking off for an individual request with `"chat_template_kwargs": {"enable_thinking": false}`. Some teams instead turn it off server-wide with `--reasoning off` and Qwen's non-thinking sampling settings (`--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5`). The single-user tutorial describes both options.

</details>

---

## 6. The chat service: Open WebUI

Create `/etc/containers/systemd/open-webui.container`:

```ini
[Unit]
Description=Open WebUI
Wants=llama.service
After=llama.service

[Container]
Image=ghcr.io/open-webui/open-webui:v0.14.0
ContainerName=open-webui
Network=llm.network
UserNS=auto
NoNewPrivileges=true

Volume=open-webui-data:/app/backend/data

# Connect to llama-server
Environment=OPENAI_API_BASE_URL=http://llama:8080/v1
Secret=open-webui-llm-key,type=env,target=OPENAI_API_KEY
Environment=ENABLE_OLLAMA_API=false

# Accounts and sessions
Environment=WEBUI_URL=https://chat.example.lan
Secret=open-webui-secret-key,type=env,target=WEBUI_SECRET_KEY
Environment=ENABLE_SIGNUP=true
Environment=DEFAULT_USER_ROLE=pending

[Service]
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

How accounts work:

- **The first account created becomes the administrator.** Create yours immediately after starting the service, before telling anyone the address.
- **New sign-ups wait for approval** (`DEFAULT_USER_ROLE=pending`). The administrator approves them in the admin panel. To stop self-registration entirely, set `ENABLE_SIGNUP=false` and create accounts yourself.
- **Settings in environment variables only apply the first time Open WebUI starts.** After that, Open WebUI stores its configuration in its database, and you change it in the admin panel. This catches many people out.

<details>
<summary>Optional: single sign-on</summary>

If your organization has an OpenID Connect identity provider (such as Keycloak, Authentik, or a cloud identity service), Open WebUI can use it for logins. Add these settings, using values from your identity provider:

```ini
Environment=ENABLE_OAUTH_SIGNUP=true
Environment=OAUTH_PROVIDER_NAME=Company SSO
Environment=OPENID_PROVIDER_URL=https://sso.example.lan/.well-known/openid-configuration
Environment=OAUTH_CLIENT_ID=open-webui
Secret=open-webui-oauth-secret,type=env,target=OAUTH_CLIENT_SECRET
```

</details>

### License note

Open WebUI uses a BSD-3-based license with an added branding clause: you may not remove or change the "Open WebUI" branding unless you have 50 or fewer users in any 30-day period (or have permission from the project). Using it unmodified is fine at any scale.

---

## 7. The HTTPS front end: Caddy

### The Caddyfile

Create the configuration directory and file:

```
sudo install -d /etc/llm/caddy
sudo nano /etc/llm/caddy/Caddyfile
```

```
{
	# VERIFY: option names and whether this is needed; protects long,
	# non-streaming requests that send nothing for over a minute.
	servers {
		timeouts {
			write_idle 10m
		}
	}
}

chat.example.lan {
	tls internal
	reverse_proxy open-webui:8080
}

llm.example.lan {
	tls internal
	reverse_proxy llama:8080
}
```

`tls internal` tells Caddy to create its own private certificate authority (CA) and issue certificates from it. That works for any internal name without depending on outside services, but team members' computers must be told to trust your CA (see [section 9](#trust-the-servers-certificate-authority)).

Caddy streams responses (the token-by-token output clients show as text appears) without any extra configuration.

<details>
<summary>Using publicly trusted certificates instead</summary>

If your DNS names are under a public domain you control, Caddy can get certificates from Let's Encrypt. For a server that isn't reachable from the internet, this requires the *DNS challenge*, which needs a Caddy build with a plugin for your DNS provider. Replace `tls internal` with the appropriate configuration. Clients then need no extra setup.

</details>

### The service

Create `/etc/containers/systemd/caddy.container`:

```ini
[Unit]
Description=Caddy HTTPS reverse proxy
Wants=open-webui.service llama.service
After=open-webui.service llama.service

[Container]
Image=docker.io/library/caddy:2.11.9
ContainerName=caddy
Network=llm.network
UserNS=auto
NoNewPrivileges=true

PublishPort=80:80
PublishPort=443:443
PublishPort=443:443/udp

Volume=/etc/llm/caddy/Caddyfile:/etc/caddy/Caddyfile:ro,Z
Volume=caddy-data:/data
Volume=caddy-config:/config

[Service]
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

---

## 8. Start everything and test

Tell systemd to read the new files, then start the services:

```
sudo systemctl daemon-reload
sudo systemctl start llama open-webui caddy
```

On the first start, llama-server downloads the model. Follow its progress:

```
sudo journalctl -u llama -f
```

Wait until you see `server is listening`. Then check each layer:

```
# llama-server health (no key needed)
curl -k https://llm.example.lan/health

# A request without a key should be refused (HTTP 401)
curl -k https://llm.example.lan/v1/models

# A request with a key should list the model
curl -k -H "Authorization: Bearer YOUR_KEY" https://llm.example.lan/v1/models
```

(`-k` skips certificate checks for this quick test; clients will trust your CA properly after the next section.)

Then open **https://chat.example.lan** in a browser and **create the administrator account right away**.

All services start automatically at boot because of their `[Install]` sections. You can also see and control them in Cockpit (`https://your-server:9090`), under **Podman containers**, if the `cockpit-podman` package is installed.

<!-- VERIFY: Named volumes are owned correctly for UserNS=auto containers on first use. -->

---

## 9. Connect clients

### Trust the server's certificate authority

Copy Caddy's root certificate from the server:

```
sudo podman exec caddy cat /data/caddy/pki/authorities/local/root.crt > llm-server-ca.crt
```

Distribute `llm-server-ca.crt` to your team (it's a public certificate, not a secret). On each **Fedora** client:

```
sudo cp llm-server-ca.crt /etc/pki/ca-trust/source/anchors/
sudo update-ca-trust
```

Fedora's packaged Goose, `curl`, and most command-line tools use the system trust store. Browsers on Fedora generally do too; if yours doesn't, import the certificate in its settings. If you run Goose inside a Toolbx container, also run these two commands inside the toolbox.

<!-- VERIFY: Firefox and Chromium on Fedora trust certificates added via update-ca-trust; whether Toolbx containers see the host's trust anchors. -->

**Keep `caddy-data` safe.** It contains the CA's private key. Anyone who has it can create certificates your team's computers will trust.

### Goose

Follow the [single-user tutorial](local-llm-stack-tutorial.md#step-5-install-goose-in-a-toolbx-container) to install Goose, but use these settings in `~/.bashrc.d/goose-local.sh`:

```bash
export GOOSE_PROVIDER=openai
export OPENAI_HOST=https://llm.example.lan
export OPENAI_API_KEY=your-personal-key
export GOOSE_MODEL=qwen3.6-35b-a3b
export GOOSE_CONTEXT_LIMIT=65536   # the per-slot context on the server
export GOOSE_MODE=approve
```

### Other clients

Any OpenAI-compatible client works. Give it:

| Setting | Value |
|---|---|
| Base URL | `https://llm.example.lan/v1` |
| API key | The person's own key |
| Model | `qwen3.6-35b-a3b` |
| Context length | 65536 (or whatever each slot has) |

For example, use Zed's "OpenAI compatible" provider, or VS Code's custom endpoint model provider.

### The browser

Team members go to **https://chat.example.lan**, sign up (or sign in with single sign-on), and wait for an administrator to approve their account.

---

## 10. Measure your capacity

The estimates in [section 2](#2-sizing-how-many-people-can-share-one-gpu) are a starting point. Measure your own hardware before inviting the whole team.

### Synthetic benchmark

llama.cpp's `llama-batched-bench` measures throughput with several simultaneous requests and different prompt lengths. It isn't included in the server image, so this uses the larger `full-rocm` image, which contains all of llama.cpp's tools. Stop the service first so the benchmark has the whole GPU:

```
sudo systemctl stop llama
sudo podman run --rm \
  --device /dev/kfd --device /dev/dri \
  --security-opt label=disable --userns=auto \
  -v llm-models:/models -e LLAMA_CACHE=/models \
  --entrypoint /app/llama-batched-bench \
  ghcr.io/ggml-org/llama.cpp:full-rocm-v1.1.1 \
  -hf ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M --no-mmproj \
  -c 262144 -fa on \
  -npp 4096,16384,32768 -ntg 256 -npl 1,2,4,6
sudo systemctl start llama
```

This prints prompt processing speed (`S_PP`) and generation speed (`S_TG`) for 1, 2, 4, and 6 parallel requests with 4K, 16K, and 32K-token prompts. Look for:

- **Generation speed per user** at your planned number of slots. Above ~10 tokens per second feels fine for chat; agents benefit from more.
- **How long a 32K-token prompt takes to process.** That's how long an agent user waits at the start of a step when nothing is cached.


### Watch real use

Once people are using the server, its metrics show whether it keeps up. Fetch them with any API key:

```
curl -s -H "Authorization: Bearer YOUR_KEY" https://llm.example.lan/metrics | grep -E '^llamacpp:'
```

The most useful values:

| Metric | What it tells you |
|---|---|
| `llamacpp:requests_processing` | Requests running right now |
| `llamacpp:requests_deferred` | Requests waiting for a free slot. If this is often above zero, you need more slots, or the server is at capacity |
| `llamacpp:prompt_tokens_seconds` | Prompt processing speed |
| `llamacpp:predicted_tokens_seconds` | Generation speed |
| `llamacpp:prompt_tokens_total`, `llamacpp:tokens_predicted_total` | Total usage, to watch trends over time |

For dashboards and alerts, point Prometheus at `/metrics` with a dedicated API key as the bearer token.

Please consider sharing your benchmark results with the Fedora AI/ML SIG (see the end of this guide). Real measurements from different hardware help everyone.

---

## 11. Day-to-day operation

### Adding and removing people

**API access:** Edit `/root/llm/api-keys` (add a comment line and a new key, or delete someone's key), then replace the secret and restart llama-server:

```
sudo podman secret create --replace llm-api-keys /root/llm/api-keys
sudo systemctl restart llama
```

Restarting interrupts requests in progress and briefly unloads the model, so do it when the server is quiet. Restarting after a key change doesn't download the model again.

**Browser access:** Use the admin panel in Open WebUI to approve, deactivate, or delete accounts. With single sign-on, removing someone from your identity provider also removes their access.

### Updating

Because the images use pinned tags, nothing changes until you decide. To update a component:

1. Check the project's release notes.
2. Pull the new image, for example `sudo podman pull ghcr.io/ggml-org/llama.cpp:server-rocm-v1.2.0`. For llama.cpp, prefer stable releases (numbered like `v1.2.0`) over the `b`-numbered prerelease builds between them.
3. Edit the `Image=` line in the `.container` file.
4. Run `sudo systemctl daemon-reload` and `sudo systemctl restart llama`.
5. Test. To roll back, restore the old tag and restart.

Before updating Open WebUI, back up its volume. New versions sometimes migrate the database.

Keep Fedora itself updated with `sudo dnf upgrade` as usual, including the kernel, which provides the GPU driver.

### Backups

Back up the `open-webui-data` and `caddy-data` volumes, the files in `/etc/containers/systemd/` and `/etc/llm/`, and `/root/llm/api-keys`. For example:

```
sudo systemctl stop open-webui
sudo podman volume export open-webui-data -o /root/backup/open-webui-data.tar
sudo systemctl start open-webui
sudo podman volume export caddy-data -o /root/backup/caddy-data.tar
```

Treat the backups as sensitive: they contain chat histories, the CA private key, and API keys.

### Changing the model

Edit the `-hf` and `--alias` lines in `llama.container`, restart the service, and tell your team the new model name. Old models remain in the `llm-models` volume until you remove them. To start fresh, stop llama-server and run `sudo podman volume rm llm-models`.

---

## 12. Privacy and team policy

People will paste code, logs, and possibly customer data into a shared assistant. Decide on a policy before launch, and tell your team what it is.

**What is stored, and where:**

| Component | What it keeps |
|---|---|
| llama-server | Does not log prompts or responses at its default log level. Recent prompts are held in GPU and system memory for caching and are lost on restart. Don't enable verbose logging (`-v`) on a shared server unless you're debugging. |
| Open WebUI | Stores each user's chat history in its database, in the `open-webui-data` volume, until the user deletes it. Administrators may be able to view users' chats, depending on settings. |
| Caddy | Logs nothing by default. Access logs, if you enable them, contain IP addresses and URLs, but not request contents. |
| systemd journal | Service logs from the components above. |

<!-- VERIFY: Open WebUI's current setting for administrator access to user chats (ENABLE_ADMIN_CHAT_ACCESS) and its default. -->

**Questions your policy should answer:**

- What kinds of data may people send to the assistant? (For example: source code yes, customer personal data no.)
- How long are chat histories kept, and who may read them?
- Who administers the server and has access to its backups?
- How should people report bad, harmful, or incorrect output?
- Which model license applies to the output? (Apache 2.0 for the model in this guide.)

**Remind people that models make mistakes.** Generated code needs the same review as code from any other source.

---

## 13. When to scale up

Signs you're outgrowing this setup:

- `llamacpp:requests_deferred` is regularly above zero, and people notice waiting
- Agent users regularly run out of context
- You need several models at once (for example, a fast model for chat and a stronger one for agents)
- You need per-person usage reports, budgets, or rate limits

Options, roughly in order of effort:

1. **Tune what you have.** Adjust the number of slots and context size based on your measurements. Quantize the KV cache (`--cache-type-k q8_0 --cache-type-v q8_0`) to fit more context in the same memory. Turn thinking off server-wide if speed matters more than depth.
2. **Add an API gateway.** A gateway such as **LiteLLM** sits between clients and inference servers. It issues per-person API keys with usage tracking, budgets, and rate limits, and routes several models (on one or more servers) behind one address. LiteLLM's key management requires a PostgreSQL database. Be careful with updates: LiteLLM had two software supply-chain compromises in 2026, including malicious container images published under its normal tags in October. Pin its image by digest, verify signatures, and never enable automatic updates for it.
3. **Serve several models.** llama-server's router mode, or a proxy such as llama-swap, can load and unload models on demand, but switching takes time and memory. For models used at the same time, run several llama-server containers, each sized to fit.
4. **Add a GPU.** With two 32 GB cards (64 GB in total), **vLLM** becomes a strong option. It splits one model across both GPUs (*tensor parallelism*), can run official FP8 model releases, and batches many simultaneous requests much more efficiently than llama.cpp. vLLM supports AMD Instinct, Radeon RX 7900 and RX 9000 series, and Radeon AI PRO GPUs through ROCm, with official container images.
5. **Add servers.** Put different models, or copies of the same model, on separate machines behind a gateway.
6. **Build an appliance image.** With Fedora's image mode (bootc), you can build the whole server, including its Quadlet files, as a container image. Every server you deploy is then identical, and updates and rollbacks are atomic.

---

## Share your results

The Fedora AI/ML SIG wants to hear how shared deployments work in practice. Post on [Fedora Discussion](https://discussion.fedoraproject.org/) with the `ai-ml-sig` tag, or join `#ai-ml:fedoraproject.org` on Matrix. Benchmark results (GPU, model, quantization, slots, context size, and the `llama-batched-bench` table) are especially welcome.

---

## References

- llama-server options: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- llama.cpp container images: https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md
- Qwen3.6-35B-A3B model card: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- Qwen3.6-35B-A3B GGUF (ggml-org): https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF
- Podman Quadlet: https://docs.podman.io/en/latest/markdown/podman-systemd.unit.5.html
- Podman secrets: https://docs.podman.io/en/latest/markdown/podman-secret-create.1.html
- Open WebUI environment variables: https://docs.openwebui.com/reference/env-configuration
- Open WebUI license: https://docs.openwebui.com/license/
- Caddy automatic HTTPS: https://caddyserver.com/docs/automatic-https
- Caddy reverse proxy: https://caddyserver.com/docs/caddyfile/directives/reverse_proxy
- LiteLLM proxy: https://docs.litellm.ai/docs/proxy/virtual_keys
- LiteLLM October 2026 security incident: https://docs.litellm.ai/blog/security-incident-oct-21-2026
- vLLM on ROCm: https://github.com/vllm-project/vllm/blob/main/docs/getting_started/installation/gpu.rocm.inc.md
- Cockpit Podman: https://github.com/cockpit-project/cockpit-podman
