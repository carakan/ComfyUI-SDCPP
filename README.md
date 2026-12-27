# ComfyUI-SDCPP

A custom node for **ComfyUI** that integrates the [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) inference engine: quantized `gguf` models inside ComfyUI, driven by an `sd-cli` binary you already have working on the machine. The plugin is backend-agnostic — it never talks to the GPU itself, the engine does, so it runs on Metal, Vulkan, CUDA, SYCL or CPU, whichever backend your binary was built with.

## 🌟 Features

- **Two backends, one plugin**:
  - **sd-cli**: **`SD.cpp Sampler (sd-cli)`** drives an already-compiled
    `stable-diffusion.cpp` binary as a subprocess. No bindings, no build step,
    and it runs *your* build — the one that already works on this machine, on
    any backend.
  - **Python bindings** (upstream): **`SD.cpp Flux (UNet/VAE/CLIP)`** drives
    the `stable_diffusion_cpp` bindings in-process.
- **GGUF support in ComfyUI**: the plugin adds `.gguf` to the extensions
  ComfyUI accepts for `unet`, `clip` and `vae` folders, so GGUF files show up
  in the dropdowns next to the safetensors ones.
- **One engine process at a time**: every render spawns its own `sd-cli`, but
  a render waits for the previous one to fully exit before it launches, and
  **Cancel** stops the running engine before the prompt is aborted. A
  cancelled render can never leave a stale engine holding the GPU under the
  next queued one.
- **Flash Attention**: sd.cpp's `--flash-attn` shrinks the activation
  footprint and speeds sampling up.
- **ComfyUI integration**: step progress bar, working Cancel, and a plain
  `IMAGE` tensor out — ready for any downstream ComfyUI node.
- **Model families**: the sd-cli backend handles whatever your binary
  supports — Flux, SD1.5/SDXL, Wan, Qwen-Image 1.x/2.1, Z-Image, Hunyuan and
  friends.

## 📦 Installation

### sd-cli backend (no Python dependencies)

1. Get a working `stable-diffusion.cpp` `sd-cli` binary for your platform and
   tell the node where it is:
   ```bash
   export SDCPP_BIN=/path/to/sd-cli
   ```
   Omitting `SDCPP_BIN` uses `sd-cli` on `$PATH`. On Windows, the sibling
   `sd-server.exe` is found next to `sd-cli.exe`; other platforms use
   `sd-server`. No ToshLLM installation or OS-specific path is required.
2. Optionally add model directories (default `~/models/imagen`), separated by
   the platform path separator (`:` on macOS/Linux, `;` on Windows):
   ```bash
   export SDCPP_MODEL_DIRS=/path/to/models:/other/models
   ```
3. Clone the plugin:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/carakan/ComfyUI-SDCPP.git
   ```
4. Boot up ComfyUI. The node registers `SD.cpp Diffusion Model (sd-cli)`,
   `SD.cpp VAE (sd-cli)`, `SD.cpp Text Encoder (sd-cli)` and
   `SD.cpp Sampler (sd-cli)`.

The env vars are read by the server process, so a change needs a ComfyUI
restart. A wrong `SDCPP_BIN` fails fast with
`FileNotFoundError: sd-cli not found at ...`.

### Stock or patched engines

The plugin launches only standard sd.cpp arguments. With the ToshLLM engine it
mirrors the tuning the native app applies; a stock build gets none of it.

```bash
export SDCPP_BIN=/path/to/your/sd-cli
export SDCPP_SERVER_BIN=/path/to/your/sd-server  # optional
```

`SDCPP_TOSHLLM_ENHANCEMENTS` selects the preset:

| value | behavior |
|---|---|
| `1` / `true` / `on` | always on |
| `0` / `false` / `off` | never |
| `auto` (default) | on when the resolved engine belongs to ToshLLM (the app bundle or a checkout of the repo) |

When it is on, `sd-cli` and `sd-server` receive the same environment the app
exports, and the sampler's defaults follow it:

| variable | value |
|---|---|
| `TOSH_MM_WIDE_DISABLE` | `1` — the wide matmul tile is tuned for LLM prefill and costs 1.7–3% on diffusion |
| `TOSH_FA_AMD` | `1` — the AMD flash-attention kernels are opt-in in the backend |
| `GGML_METAL_NCB` | command buffers per step, `min(8, max(1, ceil(width*height/450000)))`, the app's formula; server mode keeps one fixed value (`SDCPP_METAL_NCB`, default `3`) because one server serves every size |
| `TOSH_MM_ACC_HALF` | `1` when `SDCPP_HALF_PARTIALS=1` |
| `GGML_METAL_DEVICE_INDEX` | `SDCPP_GPU_INDEX` when set |
| `GGML_METAL_DEVICES` + `GGML_METAL_DEVICE_LIST` | `SDCPP_GPU_INDEX` and `SDCPP_AUX_GPU_INDEX` for a two-GPU split |
| `GGML_METAL_SHARED_BUFFERS_DISABLE` | `1` when `SDCPP_FORCE_PRIVATE_BUFFERS=1` (eGPUs) |

Every value is applied only when the variable is not already in ComfyUI's
environment, so one variable can be overridden before start. The sampler's
`flash_attention` default follows the switch, like the app's
`--flash-attn off,diffusion=on`; `text_encoder_cpu` (`--params-backend te=cpu`)
is on by default either way, also like the app.

Which executable ran is logged on every launch. This is useful for checking
that a workflow uses the intended engine when multiple builds are installed.

### Full-VRAM mode

To keep all weights and the text encoder in VRAM instead of staging them through
system RAM:

- Set `SDCPP_FULL_VRAM=1` (`true`/`yes`/`on`) before starting ComfyUI, or enable
  the sampler's **`full_vram`** widget for a single node. The per-node switch
  works for saved workflows; the environment switch also overrides old workflow
  values and needs a ComfyUI restart.
- `SDCPP_FULL_VRAM` forces `offload_to_cpu` and `text_encoder_cpu` off. No
  `--params-backend te=cpu` is passed, so the text encoder's weights stay on the
  GPU; `--eager-load` is added as well.
- With `max_vram=0`, full mode passes a high `--max-vram` cap so sd.cpp plans
  against all live free plus reclaimable VRAM instead of its default
  free-minus-512-MiB plan. Set `SDCPP_MAX_VRAM` (GiB) to choose a cap from the
  environment, or set the node's `max_vram` explicitly — an explicit node value
  wins. Full mode still cannot take VRAM from other processes, so close GPU-heavy
  apps or stop a resident server when the card is crowded.
- `text_encoder_cpu` keeps only the encoder's **parameter weights** in RAM
  (`--params-backend te=cpu`); its compute still runs on Metal and stages per
  segment. Turn it off (the full mode default) when VRAM fits to avoid that
  staging. `--backend te=cpu` is the flag that actually runs the encoder on the
  CPU and is much slower.

In server mode, `SDCPP_SERVER_IDLE_MINUTES=0` also keeps the model resident
instead of unloading it after 10 idle minutes.

Memory is a hardware/model constraint, not an OS one. Outside full mode, start
with `max_vram=0` (the engine's live free-VRAM default); use an explicit budget
such as `8` GiB or `offload_to_cpu` if a large model competes with other GPU
applications. Set `max_vram` near the card size (for example `14` on a 16 GiB
card) when you want the planner to keep weights resident.

### Python bindings backend

1. Install the bindings:
   ```bash
   pip install stable-diffusion-cpp-python
   ```
   There is no macOS x86_64 wheel — on Intel Macs the bindings must be built
   from source, and the sd-cli backend above is the way to go.
2. Clone the plugin as shown above and boot ComfyUI.

The Flux node is only registered when the bindings import successfully, so the
plugin still loads cleanly on platforms where they are unavailable.

## 🚀 Usage

### sd-cli backend

1. Add **`SD.cpp Diffusion Model (sd-cli)`**, **`SD.cpp VAE (sd-cli)`** and
   **`SD.cpp Text Encoder (sd-cli)`**, wire their outputs into
   **`SD.cpp Sampler (sd-cli)`**, then into any image node (`SaveImage`,
   upscalers, …).
2. Model dropdowns list ComfyUI's own model folders plus `$SDCPP_MODEL_DIRS`.
   The text encoder is routed to the right sd.cpp flag automatically
   (`--llm` for Qwen/Mistral/Llama, `--t5xxl` for T5/UMT5, `--clip_l`
   otherwise).
3. Set prompt, resolution and steps, then **Queue Prompt**.

Each render runs its own `sd-cli` process, but only one at a time: a render
waits for the previous one to fully exit before it launches, and **Cancel**
stops the running `sd-cli` (SIGTERM first, SIGKILL if it ignores that) before
the prompt is aborted, so a cancelled render never leaves the engine holding
the GPU underneath the next queued one.

Optional sampler inputs:

| input | what it does |
|---|---|
| `text_encoder_2` | second encoder for models that need two (Qwen-Image 1.x style: T5 **and** CLIP-L) |
| `vision_encoder` | the Qwen3-VL vision tower (`mmproj`), needed for reference-image (edit) workflows |
| `lora` | a LoRA from **`SD.cpp LoRA (sd-cli)`** — see the LoRA section below |
| `reference_image_1` / `reference_image_2` / `reference_image_3` / `reference_image_4` | one `IMAGE` each, passed as `--ref-image` in that order. `reference_image_4` is the img2img one (see below). Separate sockets, so the references do not have to share one size. sd.cpp still wants each reference to be a multiple of 32 in both directions |
| `max_vram` | GPU budget in GiB for the model weights. `0` = let sd.cpp use live free VRAM (in full mode this raises to all available VRAM). Lower it (e.g. `8`) when the big models do not fit; an explicit value also caps full mode |
| `flash_attention` | sd.cpp flash attention on the diffusion pass (`--flash-attn off,diffusion=on`) |
| `text_encoder_cpu` | keep the text encoder's parameter weights in system RAM (`--params-backend te=cpu`, default on). Compute remains on the GPU and stages per segment; off keeps them in VRAM (faster prompt encoding). Ignored when `full_vram` is on |
| `full_vram` | keep all weights and the text encoder in VRAM: ignores `offload_to_cpu` and `text_encoder_cpu`, uses all available VRAM when `max_vram=0`, and adds `--eager-load`. Same as `SDCPP_FULL_VRAM=1` |
| `sigma_preset` | a published distilled schedule (`--sigmas` + the step count it implies), e.g. `qwen-image-2.1-turbo-8step` for Qwen-Image 2.1 Turbo (8 intervals instead of 25 steps, the same list the native app ships), or `qwen-image-2.1-viggle-turbo-5step` / `-6step` / `-7step` for Viggle Turbo (raw student nodes shifted for the render width/height). The preset is the only sigma input |
| `cache_mode` | sd.cpp's step cache (`--cache-mode`): `cache-dit` / `easycache` on transformer models, `spectrum` on UNets too. Ignored when a distilled schedule is active, where every step is load-bearing |
| `randomize_prompt` | keep one option of every `{a\|b\|c}` group in the positive prompt, picked at random — on by default, see below |

A `sigma_preset` decides the render's step count: the workflow's `steps` widget
is replaced by one interval per pair of sigma values, the same way the app
sizes a distilled model. The node has no free-text sigma field: picking
`none` leaves the workflow's scheduler and steps alone. Every turbo preset
name carries its step count. The viggle presets
(`qwen-image-2.1-viggle-turbo-5step` / `-6step` / `-7step`) compute their
values from the render width and height, matching the pipeline's
resolution-dependent shift:
`mu = 0.5 + (0.9 - 0.5) * (tokens - 256) / (8192 - 256)` with
`tokens = (H/16) * (W/16)`, then `exp(mu) / (exp(mu) + (1/t - 1))` per raw
student node and a final `0.0`.

### Server mode (one resident engine instead of a process per render)

The spawn path pays for a new process, a new Metal init and a new weight load
on every render. In **server mode** the node keeps one `sd-server` process
alive and renders through its native async API, so the model stays loaded and
the second render of a workflow starts sampling right away.

The mode is a process environment switch:

| variable | default | meaning |
|---|---|---|
| `SDCPP_MODE` | `standalone` | `server` keeps one `sd-server` alive, `standalone` spawns `sd-cli` per render |
| `SDCPP_SERVER_BIN` | next to `$SDCPP_BIN` | the `sd-server` binary |
| `SDCPP_SERVER_HOST` | `127.0.0.1` | where the server listens |
| `SDCPP_SERVER_PORT` | `12727` | the port (upstream's own default, 1234, is left free) |
| `SDCPP_SERVER_IDLE_MINUTES` | `10` | unload the model after this many idle minutes; the process stays up, the VRAM goes back. `0` keeps the model resident |
| `SDCPP_SERVER_CONDITIONING_CACHE` | `8` | prompt cache size for repeat prompts |
| `SDCPP_SERVER_LOG_LEVEL` | `warn` | the server's own log level |

```sh
SDCPP_MODE=server ./start_comfyui.sh      # resident engine
SDCPP_MODE=standalone ./start_comfyui.sh  # one sd-cli per render (the default)
```

What the node does in server mode:

1. starts `sd-server` with the workflow's model context (the same
   `--diffusion-model`, `--vae`, `--llm`, `--lora-model-dir` flags the spawn
   path would use) and waits until it reports `state: ready`;
2. posts the render to `/sdcpp/v1/img_gen` and polls `/sdcpp/v1/jobs/{id}`
   over one kept-alive connection — a stop (user cancel, interrupt or timeout)
   cancels the job, never the process;
3. decodes the returned image and hands it to ComfyUI.

Differences worth knowing:

- **A cancel reaches the job.** ComfyUI's interrupt is a `BaseException`, not an
  `Exception`; the node forwards it as a job cancel, so the server's worker
  stops at the next step boundary and the next queued prompt does not wait for
  an abandoned render. The interrupt itself returns at once.
- **A warm server is left alone.** The Torch cache release (`gc`, unloading
  ComfyUI's models, `empty_cache`) runs only when the server has to load
  weights, so a warm render never unloads the models of other nodes in the
  workflow.
- **The fallback never runs beside the server.** A request that fails cancels
  its job and waits for the worker to stop before the spawn path starts, so two
  engines never draw on the same GPU.
- **LoRA travels as data, not as a tag.** The server does not read
  `<lora:file:strength>` inside the prompt, so the node strips those tags and
  sends them as the structured `lora` field instead; repeated tags for the
  same file sum their strengths. Names are expanded to the full filenames
  (`name.sdcpp.safetensors`, not just the one-extension-stripped stem) that
  the server uses to index its LoRA cache.
- **Sigma presets do not exist on the server.** The schedule has to be a list
  of numbers. A preset name (`minimax-h3-image`) sends that workflow back to
  the spawn path.
- **The plugin never depends on the server.** If it cannot be started, or a
  request fails, the render falls back to the spawn path and still completes.

A resident server holds VRAM, so the model is unloaded once the machine goes
idle (`SDCPP_SERVER_IDLE_MINUTES`); the process stays up, the card is free
again, and the next render reloads the model.

Only one server is created per host/port. Creation is serialized across ComfyUI
processes and a per-user PID registry records the model context. A new ComfyUI
process adopts a registered server whose parent exited; matching workflows do
not reload the model and mismatched workflows reuse it by stopping and
restarting that single process. A live parent keeps control of its own server,
and an unrelated process on the configured port is never killed. Server mode
does not require `sd-cli` unless a render actually falls back to standalone.

### Randomizing parts of the prompt

Write alternatives in braces in the positive prompt: `a woman wearing a
{red|blue|white} top`. Every group keeps one option, and each run picks
another one. `randomize_prompt` is **on by default** (like ComfyUI core's
dynamic prompts); switch it off to send the braces to the model literally.

- Nested groups work: `{red|{blue|white}}`.
- A fixed `seed` keeps the pick reproducible — the same seed always chooses the
  same option. `seed -1` (sd-cli picks the noise seed itself) gives a new
  option on every run.
- The expanded prompt is printed to the log (`[sd-cli] randomized prompt: …`) so
  you can see which option was used. Nothing is printed when the prompt has no
  group.
- With **ComfyUI-Impact-Pack** installed its expander is used, which also
  understands weights (`{5::red|1::blue}`) and wildcard files (`__colours__`).
  Without that pack a plain `{a|b|c}` expander is used instead.
- The prompt reaches the engine with the braces already resolved, so sd.cpp's
  own weighting syntax (`(text:1.5)`) still applies on top of it.

**Z-Image example** (896×1152, 8 steps, ~60 s measured on an Intel Mac with an
AMD RX 6800 XT, Metal backend):

| node | value |
|---|---|
| Diffusion Model | `z_image_turbo-Q4_0.gguf` |
| VAE | `z_image_ae-f16.gguf` |
| Text Encoder | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` |
| Sampler | `euler`, `discrete`, `cfg 1.0`, `flow_shift -1` (off), `vae_tiling on` |

**Qwen-Image 2.1 example** (needs a Qwen-family LLM text encoder):

| node | value |
|---|---|
| Diffusion Model | `qwen_image_2.1-Q6_K.gguf` |
| VAE | `qwen_image_2.1_vae_bf16.safetensors` |
| Text Encoder | `Qwen3VL-8B-Instruct-Q4_K_M.gguf` |
| Sampler | `euler`, `simple`, `cfg 1.0`, `guidance 3.5` (sd.cpp default), `vae_tiling on` |

Notes:

- `vae_tiling` **must stay on**: without it the VAE decode leaves a band of
  garbage across the top of the image (clearest above 768 px).
- The text encoder is routed to the right sd.cpp flag by file name: `--llm`
  for Qwen/Mistral/Llama, `--t5xxl` for T5/UMT5, `--clip_l` otherwise. Models
  that need two encoders (Qwen-Image 1.x style: T5 **and** CLIP-L) take the
  second one in the sampler's optional `text_encoder_2` input.
- `flow_shift` matches ComfyUI's `ModelSamplingAuraFlow(shift=N)`; leave it at
  `-1` for the distilled turbo checkpoints.
- The diffusion model can be quantized (`Q4_0`, `Q6_K`); the base `bf16`
  safetensors work too but need far more memory.

### Python bindings backend

Inside ComfyUI:
1. Double click the workspace (or search the node list) and add: **`SD.cpp Flux (UNet/VAE/CLIP)`**.
2. Place your downloaded `.gguf` files into the standard ComfyUI directories:
   - `ComfyUI/models/unet/`
   - `ComfyUI/models/clip/`
   - `ComfyUI/models/vae/`
   *(Node specifically ensures any `qwen` / `mistral` / `llama` named text encoders route to the `llm_path` for correct Flux handling).*

3. Select your UNet, CLIP, and VAE.
4. Set your prompt, resolution, and steps, then click **Queue Prompt**.

## Images: the canvas or a reference

The sampler takes images in two different roles. They are not the same thing,
and the difference shows in the result.

| input | what the engine does | what you get |
|---|---|---|
| `reference_image_4` | img2img: the image is VAE-encoded and the denoise starts from its noised latent | the **composition stays** — same framing, pose and background, re-textured by the prompt |
| `reference_image_1` … `reference_image_3` | the image is encoded by the vision tower and conditions the generation | a **new image** — the prompt decides the scene, the reference steers style, colours and subject |
| `input_image` | a batch of references: every image in it is one reference, like the numbered sockets | the same, in one socket |

`strength` belongs to the img2img path: 1.0 ignores the input image and
generates from noise, 0.5 keeps half of it.

Measured with an apple as the input image and the prompt "a blue ceramic
teapot on a plain white background":

- `reference_image_4` at strength 0.5 → a blue ceramic **jar** in the apple's scene:
  the layout is the input's, the look is the prompt's.
- `reference_image_1` → a clean **teapot on white**: the prompt won, the
  reference only steered it.

Every reference socket takes a batch, so one socket can carry several
references; the numbered sockets exist so references of different sizes can go
side by side. `input_image` is the batch socket: every image in it is one
reference.

Reference images need the **Qwen3-VL vision tower**
(`mmproj-Qwen3VL-8B-Instruct-F16.gguf`): connect it to the **Vision Encoder**
input. Without it the engine stops with "Qwen Image 2.1 editing requires
Qwen3-VL vision weights". A text encoder that already carries the vision
tower (the combined Qwen3-VL GGUF) does the job on its own.

## Tests

```sh
./venv/bin/python custom_nodes/ComfyUI-SDCPP/tests/test_node_schema.py
./venv/bin/python custom_nodes/ComfyUI-SDCPP/tests/test_sdserver_integration.py
```

The integration tests use a fake HTTP server for lifecycle, cancellation and
request handling, plus a real (tiny) fake CLI executable to exercise process
creation, output decoding, `PATH` lookup and argument duplication. They do not
load model weights. Real-engine smoke testing should cover both `SDCPP_MODE`
values after changing the supported request or process arguments.

The test pins the input names of every node and the order of the widget
values. ComfyUI hands the inputs to a node by name and saves the widget
values positionally, so a renamed input or a moved widget breaks the saved
workflows silently — the node loads and then renders something else. The test
also fails when a node's schema and its function disagree, which is a runtime
error on the first call.

## LoRA

stable-diffusion.cpp supports LoRAs the A1111 way: the weights live in
`--lora-model-dir` and the prompt carries `<lora:file_stem:strength>`. The
**`SD.cpp LoRA (sd-cli)`** node does that for you: it adds the directory and
the tag to the prompt.

**The key format must be sd.cpp's.** sd.cpp looks a tensor up as
`lora.<model tensor name>.lora_down` / `.lora_up`. ComfyUI writes
`diffusion_model.<module>.lora_A.weight` / `lora_B.weight`. A ComfyUI LoRA
therefore applies **0 of its tensors** — and with
`--lora-apply-mode immediately` the process aborts with a native backtrace.
Convert the file first:

```sh
python convert_lora_for_sdcpp.py <in.safetensors> [out.safetensors] [dtype]
```

The converter renames the keys and casts the weights to f16. f16 is the
default because it is small and every backend has a fast f16 path; bf16 LoRAs
work too on current engine builds, so pass `bf16` as the dtype to keep it.

After conversion the LoRA applies: a run with and without the same LoRA differ
in ~99 % of the pixels. LoRAs are applied at runtime, which costs roughly
double the time per step.

### Qwen-Image 2.1 outfit swap (edit workflow)

| node | value |
|---|---|
| Diffusion Model | `qwen_image_2.1-Q6_K.gguf` |
| VAE | `qwen_image_2.1_vae_bf16.safetensors` |
| Text Encoder | `Qwen3VL-8B-Instruct-Q4_K_M.gguf` |
| Vision Encoder | `mmproj-Qwen3VL-8B-Instruct-F16.gguf` |
| LoRA | the converted `qwen-image-2.1-outfit-swap.sdcpp.safetensors`, strength 1.0 |
| Sampler | `euler`, `simple`, `cfg 1.0`, 25 steps, `max_vram 8`, `vae_tiling` on |
| Prompt | `Dress the person in image 1 in the outfit shown in image 2. Keep their face, hair, hands, pose and the background exactly the same.` |

The two reference images go into the sampler's `reference_image_1` and
`reference_image_2` sockets: image 1 is the person, image 2 is the outfit.
Separate sockets, so the references do not have to share one size — every
image in a batch would.

Note that the prompt names the references in words ("image 1", "image 2")
rather than with `<image1>`/`<image2>` markers. sd.cpp does not substitute a
marker in the text with the image at that position: it writes its own marker
in front of every reference and puts the text after them. A prompt that says
`<image1>` names nothing, and the model falls back to copying whichever
reference is most prominent.

## 🔧 Acknowledgements
Powered by [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) and [ggml](https://github.com/ggerganov/ggml).
