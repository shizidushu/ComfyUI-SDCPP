# ComfyUI-SDCPP

A custom node for **ComfyUI** that integrates the powerful [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) inference engine. This node brings high-performance, `gguf` quantized model support to ComfyUI, with massive optimization specifically for Apple Silicon (Metal) devices to efficiently run huge models like Flux!

## 🌟 Features

- **GGUF Support In ComfyUI**: Automatically patches ComfyUI's model loaders to recognize `.gguf` extensions. You can effortlessly load `unet`, `vae`, and `clip` files in GGUF format!
- **Apple Silicon / Metal Optimization**: 
  - Forces GGML to correctly locate the `ggml-metal.metal` shader files, preventing silent CPU fallbacks.
  - Implements `enable_mmap` and `offload_params_to_cpu` for native zero-copy streaming directly from ssd to Unified Memory. Massively reduces swapping out RAM, preventing OOMs (Out Of Memory) entirely.
- **Flash Attention**: Greatly speeds up generation and reduces VRAM/RAM load footprint.
- **Sampler / RNG / Offload Controls**: Exposes the sd.cpp `sampling_method`, `rng_type` and `offload_to_cpu` options directly in the node.
- **ComfyUI Compatibility**: Fully integrates with ComfyUI's step progress bar, interruption triggers (Cancel button), and robustly translates the output directly into perfectly contiguous standard `IMAGE` tensors, seamlessly compatible with downstream ComfyUI PyTorch nodes.

## 📦 Installation
1. Ensure your Python environment has the `stable_diffusion_cpp` bindings installed:
   ```bash
   pip install stable-diffusion-cpp-python
   ```
2. Navigate to your ComfyUI `custom_nodes` folder and clone this repository (or copy the `ComfyUI-SDCPP` folder inside):
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/your-username/ComfyUI-SDCPP.git
   ```
3. Boot up ComfyUI!

## 🚀 Usage

Inside ComfyUI:
1. Double click the workspace (or search the node list) and add: **`SD.cpp Flux (UNet/VAE/CLIP)`**.
2. Place your downloaded `.gguf` files into the standard ComfyUI directories:
   - `ComfyUI/models/unet/`
   - `ComfyUI/models/clip/`
   - `ComfyUI/models/vae/`
   *(Node specifically ensures any `qwen` / `mistral` / `llama` named text encoders route to the `llm_path` for correct Flux handling).*

3. Select your UNet, CLIP, and VAE.
4. Set your prompt, resolution, and steps, then click **Queue Prompt**.

### Optional sampler settings

| Option | Values | Default | sd.cpp equivalent |
| --- | --- | --- | --- |
| `sampling_method` | `default`, `euler`, `euler_a`, `heun`, `dpm2`, `dpm++2s_a`, `dpm++2m`, `dpm++2mv2`, `ipndm`, `ipndm_v`, `lcm`, `ddim_trailing`, `tcd`, `res_multistep`, `res_2s`, `er_sde`, `euler_cfg_pp`, `euler_a_cfg_pp`, `euler_ge`, `dpm++2m_sde`, `dpm++2m_sde_bt`, `lms` | `default` | `--sampling-method` |
| `rng_type` | `default`, `cuda`, `cpu` | `default` | `--rng` |
| `offload_to_cpu` | `true` / `false` | `true` | `--offload-to-cpu` |
| `sigmas` | preset name or comma separated values | empty | `--sigmas` |

`default` lets sd.cpp pick the sampler for the loaded model. `rng_type` also drives the
sampler RNG, matching the `--rng` flag of `sd-cli`. Changing `rng_type` or
`offload_to_cpu` reloads the model, since both are context level settings.

`sigmas` takes one of the named presets of sd.cpp, or a comma separated list of
values. The presets are `qwen-image-2.1-turbo`, `p-h3-image`, `minimax-h3-image`,
`hyperflow-h3-flash-4`, `hyperflow-h3-flash-6` and `hyperflow-h3-flash-8`.
MiniMax-H3-Image needs `minimax-h3-image` and 6 steps.

`picture_1` … `picture_16` are upload fields for reference images, used by Flux
Kontext and MiniMax-H3 Ref2VA. Each slot holds one image, picked from the
ComfyUI input folder or uploaded through the dropdown. The filled slots are
passed to the model in slot order, and empty slots are skipped. Leave them
all empty for plain text to image generation.

## 🔧 Acknowledgements
Powered by [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) and [ggml](https://github.com/ggerganov/ggml).
