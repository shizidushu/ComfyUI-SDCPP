import gc
import os

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import comfy.utils
import folder_paths
import stable_diffusion_cpp
from stable_diffusion_cpp import StableDiffusion

# --- Apple Silicon Metal Fix ---
# Force GGML to look inside the stable_diffusion_cpp installation directory
# for the ggml-metal.metal shader file, otherwise it silently falls back to CPU!
metal_path = os.path.dirname(stable_diffusion_cpp.__file__)
os.environ["GGML_METAL_PATH_RESOURCES"] = metal_path
# -------------------------------

# --- THE FIX: Tell ComfyUI to look for .gguf files ---
# We inject .gguf into the allowed extensions for these specific folders
if "unet" in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["unet"][1].add(".gguf")
    folder_paths.folder_names_and_paths["unet"][1].add(".GGUF")
if "clip" in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["clip"][1].add(".gguf")
    folder_paths.folder_names_and_paths["clip"][1].add(".GGUF")
if "vae" in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["vae"][1].add(".gguf")
    folder_paths.folder_names_and_paths["vae"][1].add(".GGUF")

# Purge ComfyUI's internal model cache so it immediately rescans the folders for our injected .GGUF files
if hasattr(folder_paths, "filename_list_cache"):
    folder_paths.filename_list_cache.clear()
if hasattr(folder_paths, "cache_helper") and hasattr(folder_paths.cache_helper, "clear"):
    folder_paths.cache_helper.clear()
# -----------------------------------------------------

# Sampling methods of sd.cpp, mirrors SAMPLE_METHOD_MAP. "default" lets sd.cpp
# pick the method for the loaded model, "sample_method_count" is not a sampler.
SAMPLING_METHODS = [
    "default",
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2mv2",
    "ipndm",
    "ipndm_v",
    "lcm",
    "ddim_trailing",
    "tcd",
    "res_multistep",
    "res_2s",
    "er_sde",
    "euler_cfg_pp",
    "euler_a_cfg_pp",
    "euler_ge",
    "dpm++2m_sde",
    "dpm++2m_sde_bt",
    "lms",
]

# RNG backends, mirrors RNG_TYPE_MAP.
RNG_TYPES = ["default", "cuda", "cpu"]

# Reference image slots, exposed as picture_1 .. picture_16.
MAX_REF_IMAGES = 16


def uploaded_images() -> list:
    """Names of the images in the ComfyUI input folder, empty first for an unset slot."""
    input_dir = folder_paths.get_input_directory()
    files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    files = folder_paths.filter_files_content_types(files, ["image"])
    return [""] + sorted(files)


class SDCppCustomFlux:
    def __init__(self):
        self.model = None
        self.current_unet = ""
        self.current_vae = ""
        self.current_clip = ""
        self.current_rng = ""
        self.current_offload = None

    @classmethod
    def INPUT_TYPES(cls):
        # Because we added .gguf above, these lists will now include your GGUF files!
        clip_list = folder_paths.get_filename_list("clip")

        # Sort so Qwen3 (or any Qwen) automatically bubbles up and becomes the default selection!
        clip_list = sorted(clip_list, key=lambda x: 0 if "qwen" in x.lower() else 1)

        image_options = uploaded_images()

        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("unet"), ),
                "vae_name": (folder_paths.get_filename_list("vae"), ),
                "clip_name": (clip_list, ),
                
                "prompt": ("STRING", {"multiline": True, "default": "A highly detailed portrait..."}),
                
                "width": ("INT", {"default": 1024, "min": 64, "max": 2048, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 2048, "step": 8}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 30.0, "step": 0.1}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff}),
                "n_threads": ("INT", {"default": -1, "min": -1, "max": 64, "step": 1}),
            },
            "optional": {
                "sampling_method": (SAMPLING_METHODS,),
                "rng_type": (RNG_TYPES,),
                "offload_to_cpu": ("BOOLEAN", {"default": True}),
                # Named preset such as "minimax-h3-image" or a comma separated list of values
                "sigmas": ("STRING", {"default": ""}),
                # Reference image slots, each one an upload field for a single image
                **{
                    f"picture_{i + 1}": (image_options, {"image_upload": True})
                    for i in range(MAX_REF_IMAGES)
                },
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "sampling/sdcpp"

    def generate(self, unet_name, vae_name, clip_name, prompt, width, height, steps, cfg_scale, seed, n_threads,
                 sampling_method="default", rng_type="default", offload_to_cpu=True, sigmas="",
                 picture_1=None, picture_2=None, picture_3=None, picture_4=None,
                 picture_5=None, picture_6=None, picture_7=None, picture_8=None,
                 picture_9=None, picture_10=None, picture_11=None, picture_12=None,
                 picture_13=None, picture_14=None, picture_15=None, picture_16=None):

        # Resolve the actual file paths on your Mac
        unet_path = folder_paths.get_full_path("unet", unet_name)
        vae_path = folder_paths.get_full_path("vae", vae_name)
        clip_path = folder_paths.get_full_path("clip", clip_name)

        # Check if you changed models in the dropdown or the context options
        paths_changed = (
            self.current_unet != unet_path or
            self.current_vae != vae_path or
            self.current_clip != clip_path or
            self.current_rng != rng_type or
            self.current_offload != offload_to_cpu
        )

        # Load the models into memory
        if self.model is None or paths_changed:
            if self.model is not None:
                try:
                    # Free the C++ memory on Apple Silicon to prevent OOM
                    if hasattr(self.model, "close"):
                        self.model.close()
                    self.model = None
                    gc.collect()
                except Exception:
                    pass

            print(f"Loading Flux UNet from {unet_path}...")

            # Route the text encoder to the correct sd.cpp argument
            kwargs = {
                "diffusion_model_path": unet_path,
                "vae_path": vae_path,
                "n_threads": n_threads,
                # RNG backend, "default" is the std generator, "cuda" and "cpu" pick one explicitly
                "rng_type": rng_type,
                "sampler_rng_type": rng_type,
                # Keep the weights in RAM and stream them in when needed
                "offload_params_to_cpu": offload_to_cpu,
                # Apple Silicon Optimization: Massively reduce unified memory footprint
                "flash_attn": True,
                # Pure Metal Memory Optimization: Native zero-copy streaming from SSD mapping to avoid RAM duplication
                "enable_mmap": True,
            }

            # Route the LLM based text encoders to llm_path, the T5 ones to t5xxl_path
            clip_lower = clip_name.lower()
            if any(key in clip_lower for key in ("qwen", "mistral", "llama", "minimax", "hyvid")):
                kwargs["llm_path"] = clip_path
            else:
                kwargs["t5xxl_path"] = clip_path

            self.model = StableDiffusion(**kwargs)

            # Cache the paths so it doesn't reload on every generation
            self.current_unet = unet_path
            self.current_vae = vae_path
            self.current_clip = clip_path
            self.current_rng = rng_type
            self.current_offload = offload_to_cpu

        print("Generating image...")

        # Initialize ComfyUI progress bar and interruption checks
        pbar = comfy.utils.ProgressBar(steps)
        def progress_callback(step: int, steps_total: int, ttime: float):
            # Check if user clicked Cancel correctly
            comfy.model_management.throw_exception_if_processing_interrupted()

            # sd.cpp reports progress for the text encoder and the vae as well, only the
            # sampling phase reports the requested number of steps
            if steps_total != steps:
                return

            if hasattr(pbar, "update_absolute"):
                pbar.update_absolute(step, steps_total)
            else:
                pbar.update(1)

        # Load the reference images of the filled in slots
        ref_images = []
        for name in [picture_1, picture_2, picture_3, picture_4, picture_5, picture_6, picture_7, picture_8,
                     picture_9, picture_10, picture_11, picture_12, picture_13, picture_14, picture_15, picture_16]:
            if not name:
                continue
            with Image.open(folder_paths.get_annotated_filepath(name)) as img:
                ref_images.append(img.convert("RGB"))

        # FIX: The method is generate_image, not txt2img
        result = self.model.generate_image(
            prompt=prompt,
            negative_prompt="", # Flux ignores negative prompts
            width=width,
            height=height,
            sample_steps=steps,
            cfg_scale=cfg_scale,
            seed=seed if seed != -1 else 42,
            sample_method=sampling_method,
            sigmas=sigmas.strip() or None,
            ref_images=ref_images or None,
            progress_callback=progress_callback
        )
        
        # Final pass check if cancelled exactly as execution returned
        comfy.model_management.throw_exception_if_processing_interrupted()

        # Convert back to ComfyUI Image format
        pil_image = result[0].convert("RGB")
        img_array = np.array(pil_image).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).contiguous()

        return (img_tensor,)