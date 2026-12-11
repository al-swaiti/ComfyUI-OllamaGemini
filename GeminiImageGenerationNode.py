import os
import torch
import numpy as np
from PIL import Image
import io
import google.genai as genai
from google.genai import types
import folder_paths
import json
from .list_models import get_gemini_image_models

def rgba_to_rgb(image):
    """Convert RGBA image to RGB with white background"""
    if image.mode == 'RGBA':
        background = Image.new("RGB", image.size, (255, 255, 255))
        image = Image.alpha_composite(background.convert("RGBA"), image).convert("RGB")
    return image

def tensor_to_pil_image(tensor):
    """Convert tensor to PIL Image with RGBA support"""
    tensor = tensor.cpu()
    image_np = tensor.squeeze().mul(255).clamp(0, 255).byte().numpy()

    # Handle different channel counts
    if len(image_np.shape) == 2:  # Grayscale
        image_np = np.expand_dims(image_np, axis=-1)
    if image_np.shape[-1] == 1:   # Single channel
        image_np = np.repeat(image_np, 3, axis=-1)

    channels = image_np.shape[-1]
    mode = 'RGBA' if channels == 4 else 'RGB'

    image = Image.fromarray(image_np, mode=mode)
    return rgba_to_rgb(image)

class GeminiImageGenerator:
    @classmethod
    def INPUT_TYPES(cls):
        image_models = get_gemini_image_models()
        default_model = "gemini-nano-banana-3" if "gemini-nano-banana-3" in image_models else image_models[0] if image_models else ""

        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "A cute cartoon animal in a forest landscape"}),
                "model": (image_models, {"default": default_model}),
                # All 10 supported aspect ratios from Gemini API
                # Square: 1:1 | Landscape: 3:2, 4:3, 5:4, 16:9, 21:9 | Portrait: 2:3, 3:4, 4:5, 9:16
                "aspect_ratio": (["Auto", "Match Input", "1:1", "3:2", "4:3", "5:4", "16:9", "21:9", "2:3", "3:4", "4:5", "9:16", "1:4", "4:1", "1:8", "8:1"], {"default": "Auto"}),
                "image_size": (["512", "1K", "2K", "4K", "8K"], {"default": "1K"}),
                "file_prefix": ("STRING", {"default": "gemini_image"}),
                "enable_google_search": ("BOOLEAN", {"default": False}),
                "show_thinking": ("BOOLEAN", {"default": False}),  # Show thought process in output (Gemini 3 Pro only)
                "image_only": ("BOOLEAN", {"default": False}),  # Return only images, no text
                "seed": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
                "number_of_images": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True}),
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "image3": ("IMAGE",),
                "image4": ("IMAGE",),
                "image5": ("IMAGE",),
                "image6": ("IMAGE",),
                "image7": ("IMAGE",),
                "image8": ("IMAGE",),
                "image9": ("IMAGE",),
                "image10": ("IMAGE",),
                "image11": ("IMAGE",),
                "image12": ("IMAGE",),
                "image13": ("IMAGE",),
                "image14": ("IMAGE",),
                # New widgets go last: saved workflows store widget values by position.
                "thinking_level": (["Default", "MINIMAL", "MEDIUM", "HIGH"], {"default": "Default", "tooltip": "Set a level to also return thoughts when show_thinking is on"}),
                "background": (["Default", "TRANSPARENT", "OPAQUE"], {"default": "Default"}),
                "task": (["None", "UPSCALE", "SVG_LAYERING"], {"default": "None"}),
                "custom_size": ("STRING", {"default": "", "placeholder": "WIDTHxHEIGHT, e.g. 1024x512 (overrides image_size and aspect_ratio)"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "MASK")
    RETURN_NAMES = ("image", "response_text", "mask")
    FUNCTION = "generate_image"
    CATEGORY = "AI API/Gemini"

    DESCRIPTION = """Generate images using Google's Gemini AI models:

🍌 Nano Banana Pro (gemini-3-pro-image-preview):
  - Professional asset production up to 4K resolution
  - Advanced reasoning with "Thinking" mode
  - Up to 14 reference images (5 humans, 6 objects)
  - Google Search grounding for real-time data
  - Best for: infographics, storyboards, marketing assets, complex compositions

🍌 Nano Banana (gemini-2.5-flash-image-preview):
  - Fast and efficient, optimized for speed
  - Up to 3 reference images
  - 1024px resolution
  - Best for: quick iterations, high-volume tasks

🎨 Imagen 4.0:
  - Specialized image generation model
  - High photorealism and artistic detail

Tips:
- Describe scenes narratively, not as keyword lists
- Use photography terms (lens, lighting, camera angles)
- For text in images, use Gemini 3 Pro with quotes around text
- Enable Google Search for weather, sports, news visualizations
    """

    GEMINI_MODEL_CONFIGS = {
        "nano-banana": {
            "response_modalities": ["TEXT", "IMAGE"],
            "support_image_size": True,
            "max_reference_images": 14,
            "support_google_search": True,
            "support_thinking": True,
        },
        "gemini-3": {
            "response_modalities": ["TEXT", "IMAGE"],
            "support_image_size": True,
            "max_reference_images": 14,
            "support_google_search": True,
            "support_thinking": True,
        },
        "gemini-2.5": {
            "response_modalities": ["IMAGE"],
            "support_image_size": False,
            "max_reference_images": 3,
            "support_google_search": False,
            "support_thinking": False,
        },
        "gemini-2.0": {
            "response_modalities": ["IMAGE"],
            "support_image_size": False,
            "max_reference_images": 3,
            "support_google_search": False,
            "support_thinking": False,
        },
        "default": {
            "response_modalities": ["IMAGE"],
            "support_image_size": False,
            "max_reference_images": 1,
            "support_google_search": False,
            "support_thinking": False,
        }
    }

    def _get_model_config(self, model_name):
        """Helper to get configuration based on model name"""
        for key, config in self.GEMINI_MODEL_CONFIGS.items():
            if key in model_name:
                return config
        return self.GEMINI_MODEL_CONFIGS["default"]

    def get_gemini_api_key(self):
        try:
            config_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'config.json')
            with open(config_path, 'r') as f:
                config = json.load(f)
            api_key = config.get("GEMINI_API_KEY", "")
            if not api_key:
                return None
            return api_key
        except Exception as e:
            print(f"Error loading Gemini API key: {str(e)}")
            return None

    def save_input_image(self, image_tensor, filename_prefix):
        """Save the input tensor as an image file"""
        # Convert from tensor [B,H,W,C] to PIL Image
        if image_tensor.shape[0] > 1:
            print(f"Warning: Input has {image_tensor.shape[0]} images, using only the first one")

        # Extract first image if it's a batch
        image = image_tensor[0].cpu().numpy()

        # Ensure values are in 0-1 range
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

        # Convert to PIL
        pil_image = Image.fromarray(image)

        # Save to output directory
        output_dir = folder_paths.get_output_directory()
        temp_image_path = os.path.join(output_dir, f"{filename_prefix}_input.png")
        pil_image.save(temp_image_path)

        print(f"Saved input image to {temp_image_path}")
        return temp_image_path

    def create_empty_image(self, height=512, width=512):
        """Create an empty black image tensor with proper format for ComfyUI"""
        # Create black RGB image with shape [batch, height, width, channels]
        return torch.zeros((1, height, width, 3), dtype=torch.float32)

    def generate_image(self, prompt, model, aspect_ratio, image_size, file_prefix, enable_google_search=False, show_thinking=False, image_only=False, seed=0, number_of_images=1, negative_prompt=None, image1=None, image2=None, image3=None, image4=None, image5=None, image6=None, image7=None, image8=None, image9=None, image10=None, image11=None, image12=None, image13=None, image14=None, thinking_level="Default", background="Default", task="None", custom_size="", **kwargs):
        api_key = self.get_gemini_api_key()
        if not api_key:
            return (self.create_empty_image(), "Error: Gemini API key is missing or invalid", torch.zeros((1, 512, 512)))

        try:
            full_prompt = prompt
            if negative_prompt:
                full_prompt += f" (Negative prompt: {negative_prompt})"

            client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})

            # Handle 'Match Input' aspect ratio - detect from first input image
            effective_aspect_ratio = aspect_ratio
            preserve_ratio_prompt = ""
            if aspect_ratio == "Match Input":
                all_images = [image1, image2, image3, image4, image5, image6, image7, image8, image9, image10, image11, image12, image13, image14]
                first_image = next((img for img in all_images if img is not None), None)
                if first_image is not None:
                    # Get image dimensions from tensor [B, H, W, C]
                    h, w = first_image.shape[1], first_image.shape[2]
                    ratio = w / h
                    # Map to closest supported aspect ratio
                    supported_ratios = {
                        "1:1": 1.0, "2:3": 2/3, "3:2": 3/2, "3:4": 3/4, "4:3": 4/3,
                        "4:5": 4/5, "5:4": 5/4, "9:16": 9/16, "16:9": 16/9, "21:9": 21/9
                    }
                    closest = min(supported_ratios.items(), key=lambda x: abs(x[1] - ratio))
                    effective_aspect_ratio = closest[0]
                    # Add prompt instruction to preserve aspect ratio (recommended by Gemini docs)
                    preserve_ratio_prompt = f" Maintain the exact same aspect ratio as the input image ({effective_aspect_ratio}). Do not change the input aspect ratio."
                    print(f"📐 Match Input: Image is {w}x{h} (ratio {ratio:.2f}) → Using {effective_aspect_ratio}")
                else:
                    print("⚠️ Match Input selected but no input image provided. Using Auto.")
                    effective_aspect_ratio = "Auto"

            # Append preserve ratio instruction to prompt if needed
            if preserve_ratio_prompt:
                full_prompt = full_prompt + preserve_ratio_prompt
                print(f"📝 Added aspect ratio preservation instruction to prompt")

            # --- Smart API Method Selection ---

            # Case 1: Use the 'generate_images' method for Imagen models.
            if 'imagen' in model:
                print(f"Using 'generate_images' API for Imagen model: {model}")

                # Imagen models only support 1K and 2K (not 4K)
                effective_image_size = image_size
                if image_size == "4K":
                    effective_image_size = "2K"
                    print(f"Warning: Imagen models do not support 4K image size. Using 2K instead.")

                config_args = {
                    "number_of_images": number_of_images,
                    "image_size": effective_image_size,
                }
                # Only add aspect_ratio if not 'Auto' (let Gemini decide from prompt)
                if effective_aspect_ratio != "Auto":
                    config_args["aspect_ratio"] = effective_aspect_ratio

                # Imagen 4.0 does not support seed currently
                if "imagen-4.0" not in model:
                    config_args["seed"] = seed
                else:
                    print(f"Warning: Seed parameter is not supported for {model}. Ignoring seed.")

                config = types.GenerateImagesConfig(**config_args)

                response = client.models.generate_images(
                    model=model,
                    prompt=full_prompt,
                    config=config,
                )

                if not response.generated_images:
                    return (self.create_empty_image(), "Error: The API did not return any images.", torch.zeros((1, 512, 512)))

                # Process all generated images
                image_tensors = []
                for img_data in response.generated_images:
                    image_bytes = img_data.image.image_bytes
                    pil_image = Image.open(io.BytesIO(image_bytes))
                    if pil_image.mode != 'RGB':
                        pil_image = pil_image.convert('RGB')
                    image_np = np.array(pil_image).astype(np.float32) / 255.0
                    image_tensor = torch.from_numpy(image_np)[None,]
                    image_tensors.append(image_tensor)

                if not image_tensors:
                    return (self.create_empty_image(), "Error: Failed to process generated images.", torch.zeros((1, 512, 512)))

                # Concatenate into a batch [B, H, W, C]
                final_tensor = torch.cat(image_tensors, dim=0)
                response_text = f"Successfully generated {len(image_tensors)} images with {model}."
                return (final_tensor, response_text, torch.zeros(final_tensor.shape[:3]))

            # Case 2: Use the 'generate_content' method via the client for Gemini models.
            else:
                print(f"Using 'generate_content' API for Gemini model: {model}")

                # Get model configuration
                model_config = self._get_model_config(model)

                # Support up to 14 reference images (based on model config)
                all_images = [image1, image2, image3, image4, image5, image6, image7, image8, image9, image10, image11, image12, image13, image14]
                provided_images = [img for img in all_images if img is not None]

                max_refs = model_config["max_reference_images"]
                if len(provided_images) > max_refs:
                    print(f"Warning: Model {model} supports up to {max_refs} images. Using first {max_refs}.")
                    provided_images = provided_images[:max_refs]

                if task == "UPSCALE" and not provided_images:
                    return (self.create_empty_image(), "Error: UPSCALE needs an input image (image1).", torch.zeros((1, 512, 512)))
                contents = [] if task == "UPSCALE" else [full_prompt]
                if provided_images:
                    for img in provided_images:
                        contents.append(tensor_to_pil_image(img))

                # Build dynamic image_config
                image_config_args = {}
                # Only add aspect_ratio if not 'Auto' (let Gemini decide from prompt)
                if effective_aspect_ratio != "Auto":
                    image_config_args["aspect_ratio"] = effective_aspect_ratio
                if model_config["support_image_size"]:
                    image_config_args["image_size"] = image_size
                if custom_size.strip():
                    image_config_args["image_size"] = custom_size.strip()
                    image_config_args.pop("aspect_ratio", None)
                if background != "Default":
                    image_config_args["background"] = background
                if task != "None":
                    image_config_args["task"] = task

                # Build dynamic config_params
                # Use image_only to control response modalities
                if image_only:
                    response_mods = ["IMAGE"]
                    print("📷 Image-only mode: Response will contain only images")
                else:
                    response_mods = model_config["response_modalities"]
                
                config_params = {
                    "response_modalities": response_mods,
                    "image_config": types.ImageConfig(**image_config_args),
                    "seed": seed,
                }
                thinking_args = {}
                if thinking_level != "Default":
                    thinking_args["thinking_level"] = thinking_level
                # Saved workflows with shifted widget layouts arrive with show_thinking coerced to True; gating on the new widget keeps them unchanged.
                if show_thinking and thinking_level != "Default" and model_config["support_thinking"]:
                    thinking_args["include_thoughts"] = True
                if thinking_args:
                    config_params["thinking_config"] = types.ThinkingConfig(**thinking_args)

                # Add Google Search grounding if enabled and supported
                if enable_google_search:
                    if model_config["support_google_search"]:
                        config_params["tools"] = [{"google_search": {}}]
                        print(f"✅ Google Search grounding ENABLED for model: {model}")
                    else:
                        print(f"⚠️ Google Search requested but model '{model}' doesn't support it.")
                else:
                    print(f"ℹ️ Google Search grounding is DISABLED")

                print(f"📤 Sending prompt: {full_prompt[:200]}...")
                print(f"📐 Config: {image_config_args}")

                # Loop for number_of_images
                image_tensors = []
                mask_tensors = []
                response_texts = []
                errors = []
                
                for i in range(number_of_images):
                    print(f"Generating image {i+1}/{number_of_images}...")
                    # Adjust seed for each generation to ensure variety if seed is fixed
                    current_seed = seed + i if seed != 0 else 0
                    config_params["seed"] = current_seed
                    
                    try:
                        response = client.models.generate_content(
                            model=model,
                            contents=contents,
                            config=types.GenerateContentConfig(**config_params)
                        )

                        # Add robust checks for the response object
                        if not response.candidates:
                            raise RuntimeError(f"Prompt was blocked. Feedback: {getattr(response, 'prompt_feedback', None)}")

                        candidate = response.candidates[0]
                        if not candidate.content or not candidate.content.parts:
                            raise RuntimeError(f"The API response did not contain any image data (finish_reason: {getattr(candidate, 'finish_reason', None)}).")

                        image_parts = [part for part in candidate.content.parts if part.inline_data and not getattr(part, 'thought', False)]
                        
                        # Extract thinking process if show_thinking is enabled (Gemini 3 Pro only)
                        if show_thinking:
                            thought_texts = []
                            for part in candidate.content.parts:
                                if hasattr(part, 'thought') and part.thought:
                                    if hasattr(part, 'text') and part.text:
                                        thought_texts.append(f"💭 {part.text}")
                            if thought_texts:
                                response_texts.append(f"=== Thinking Process ===\n" + "\n".join(thought_texts))
                                print(f"🧠 Captured {len(thought_texts)} thought(s) from model")
                        
                        svg_parts = [part for part in image_parts if part.inline_data.mime_type == "image/svg+xml"]
                        for part in svg_parts:
                            folder, name, counter, _, _ = folder_paths.get_save_image_path(file_prefix, folder_paths.get_output_directory())
                            svg_path = os.path.join(folder, f"{name}_{counter:05}_.svg")
                            with open(svg_path, "wb") as f:
                                f.write(part.inline_data.data)
                            response_texts.append(f"Saved SVG: {svg_path}")
                        image_parts = [part for part in image_parts if part not in svg_parts]

                        if not image_parts:
                            if svg_parts:
                                continue
                            text_parts = [part.text for part in candidate.content.parts if hasattr(part, 'text') and part.text and not getattr(part, 'thought', False)]
                            raise RuntimeError(text_parts[0] if text_parts else "The API response did not contain an image.")

                        image_bytes = image_parts[0].inline_data.data
                        
                        # Process the resulting image bytes
                        pil_image = Image.open(io.BytesIO(image_bytes))
                        pil_image.load()
                        if pil_image.mode in ('RGBA', 'LA') or 'transparency' in pil_image.info:
                            alpha = np.array(pil_image.convert('RGBA').getchannel('A')).astype(np.float32) / 255.0
                            mask_tensor = 1.0 - torch.from_numpy(alpha)[None,]
                        else:
                            mask_tensor = torch.zeros((1, pil_image.height, pil_image.width))
                        if pil_image.mode != 'RGB':
                            pil_image = pil_image.convert('RGB')

                        image_np = np.array(pil_image).astype(np.float32) / 255.0
                        image_tensor = torch.from_numpy(image_np)[None,]
                        image_tensors.append(image_tensor)
                        mask_tensors.append(mask_tensor)
                        
                        # Check for grounding metadata
                        if hasattr(response, 'candidates') and response.candidates:
                            candidate = response.candidates[0]
                            if hasattr(candidate, 'grounding_metadata') and candidate.grounding_metadata:
                                gm = candidate.grounding_metadata
                                if hasattr(gm, 'grounding_chunks') and gm.grounding_chunks:
                                    sources = [(chunk.web.title if hasattr(chunk, 'web') and chunk.web else None) or 'Unknown' for chunk in gm.grounding_chunks[:3]]
                                    response_texts.append(f"Image {i+1}: Sources: {', '.join(sources)}")

                    except Exception as e:
                        print(f"Error generating image {i+1}: {str(e)}")
                        errors.append(str(e))
                        continue

                if not image_tensors:
                    if response_texts and not errors:
                        return (self.create_empty_image(), " | ".join(response_texts), torch.zeros((1, 512, 512)))
                    return (self.create_empty_image(), "Error: Failed to generate any images. " + " | ".join(errors), torch.zeros((1, 512, 512)))

                # Concatenate into a batch [B, H, W, C]
                final_tensor = torch.cat(image_tensors, dim=0)
                
                final_response_text = "Images generated successfully."
                if errors:
                    final_response_text += f" {len(errors)} of {number_of_images} failed: " + " | ".join(errors)
                if response_texts:
                    final_response_text += " " + " | ".join(response_texts)
                
                print(f"Final tensor shape: {final_tensor.shape}")
                return (final_tensor, final_response_text, torch.cat(mask_tensors, dim=0))

        except Exception as e:
            error_message = f"Error generating image with {model}: {str(e)}"
            print(error_message)
            import traceback
            traceback.print_exc()
            return (self.create_empty_image(), error_message, torch.zeros((1, 512, 512)))

# Register this node with ComfyUI
NODE_CLASS_MAPPINGS = {
    "GeminiImageGenerator": GeminiImageGenerator
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiImageGenerator": "Gemini Image Generator"
}