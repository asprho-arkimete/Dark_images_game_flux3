import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVideoToVideoPipeline
from diffusers.utils import export_to_video, load_video
from optimum.quanto import freeze, qint8, quantize

# Modelli disponibili: Wan-AI/Wan2.1-T2V-14B-Diffusers, Wan-AI/Wan2.1-T2V-1.3B-Diffusers
model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

# VAE in float32 per qualità migliore
vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
pipe = WanVideoToVideoPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)

flow_shift = 3.0  # 5.0 per 720p, 3.0 per 480p
pipe.scheduler = UniPCMultistepScheduler.from_config(
    pipe.scheduler.config, flow_shift=flow_shift
)

# Quantizza il text encoder (il componente più pesante nel modello 1.3B).
# Aggiungi "transformer" alla lista se vuoi risparmiare ancora VRAM.
for name in ["text_encoder"]:
    module = getattr(pipe, name)
    print(f"Quantizzo {name}")
    quantize(module, weights=qint8)
    freeze(module)

# Solo offload: NON chiamare pipe.to("cuda")
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()  # riduce il picco di VRAM del VAE float32

prompt = "A robot standing on a mountain top. The sun is setting in the background"
negative_prompt = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, "
    "many people in the background, walking backwards"
)

video = load_video(
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/hiker.mp4"
)

generator = torch.Generator(device="cpu").manual_seed(0)

output = pipe(
    video=video,
    prompt=prompt,
    negative_prompt=negative_prompt,
    height=480,
    width=720,
    guidance_scale=5.0,
    strength=0.7,
    generator=generator,
).frames[0]

export_to_video(output, "output.mp4", fps=16)