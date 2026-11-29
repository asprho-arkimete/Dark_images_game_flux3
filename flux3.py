import json
from pathlib import Path

import torch
from diffusers import ModularPipeline
from huggingface_hub import hf_hub_download
from PIL import Image
from optimum.quanto import freeze, qint8, quantize

# ============ CONFIGURAZIONE ============
REPO = "black-forest-labs/flux-3-image-klein"
PUP_REPO = "black-forest-labs/flux-3-image-klein-pup"  # serve solo per scaricare system_prompts.json (piccolo)
SIZE = 1024            # lato massimo in pixel (multiplo di 16). Se va in OOM prova 768.
STEPS = 16              # il model card indica 16 per il distillato; 8 ha funzionato nei tuoi test
SEED = 42
IMAGE_PATH = "Anastacia/Anastacia (24).jpg"
REQUEST = "Cambia il colore del vestito da rosso a blu, mantieni massima coerenza con il soggetto in foto"

# True  = il text encoder Qwen3-VL scrive una caption completa in inglese partendo da REQUEST (anche in italiano)
# False = REQUEST viene inviato al modello cosi' com'e'
USE_CAPTIONER = True
MAX_CAPTION_TOKENS = 1024
OUT_DIR = Path("output")
# ========================================

OUT_DIR.mkdir(exist_ok=True)


def fit_to_16(img, max_side):
    """Ridimensiona mantenendo le proporzioni, con lati multipli di 16."""
    w, h = img.size
    scale = max_side / max(w, h)
    w = max(16, int(round(w * scale / 16)) * 16)
    h = max(16, int(round(h * scale / 16)) * 16)
    return img.resize((w, h), Image.BICUBIC)


def next_output_path():
    i = 1
    while (OUT_DIR / f"edit_{i:03d}.png").exists():
        i += 1
    return OUT_DIR / f"edit_{i:03d}.png"


@torch.no_grad()
def write_caption(request, ref_image, system_prompt):
    """Usa il text encoder (Qwen3-VL, gia' in VRAM e quantizzato) come upsampler per l'editing.
    Stesso schema del model card del prompt upsampler di BFL: system prompt 'i2i',
    immagine di riferimento prima, poi la richiesta. Decodifica greedy."""
    processor = pipe.tokenizer       # Qwen3VLProcessor
    model = pipe.text_encoder        # Qwen3VLForConditionalGeneration
    user_text = (
        "Reference images follow in order (the first image, the second image, ...).\n"
        f"User request: {request}\n"
        "Output the caption in English."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image", "image": ref_image}, {"type": "text", "text": user_text}]},
    ]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=MAX_CAPTION_TOKENS, do_sample=False)
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# --- Pipeline (prompt upsampler da 9B rimosso: libera ~17.5 GB) ---
blocks = ModularPipeline.from_pretrained(REPO).blocks
blocks.sub_blocks.pop("prompt_upsampler")
pipe = blocks.init_pipeline(REPO)
pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})

for name in ["transformer", "text_encoder"]:
    print(f"Quantizzo {name}")
    module = getattr(pipe, name)
    quantize(module, weights=qint8, exclude=["lm_head"])
    freeze(module)

pipe.to("cuda")

img = fit_to_16(Image.open(IMAGE_PATH).convert("RGB"), SIZE)
w, h = img.size

# --- Caption (opzionale) ---
prompt = REQUEST
caption = None
if USE_CAPTIONER:
    try:
        system_i2i = json.load(open(hf_hub_download(PUP_REPO, "system_prompts.json"), encoding="utf-8"))["i2i"]
        print("Scrivo la caption con il text encoder...")
        caption = write_caption(REQUEST, img, system_i2i)
    except Exception as e:  # prova sperimentale: in caso di errore si usa REQUEST
        print(f"Captioner fallito ({type(e).__name__}: {e}). Uso REQUEST cosi' com'e'.")
    torch.cuda.empty_cache()

    if caption and len(caption) >= 40:
        print(f"\n--- Caption ---\n{caption}\n---------------\n")
        prompt = caption
    elif caption is not None:
        print(f"Caption troppo corta o vuota ({caption!r}). Uso REQUEST cosi' com'e'.")

# --- Generazione ---
print(f"Genero a {w}x{h}, {STEPS} step, seed {SEED}")
torch.cuda.reset_peak_memory_stats()
try:
    result = pipe(
        prompt=prompt,
        image=img,
        height=h,
        width=w,
        num_inference_steps=STEPS,
        generator=torch.Generator().manual_seed(SEED),
        output="images",
    )[0]
except torch.cuda.OutOfMemoryError:
    torch.cuda.empty_cache()
    raise SystemExit("Memoria GPU esaurita: abbassa SIZE e riavvia.")

out_path = next_output_path()
result.save(out_path)
out_path.with_suffix(".txt").write_text(
    f"image: {IMAGE_PATH}\nseed: {SEED}\nsteps: {STEPS}\n\nrequest:\n{REQUEST}\n\nprompt used:\n{prompt}\n",
    encoding="utf-8",
)
print(f"Salvato {out_path}  (picco VRAM {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB)")

torch.cuda.empty_cache()