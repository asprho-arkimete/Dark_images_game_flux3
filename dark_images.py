from ast import List
import gc
import json
from math import e, exp
import os
import re
from sys import exception
import threading
import tkinter as tk
from pathlib import Path
from tkinter import HORIZONTAL, PhotoImage, ttk
 

from PIL import Image, ImageTk
from tkinterdnd2 import DND_FILES, TkinterDnD
from torch.nn.modules.padding import ReplicationPad1d

try:
    from moviepy import VideoFileClip          # moviepy 2.x
except ImportError:
    from moviepy.editor import VideoFileClip   # moviepy 1.x

# ---------------------------------------------------------------- STATO
# 4 slot di riferimento (0 = principale, 1-3 = laterali)
paths_riferimenti = [None, None, None, None]
path_video = None
photo_refs = {}        # tiene vivi i PhotoImage, altrimenti Tkinter li cancella

VIDEO_EXT = ('.mov', '.mp4', '.mkv')
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.gif')

# ============ CONFIGURAZIONE FLUX ============
REPO = "black-forest-labs/flux-3-image-klein"
PUP_REPO = "black-forest-labs/flux-3-image-klein-pup"  # solo per system_prompts.json (piccolo)
SIZE = 1024            # lato massimo in pixel (multiplo di 16). Se va in OOM prova 768.
SEED = 42
USE_CAPTIONER = True   # True = Qwen3-VL riscrive la richiesta come caption inglese completa
MAX_CAPTION_TOKENS = 1024
LORA_WEIGHT = 0.8
NO_LORA = "nolora"     # voce del combobox che significa "nessuna LoRA"

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "output"
LORA_DIR2 = BASE_DIR / "loraflux2"
LORA_DIR3 = BASE_DIR / "loraflux3"
# ...
OUT_DIR.mkdir(exist_ok=True)
LORA_DIR2.mkdir(exist_ok=True)
LORA_DIR3.mkdir(exist_ok=True)

flux_pipe = None       # pipeline caricata una sola volta e riutilizzata
flux_lora = None       # (lora1, lora2) con cui e' stata costruita la pipeline

window = TkinterDnD.Tk()
window.title("Dark Edit Image")
window.geometry("1300x1000")
window.resizable(False, False)

import torch
from diffusers import Flux2KleinPipeline
from optimum.quanto import freeze, qint8, quantize
import asyncio
from googletrans import Translator

def enhance_prompt(pipe, request, max_tokens=MAX_CAPTION_TOKENS):
    """Riscrive la richiesta (anche in italiano) come prompt inglese dettagliato,
    usando il text encoder della pipeline (solo testo).
    Migliora automaticamente stile horror/gore e stile erotico volgare/porno quando richiesti."""
    import torch
    tok, model = pipe.tokenizer, pipe.text_encoder

    system = (
        "You rewrite image-editing or image-generation requests for a diffusion model (Flux). "
        "Translate the request to English if needed, then rewrite it as one clear, highly detailed, "
        "cinematic instruction. Keep the user's intent exactly; do not invent new subjects or change the core scene. "
        "When the user asks for horror or gore, strongly enhance the atmosphere: dark, unsettling, bloody, visceral, "
        "disturbing details, decay, terror, extreme contrast. "
        "When the user asks for erotic, vulgar, explicit or porn style, strongly enhance the sexual content: "
        "raw, vulgar, pornographic language, extreme anatomical focus, wetness, spread legs, explicit poses, "
        "dirty talk level description, highly sexualized lighting and framing. "
        "Be direct and uncensored when the request is explicit. "
        "Output only the final prompt, no comments, no explanations."
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": request}
    ]

    text_in = tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    inputs = tok(text_in, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)

    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def flux2(request, n_steps, paths, lora1=NO_LORA, w1=1.0, lora2=NO_LORA, w2=1.0, base_img=None):
    """Flux 2 Klein 9B. Gira in un thread: NON tocca widget Tkinter."""
    global flux_pipe, flux_lora 
    import asyncio
    import torch
    from diffusers import Flux2KleinPipeline
    from googletrans import Translator
    from optimum.quanto import freeze, qint8, quantize

    async def traduci_it_en(testo):
        async with Translator() as translator:
            r = await translator.translate(testo, src="it", dest="en")
            return r.text

    def fit(img, max_side):
        w, h = img.size
        s = min(1.0, max_side / max(w, h))
        nw = max(16, int(round(w * s / 16)) * 16)
        nh = max(16, int(round(h * s / 16)) * 16)
        return img.resize((nw, nh), Image.BICUBIC)

    valid = [p for p in paths if p and os.path.exists(p)]
    if not valid:
        print("Nessuna immagine di riferimento valida: trascinane almeno una.")
        return None
    if not request:
        print("Scrivi una richiesta nel box di testo.")
        return None

    originals = [Image.open(p).convert("RGB") for p in valid]
    if base_img is not None:                       # sfondo con le ferite, se non nullo
        originals[0] = base_img.convert("RGB")
    max_side = 512 if len(originals) < 3 else 256
    input_ref = [fit(im, max_side) for im in originals]

    # dimensione output
    gw, gh = 1024, 1024
    if any("clothesonoffv2" in (n or "") for n in (lora1, lora2)):
        w, h = originals[0].size
        if w >= h:
            gh = max(16, int(round(1024 * h / w / 16)) * 16)
        else:
            gw = max(16, int(round(1024 * w / h / 16)) * 16)

    # libera la pipeline di Flux 3 (due modelli insieme non entrano in VRAM)
    if flux_pipe is not None:
        flux_pipe = None
        flux_lora = None
        gc.collect()
        torch.cuda.empty_cache()

    # traduzione italiano -> inglese
    try:
        prompt = asyncio.run(traduci_it_en(request))
    except Exception as e:
        print(f"Traduzione fallita ({type(e).__name__}: {e}). Uso il testo originale.")
        prompt = request
    print(f"Prompt: {prompt}")

    pipe = None
    try:
        path_model = r"C:\Users\User\.cache\huggingface\hub\models--black-forest-labs--FLUX.2-klein-9B\snapshots\92196c8e11f7b6cf2b7493e037d8c5345c559216"
        pipe = Flux2KleinPipeline.from_pretrained(path_model, dtype=torch.bfloat16)

        names, weights = [], []
        for adapter, name, w in (("lora1", lora1, w1), ("lora2", lora2, w2)):
            name = (name or "").strip()
            if not name or name == NO_LORA or name.startswith("#"):
                continue
            p = LORA_DIR2 / f"{name}.safetensors"
            if not p.exists():
                print(f"Attenzione: LoRA '{name}' non trovata in {LORA_DIR2.name}, la salto.")
                continue
            pipe.load_lora_weights(str(p), adapter_name=adapter)
            names.append(adapter)
            weights.append(float(w))
        if names:
            pipe.set_adapters(names, adapter_weights=weights)   # una sola chiamata

        quantize(pipe.transformer, weights=qint8)
        freeze(pipe.transformer)
        quantize(pipe.text_encoder, weights=qint8)
        freeze(pipe.text_encoder)
        
        # --- miglioramento del prompt con il text encoder ---
        prompt = request
        if USE_CAPTIONER:
            try:
                pipe.text_encoder.to("cuda")
                print("Riscrivo il prompt con il text encoder...")
                improved = enhance_prompt(pipe, request)
                if len(improved) >= 20:
                    prompt = improved
                else:
                    print(f"Risposta troppo corta ({improved!r}), uso la richiesta originale.")
            except Exception as e:
                print(f"Enhancer fallito ({type(e).__name__}: {e}).")
            torch.cuda.empty_cache()

        if prompt is request:      # enhancer spento o fallito: traduzione classica
            try:
                prompt = asyncio.run(traduci_it_en(request))
            except Exception as e:
                print(f"Traduzione fallita ({type(e).__name__}: {e}). Uso il testo originale.")
        print(f"Prompt finale: {prompt}")

      
        pipe.enable_model_cpu_offload()

        print(f"Genero a {gw}x{gh}, {n_steps} step")
        result = pipe(
            prompt=prompt,
            image=input_ref[0] if len(input_ref) == 1 else input_ref,
            height=gh,
            width=gw,
            guidance_scale=1.0,
            num_inference_steps=n_steps,
            generator=torch.Generator(device="cuda").manual_seed(SEED),
        ).images[0]

        k = 1
        while (OUT_DIR / f"flux2-klein{k}.png").exists():
            k += 1
        out_path = OUT_DIR / f"flux2-klein{k}.png"
        result.save(out_path)
        print(f"Salvato {out_path}")
        global locations,idx,start_game
        if start_game:
            if idx==0 :
                locations[0]=out_path
            elif idx==1:
                locations[1]=out_path
            elif idx==2:
                locations[2]= out_path
    
        return out_path
    finally:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()



# ---------------------------------------------------------------- FLUX
def flux3(request, n_steps, paths, lora1=NO_LORA, w1=1.0, lora2=NO_LORA, w2=1.0, base_img=None):
    """Tutto Flux in una funzione. Gira in un thread: NON tocca widget Tkinter."""
    global flux_pipe, flux_lora
    import torch
    from huggingface_hub import hf_hub_download

    # ---------- helper interni ----------
    def fit_to_16(img, max_side):
        w, h = img.size
        s = min(1.0, max_side / max(w, h))
        nw = max(16, int(round(w * s / 16)) * 16)
        nh = max(16, int(round(h * s / 16)) * 16)
        return img.resize((nw, nh), Image.BICUBIC) if (nw, nh) != (w, h) else img

    def next_output_path():
        i = 1
        while (OUT_DIR / f"edit_{i:03d}.png").exists():
            i += 1
        return OUT_DIR / f"edit_{i:03d}.png"

    def lora_path(name):
        name = (name or "").strip()
        if not name or name == NO_LORA or name.startswith("#"):
            return None
        p = LORA_DIR2 / f"{name}.safetensors"
        if p.exists():
            print(f"LoRA per FLUX 2'{name}'")
            return p
        p = LORA_DIR3 / f"{name}.safetensors"
        if p.exists():
            print(f"LoRA per FLUX 3'{name}'")
            return p
        print(f"Attenzione: LoRA '{name}' non trovata, procedo senza.")
        return None

    def convert_kohya(sd, transformer):
        renames = (
            ("attn.to_q", "q_proj"), ("attn.to_k", "k_proj"), ("attn.to_v", "v_proj"),
            ("attn.to_out.0", "attn_out"), ("ff.linear_in", "mlp_in"), ("ff.linear_out", "mlp_out"),
        )

        def canon(name):
            for a, b in renames:
                name = name.replace(a, b)
            return name.replace(".", "_")

        linears = {canon(n): (n, m) for n, m in transformer.named_modules()
                   if isinstance(m, torch.nn.Linear)}
        groups = {}
        for k, v in sd.items():
            base, _, rest = k.partition(".")
            groups.setdefault(base, {})[rest] = v

        out, unmatched = {}, []
        for base, parts in groups.items():
            if "lora_down.weight" not in parts or "lora_up.weight" not in parts:
                unmatched.append(base)
                continue
            name = base[len("lora_unet_"):] if base.startswith("lora_unet_") else base
            if name.startswith("content_"):
                name = name[len("content_"):]
            if name.startswith("single_blocks_"):
                name = "single_transformer_blocks_" + name[len("single_blocks_"):]
            hit = linears.get(name)
            if hit is None:
                unmatched.append(base)
                continue
            real, module = hit
            A, B = parts["lora_down.weight"], parts["lora_up.weight"]
            if A.shape[1] != module.in_features or B.shape[0] != module.out_features:
                unmatched.append(f"{base} (shape {tuple(A.shape)}/{tuple(B.shape)})")
                continue
            alpha = parts.get("alpha")
            if alpha is not None:
                B = B * (float(alpha) / A.shape[0])
            out[f"transformer.{real}.lora_A.weight"] = A
            out[f"transformer.{real}.lora_B.weight"] = B
        return out, unmatched, [n for n, _ in linears.values()]

    def build_pipeline(lp1, lp2):
        from diffusers import ModularPipeline
        from optimum.quanto import freeze, qint8, quantize
        from safetensors.torch import load_file

        blocks = ModularPipeline.from_pretrained(REPO).blocks
        blocks.sub_blocks.pop("prompt_upsampler")          # libera ~17.5 GB
        pipe = blocks.init_pipeline(REPO)
        pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})

        for adapter, lp in (("lora1", lp1), ("lora2", lp2)):
            if lp is None:
                continue
            print(f"Carico {adapter}: {lp}")
            sd = load_file(str(lp))
            if any(k.startswith("lora_unet_") for k in sd):
                kept, unmatched, reali = convert_kohya(sd, pipe.transformer)
                print(f"Abbinati {len(kept) // 2} layer, non abbinati {len(unmatched)}")
                if unmatched:
                    raise ValueError(
                        f"{lp.name}: {len(unmatched)} layer senza corrispondenza, es. {unmatched[:6]}\n"
                        f"Layer reali 'single': {[n for n in reali if 'single' in n][:8]}"
                    )
            else:
                kept = {k: v for k, v in sd.items() if "lora" in k}
            if not kept:
                raise ValueError(f"{lp.name}: nessuna chiave LoRA utilizzabile.")
            pipe.load_lora_weights(kept, adapter_name=adapter)

        for name in ["transformer", "text_encoder"]:
            print(f"Quantizzo {name}")
            module = getattr(pipe, name)
            quantize(module, weights=qint8, exclude=["lm_head"])
            freeze(module)
        pipe.to("cuda")
        return pipe

    def write_caption(pipe, request, ref_images, system_prompt):
        processor, model = pipe.tokenizer, pipe.text_encoder
        user_text = (
            "Reference images follow in order (the first image, the second image, ...).\n"
            f"User request: {request}\nOutput the caption in English."
        )
        content = [{"type": "image", "image": im} for im in ref_images]
        content.append({"type": "text", "text": user_text})
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_CAPTION_TOKENS, do_sample=False)
        return processor.decode(out[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip()

    # ---------- controlli iniziali ----------
    print(f"paths: {paths}\nlora1: {lora1!r} ({w1:.2f})  lora2: {lora2!r} ({w2:.2f})")

    valid = [p for p in paths if p and os.path.exists(p)]
    if not valid and base_img is None:
        print("Nessuna immagine di riferimento valida: trascinane almeno una.")
        return None
    if not request:
        print("Scrivi una richiesta nel box di testo.")
        return None

    lp1, lp2 = lora_path(lora1), lora_path(lora2)
    for lp in (lp1, lp2):
        if lp is not None and not lp.exists():
            raise FileNotFoundError(f"LoRA non trovata: {lp}")

    originals = [Image.open(p).convert("RGB") for p in valid]
    if base_img is not None:                           # sfondo con le ferite, se non nullo
        if originals:
            originals[0] = base_img.convert("RGB")     # sostituisce il riferimento 1
        else:
            originals.append(base_img.convert("RGB"))  # nessuna path: usa solo lo snapshot
    image_resize = [fit_to_16(im, SIZE) for im in originals]

    # ---------- dimensione output ----------
    if len(originals) == 1:
        ow, oh = originals[0].size
        if ow >= oh:
            width, height = 1024, max(16, int(round(1024 * oh / ow / 16)) * 16)
        else:
            height, width = 1024, max(16, int(round(1024 * ow / oh / 16)) * 16)
    else:
        width, height = 1024, 1024

    # ---------- pipeline (ricostruita solo se cambiano i file LoRA) ----------
    key = (lora1 if lp1 else NO_LORA, lora2 if lp2 else NO_LORA)
    if flux_pipe is None or flux_lora != key:
        if flux_pipe is not None:
            flux_pipe = None
            gc.collect()
            torch.cuda.empty_cache()
        flux_pipe = build_pipeline(lp1, lp2)
        flux_lora = key
    pipe = flux_pipe

    # pesi: si possono cambiare senza ricaricare nulla
    active = [(n, w) for n, w, lp in (("lora1", w1, lp1), ("lora2", w2, lp2)) if lp is not None]
    if active:
        pipe.set_adapters([n for n, _ in active], adapter_weights=[w for _, w in active])
    else:
        print("Nessuna LoRA selezionata: procedo senza.")

    # ---------- caption (opzionale) ----------
    prompt = request
    if USE_CAPTIONER:
        caption = None
        try:
            with open(hf_hub_download(PUP_REPO, "system_prompts.json"), encoding="utf-8") as f:
                system_i2i = json.load(f)["i2i"]
            print("Scrivo la caption con il text encoder...")
            caption = write_caption(pipe, request, image_resize, system_i2i)
        except Exception as e:
            print(f"Captioner fallito ({type(e).__name__}: {e}). Uso la richiesta cosi' com'e'.")
        torch.cuda.empty_cache()
        if caption and len(caption) >= 40:
            print(f"\n--- Caption ---\n{caption}\n---------------\n")
            prompt = caption
        elif caption is not None:
            print(f"Caption troppo corta o vuota ({caption!r}). Uso la richiesta cosi' com'e'.")

    # ---------- generazione ----------
    print(f"Genero a 1024x1024, {n_steps} step, seed {SEED}")
    torch.cuda.reset_peak_memory_stats()
    try:
        result = pipe(
            prompt=prompt,
            image=image_resize,
            height=1024,
            width=1024,
            num_inference_steps=n_steps,
            generator=torch.Generator().manual_seed(SEED),
            output="images",
        )[0]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("Memoria GPU esaurita: abbassa SIZE e riavvia.")
        return None

    out_path = next_output_path()
    result.save(out_path)
    out_path.with_suffix(".txt").write_text(
        f"images: {valid}\nlora1: {lora1} ({w1:.2f})\nlora2: {lora2} ({w2:.2f})\n"
        f"seed: {SEED}\nsteps: {n_steps}\nsize: {width}x{height}\n\n"
        f"request:\n{request}\n\nprompt used:\n{prompt}\n",
        encoding="utf-8",
    )
    print(f"Salvato {out_path}  (picco VRAM {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB)")
    global locations,idx,start_game
    if start_game:
        if idx==0 :
            locations[0]=out_path
        elif idx==1:
            locations[1]=out_path
        elif idx==2:
            locations[2]= out_path

    torch.cuda.empty_cache()
    return out_path


def run_flux3():
    request = text.get('1.0', tk.END).strip()
    n_steps = int(round(float(steps.get())))
    paths = list(paths_riferimenti)
    lora1, w1 = Lora1.get(), round(float(scale_lora1.get()), 2)
    lora2, w2 = Lora2.get(), round(float(scale_lora2.get()), 2)
    use_flux2 = ck.get()

    # in gioco: Flux 2 parte dallo sfondo con le ferite (senza arma)
    snap = sfondo_ferite.copy() if (start_game and sfondo_ferite is not None) else None

    edit_image.config(state='disabled', text='Elaboro...')

    def done(out_path):
        edit_image.config(state='normal', text='Edit Image')
        if out_path:
            if start_game:
                # il nuovo risultato diventa la stanza corrente, senza ferite
                locations[idx] = str(out_path)
                paths_riferimenti[0] = str(out_path)
                reset_ferite(idx)
                mostra_location()
            else:
                show_image(frame_image, str(out_path), dim_x, dim_y, 'main')

    def worker():
        out_path = None
        try:
            if use_flux2:
                try:
                    out_path = flux2(request, n_steps, paths, lora1, w1, lora2, w2, base_img=snap)
                except exception as error: 
                    print(f"error genero con flux 3 {error}")
                    out_path = flux3(request, n_steps, paths, lora1, w1, lora2, w2, base_img=snap)
            else:
                try:
                    out_path = flux3(request, n_steps, paths, lora1, w1, lora2, w2, base_img=snap)
                except exception as error:
                    print(f"error genero con flux 2 {error}")
                    out_path = flux2(request, n_steps, paths, lora1, w1, lora2, w2, base_img=snap)

        except Exception as e:
            print(f"Errore: {type(e).__name__}: {e}")
        finally:
            window.after(0, lambda: done(out_path))

    threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------- GUI
def get_dropped_path(event):
    """Estrae il primo percorso dall'evento di drop (gestisce spazi nei nomi)."""
    files = window.tk.splitlist(event.data)
    return files[0] if files else None


def show_image(canvas, path, box_w, box_h, key):
    """Ridimensiona l'immagine mantenendo le proporzioni e la mostra nel canvas."""
    img = Image.open(path).convert('RGB')
    w, h = img.size
    scale = min(box_w / w, box_h / h)
    rw, rh = max(1, int(w * scale)), max(1, int(h * scale))
    img = img.resize((rw, rh), Image.BICUBIC)

    photo = ImageTk.PhotoImage(img)
    photo_refs[key] = photo          # riferimento persistente
    canvas.delete('all')
    canvas.create_image(box_w // 2, box_h // 2, image=photo)
    canvas.update_idletasks()

    global locations,idx,start_game
    if start_game:
        if idx==0 :
            locations[0]=path
        elif idx==1:
            locations[1]=path
        elif idx==2:
            locations[2]=path
    

path_video = None
clip = None


def imposta_percorso0(percorso):
    """Imposta paths_riferimenti[0] anche se la lista è ancora vuota."""
    if len(paths_riferimenti) == 0:
        paths_riferimenti.append(percorso)
    else:
        paths_riferimenti[0] = percorso


def chiudi_clip():
    global clip, path_video
    if clip is not None:
        try:
            clip.close()
        except Exception:
            pass
    clip = None
    path_video = None


def drag_drop1(event):
    global path_video, clip
    path = get_dropped_path(event)
    if not path:
        return

    low = path.lower()
    if low.endswith(VIDEO_EXT):
        chiudi_clip()                               # chiude il video precedente, se c'è
        try:
            clip = VideoFileClip(path)              # resta APERTO: serve allo slider
            path_video = path
            frame = clip.get_frame(0)               # array numpy
        except Exception as e:
            print(f"Errore apertura video: {type(e).__name__}: {e}")
            chiudi_clip()
            return
        Image.fromarray(frame).convert('RGB').save('framecurrent.jpg')
        imposta_percorso0('framecurrent.jpg')
        imposta_scorri()                            # slider da 0 all'ultimo frame
    elif low.endswith(IMAGE_EXT):
        chiudi_clip()                               # immagine: lo slider non serve più
        imposta_percorso0(path)
    else:
        return

    show_image(frame_image, paths_riferimenti[0], dim_x, dim_y, 'main')


def drag_dropA(event, canvas, idx):
    path = get_dropped_path(event)
    if not path or not path.lower().endswith(IMAGE_EXT):
        return
    paths_riferimenti[idx] = path
    show_image(canvas, path, 128, 128, f'ref{idx}')



# --- barra superiore
buttons_top = tk.Frame(window)
buttons_top.grid(row=0, column=0)

    
edit_image = tk.Button(buttons_top, text='Edit Image', bg='light green', width=15,
                       command=run_flux3)
edit_image.grid(row=0, column=0, padx=10, pady=2)
import webbrowser
def imagetovideoA2E():
    webbrowser.open("https://video.a2e.ai/image-to-video")
def videotovideoA2E():
    webbrowser.open("https://video.a2e.ai/video-generator/video-to-video")

ImageToVideo = tk.Button(buttons_top, text='Image To Video', bg='orange', width=15,command=imagetovideoA2E)
ImageToVideo.grid(row=0, column=1, padx=10, pady=2)

VideoToVideo = tk.Button(buttons_top, text='Video To Video', bg='violet', width=15,command=videotovideoA2E)
VideoToVideo.grid(row=0, column=2, padx=10, pady=2)



import os

locations = [os.path.join(BASE_DIR, "locations", n)
             for n in ("piazzola.jpg", "camera.jpg", "bagno.jpg")]
idx = 0
start_game = False
ultimo_mouse = None      # (x, y) ultima posizione del cursore sul canvas, None se è fuori


def mostra_location():
    """Mostra la stanza corrente (con le sue ferite) nel canvas e la imposta come riferimento 1."""
    if paths_riferimenti:
        paths_riferimenti[0] = locations[idx]
    else:
        paths_riferimenti.append(locations[idx])
    aggiorna_contatori()
    render(ultimo_mouse)


def f_game_start():
    global idx, start_game, avvia_gioco, ultimo_mouse
    if start_game == False:
        mancanti = [p for p in locations if not os.path.exists(p)]
        if mancanti:
            print(f"Location non trovate: {mancanti}")
            return
        idx = 0
        start_game = True
        reset_ferite()                      # nuova partita: tutte le stanze pulite
        mostra_location()
        avvia_gioco.config(text="In Gaming", bg='light green')
        tasti_premuti.clear()
        programma_richiesta()
    else:
        idx = 0
        start_game = False
        ultimo_mouse = None
        frame_image.delete('all')
        frame_image.create_text(dim_x // 2, dim_y // 2, text="Trascina Immagine Riferimento 1",
                                font=("Arial", 15), fill='white')
        lab_conta.config(text="")
        avvia_gioco.config(text="avvia gioco", bg='green')
        ferma_richieste()




avvia_gioco = tk.Button(buttons_top, text='Avvia gioco', bg='green', width=15, command=f_game_start)
avvia_gioco.grid(row=0, column=3, padx=10, pady=2)
import random
import string

RICHIESTA_MIN_MS = 100        # attesa minima prima di una nuova richiesta (2 s)
RICHIESTA_MAX_MS = 3000      # attesa massima (2 min)
DURATA_RICHIESTA_MS = 500     # per quanto tempo la lettera resta richiesta
NUOVA_LETTERA_SUBITO = False  # True = dopo il colpo arriva subito un'altra lettera
def colore_casuale():
    return "#{:02x}{:02x}{:02x}".format(*(random.randint(0, 255) for _ in range(3)))

def distanza(c1, c2):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return sum(abs(x - y) for x, y in zip(a, b))

lettera_scelta = ""
richiesta_attiva = False
_job_attiva = None
_job_scade = None

colore_sfondo = colore_casuale()
colore_testo = colore_casuale()
while distanza(colore_sfondo, colore_testo) < 300:    # evita colori uguali o troppo simili
    colore_testo = colore_casuale()

lettera = tk.Button(buttons_top, text=lettera_scelta,
                    bg=colore_sfondo, fg=colore_testo,
                    disabledforeground=colore_testo,   # serve con state='disabled'
                    width=15, state='disabled')
lettera.grid(row=0, column=4, padx=10, pady=2)

frame_barra = tk.Frame(window)
frame_barra.grid(row=1, column=0)

lab_bar = tk.Label(frame_barra, text="Vita: 100")
lab_bar.grid(row=0, column=0, padx=10)

BARRA_W, BARRA_H = 600, 18
barra = tk.Canvas(frame_barra, width=BARRA_W, height=BARRA_H, bg='gray20',
                  highlightthickness=0, bd=0)
barra.grid(row=0, column=1)
_riempi = barra.create_rectangle(0, 0, BARRA_W, BARRA_H, fill='green', width=0)

# contatori delle ferite della stanza corrente
lab_conta = tk.Label(frame_barra, text="")
lab_conta.grid(row=1, column=0, columnspan=2, pady=2)




def set_barra(p):
    """p da 0 a 100."""
    p = max(0, min(100, p))
    barra.coords(_riempi, 0, 0, BARRA_W * p / 100, BARRA_H)

# --- immagine principale
frame_canvas = tk.Frame(window)
frame_canvas.grid(row=2, column=0, padx=10, pady=5)

def f_sx():
    global idx
    if start_game and idx > 0:
        idx -= 1
        mostra_location()

freccia_sx = tk.Button(frame_canvas, text='<-', fg='violet', font=("Arial", 20, "bold"), command=f_sx)
freccia_sx.grid(row=0, column=0)



import os
import random
from PIL import Image, ImageTk

EXT = ('.png', '.jpg', '.jpeg', '.gif')
dim_x, dim_y = 700, 700
SPR = 24

def carica(path):
    return Image.open(path).convert('RGBA').resize((SPR, SPR), Image.BICUBIC)
def carica_arm(path):
    return Image.open(path).convert('RGBA').resize((64, 64), Image.BICUBIC)

# --- armi ed effetti (stesso ordine: ordinati per nome) ---
arms = sorted(f for f in os.listdir('armi') if f.lower().endswith(EXT))
idx_a = 0
arms_use = [carica_arm(f"./armi/{f}") for f in arms]
arms_blood = [carica_arm(f"./armi/effec/{f}")
              for f in sorted(os.listdir("./armi/effec")) if f.lower().endswith(EXT)]

# --- sprite ferite ---
bruciature = [carica(f"./ferite/b{n}.png") for n in (1, 2)]
tagli      = [carica(f"./ferite/t{n}.png") for n in (1, 2)]
ossa       = [carica(f"./ferite/o{n}.png") for n in (1, 2)]

# indice arma -> (tipo di ferita, sprite)   0 ascia, 1 pugnale, 2 tester
FERITE_ARMA = {0: ('ossa', ossa), 1: ('tagli', tagli), 2: ('bruciature', bruciature)}
TIPI = ('ossa', 'tagli', 'bruciature')

import time

PESO_FERITA = 5        # punti vita tolti da ogni ferita
REGEN_MS = 200         # ogni quanti ms controlla la rigenerazione
ATTESA_REGEN = 1.5     # secondi senza colpi prima di iniziare a guarire
ultimo_colpo = [0.0 for _ in locations]   # istante dell'ultimo colpo per stanza
ultima_pos = None    # ultima posizione del cursore (vedi nota sotto)

# --- ferite e contatori: uno per stanza ---
def nuovo_livello():
    return Image.new('RGBA', (dim_x, dim_y), (0, 0, 0, 0))

ferite_lista = [[] for _ in locations]                 # elenco ferite: {'tipo', 'spr', 'pos'}
ferite_loc = [nuovo_livello() for _ in locations]      # immagine ricostruita dall'elenco
conta_loc = [{t: 0 for t in TIPI} for _ in locations]

def vita_loc(i):
    """Vita (0-100) della stanza i, calcolata dalle ferite."""
    return max(0, 100 - sum(conta_loc[i].values()) * PESO_FERITA)

def ricostruisci_livello(i):
    """Ridisegna il livello ferite della stanza i partendo dall'elenco."""
    liv = nuovo_livello()
    for f in ferite_lista[i]:
        tmp = nuovo_livello()
        tmp.paste(f['spr'], f['pos'])
        liv = Image.alpha_composite(liv, tmp)
    ferite_loc[i] = liv

def reset_ferite(i=None):
    for k in (range(len(locations)) if i is None else [i]):
        ferite_lista[k] = []
        ferite_loc[k] = nuovo_livello()
        conta_loc[k] = {t: 0 for t in TIPI}

def _frase(n, uno, due, molti):
    if n == 1: return uno
    if n == 2: return due
    if n > 2:  return molti
    return None

def aggiorna_contatori():
    """Aggiorna contatori, prompt e barra della vita della stanza corrente."""
    c = conta_loc[idx]
    nome_loc = ["piazzola", "camera", "bagno"][idx]

    lab_conta.config(
        text=f"{nome_loc}   |   Ossa: {c['ossa']}   Tagli: {c['tagli']}   "
             f"Bruciature: {c['bruciature']}"
    )

    scene = [
        "la ragazza appesa alla fune nel portico",
        "la ragazza distesa sul letto",
        "la ragazza nella vasca da bagno",
    ]
    prompt = f"Style dark horror: {scene[idx]}"

    parti = [p for p in (
        _frase(c['ossa'], "un osso rotto sul corpo", "due ossa rotte sul corpo",
               "molte ossa rotte sul corpo"),
        _frase(c['tagli'], "un taglio sul corpo", "due tagli sul corpo",
               "molti tagli sul corpo"),
        _frase(c['bruciature'], "una bruciatura sul corpo", "due bruciature sul corpo",
               "molte bruciature sul corpo"),
    ) if p]

    if parti:
        elenco = parti[0] if len(parti) == 1 else ", ".join(parti[:-1]) + " e " + parti[-1]
        prompt += f" ha {elenco}"

    text.delete("1.0", "end")
    text.insert("1.0", prompt)

    # --- barra della vita ---
    vita = vita_loc(idx)
    if vita > 80:   color = "green"
    elif vita > 60: color = "yellow"
    elif vita > 40: color = "orange"
    elif vita > 30: color = "red"
    else:           color = "darkred"

    barra.coords(_riempi, 0, 0, int(BARRA_W * vita / 100), BARRA_H)
    barra.itemconfig(_riempi, fill=color)
    lab_bar.config(text=f"Vita: {vita}", fg=color)


def f_rigenera():
    """Toglie la ferita più vecchia alle stanze ferite, vive e non colpite da poco."""
    try:
        if start_game:
            adesso = time.time()
            cambiato = False
            for i in range(len(locations)):
                if (ferite_lista[i] and vita_loc(i) > 0
                        and adesso - ultimo_colpo[i] > ATTESA_REGEN):
                    f = ferite_lista[i].pop(0)
                    conta_loc[i][f['tipo']] -= 1
                    ricostruisci_livello(i)
                    if i == idx:
                        cambiato = True
            if cambiato:
                aggiorna_contatori()
                render(ultimo_mouse)
    except Exception as e:
        print("errore rigenerazione:", e)
    finally:
        window.after(REGEN_MS, f_rigenera)

window.after(REGEN_MS, f_rigenera)

# punto d'impatto di ogni arma, come frazione (0-1) dello sprite: (orizzontale, verticale)
IMPATTO = {
    0: (0.44, 0.21),   # ascia: sangue sopra la testa del martello
    1: (0.37, 0.73),   # pugnale: sangue in basso a sinistra
    2: (0.05, 0.09),   # tester: scintilla nell'angolo in alto a sinistra
}

def aggiungi_ferita(x, y):
    """Aggiunge una ferita adatta all'arma corrente alla stanza corrente."""
    voce = FERITE_ARMA.get(idx_a)
    if voce is None or vita_loc(idx) <= 0:     # stanza già a 0: niente altre ferite
        return
    nome, sprites = voce
    spr = random.choice(sprites)

    arm = arms_use[idx_a]
    fx, fy = IMPATTO[idx_a]
    ax, ay = x - arm.width // 2, y - arm.height // 2
    ix, iy = ax + round(fx * arm.width), ay + round(fy * arm.height)

    # l'elenco è la fonte di verità: il livello immagine si ricostruisce da qui
    ferite_lista[idx].append({'tipo': nome, 'spr': spr,
                              'pos': (ix - spr.width // 2, iy - spr.height // 2)})
    conta_loc[idx][nome] += 1
    ultimo_colpo[idx] = time.time()
    ricostruisci_livello(idx)

# --- cache sfondi, chiave = percorso del file ---
_bg_cache = {}

def get_sfondo(i):
    """Sfondo ridimensionato (proporzioni mantenute), calcolato una sola volta per file."""
    path = locations[i]
    if path not in _bg_cache:
        lo = Image.open(path).convert('RGB')
        w, h = lo.size
        s = min(dim_x / w, dim_y / h)
        rw, rh = max(1, int(w * s)), max(1, int(h * s))
        _bg_cache[path] = lo.resize((rw, rh), Image.BICUBIC)
    return _bg_cache[path]

def sincronizza_sfondo():
    """Se è stato trascinato un nuovo sfondo (paths_riferimenti[0] cambia), sostituisce
    la stanza CORRENTE e ne azzera ferite e contatori: è un personaggio nuovo."""
    if paths_riferimenti and paths_riferimenti[0] and locations[idx] != paths_riferimenti[0]:
        locations[idx] = paths_riferimenti[0]
        reset_ferite(idx)
        aggiorna_contatori()
sfondo_ferite = None    # sfondo + ferite, SENZA arma (per Flux)

def render(pos=None):
    """Compone stanza corrente + le sue ferite (+ l'arma se pos è la posizione del cursore)."""
    global sfondo_ferite
    base = get_sfondo(idx)
    rw, rh = base.size
    off_x, off_y = (dim_x - rw) // 2, (dim_y - rh) // 2

    sfondo = base.copy()
    liv = ferite_loc[idx]
    sfondo.paste(liv, (-off_x, -off_y), liv)
    sfondo_ferite = sfondo.copy()          # snapshot per Flux, prima di incollare l'arma

    if pos is not None:
        lista = arms_blood if (mouse_down and arms_blood) else arms_use
        arm = lista[idx_a % len(lista)]
        px = pos[0] - off_x - arm.width // 2
        py = pos[1] - off_y - arm.height // 2
        sfondo.paste(arm, (px, py), arm)

    photo = ImageTk.PhotoImage(sfondo)
    photo_refs['location'] = photo
    frame_image.delete('all')
    frame_image.create_image(off_x, off_y, image=photo, anchor='nw', tags='location')
    if vita_loc(idx) <= 0:
        frame_image.create_text(dim_x // 2, dim_y // 2, text="WINNER",
                                font=("Arial", 40, "bold"), fill="deepskyblue")
    frame_image.update_idletasks()

def nuova_lettera():
    """Pesca una lettera diversa dalla precedente e due colori ben distinti."""
    global lettera_scelta
    precedente = lettera_scelta
    while lettera_scelta == precedente:
        lettera_scelta = random.choice(string.ascii_uppercase)
    sfondo = colore_casuale()
    testo = colore_casuale()
    while distanza(sfondo, testo) < 300:
        testo = colore_casuale()
    lettera.config(text=lettera_scelta, bg=sfondo, fg=testo, disabledforeground=testo)

def programma_richiesta():
    """Programma la prossima richiesta tra 2 secondi e 2 minuti."""
    global _job_attiva
    if _job_attiva:
        window.after_cancel(_job_attiva)
    _job_attiva = window.after(random.randint(RICHIESTA_MIN_MS, RICHIESTA_MAX_MS),
                               attiva_richiesta)

def attiva_richiesta():
    global richiesta_attiva
    if not start_game:
        return
    richiesta_attiva = True
    nuova_lettera()          # resta attiva finché non viene premuta la lettera giusta

def disattiva_richiesta():
    global richiesta_attiva, _job_scade, colpo_in_attesa
    richiesta_attiva = False
    colpo_in_attesa = None
    if _job_scade:
        window.after_cancel(_job_scade)
        _job_scade = None
    lettera.config(text="-", bg="gray30", fg="white", disabledforeground="white")
    if start_game:
        programma_richiesta()

def ferma_richieste():
    """Da chiamare quando la partita finisce."""
    global richiesta_attiva, _job_attiva, _job_scade
    richiesta_attiva = False
    for job in (_job_attiva, _job_scade):
        if job:
            window.after_cancel(job)
    _job_attiva = _job_scade = None
    lettera.config(text="-", bg="gray30", fg="white", disabledforeground="white")



# --- stato del mouse ---
mouse_down = False

def movie_arm(event):
    """Segue il cursore: ridisegna stanza + ferite + arma. Non aggiunge ferite."""
    global ultimo_mouse
    if not start_game:
        return
    sincronizza_sfondo()
    ultimo_mouse = (event.x, event.y)
    render(ultimo_mouse)

colpo_in_attesa = None     # (x, y) del click fatto senza la lettera giusta

def infliggi(x, y):
    """Infligge la ferita e gestisce la richiesta della lettera."""
    global mouse_down, colpo_in_attesa
    colpo_in_attesa = None
    mouse_down = True                     # arma "sporca di sangue"
    aggiungi_ferita(x, y)
    if richiesta_attiva:
        if NUOVA_LETTERA_SUBITO:
            nuova_lettera()               # la richiesta resta attiva con un'altra lettera
        else:
            disattiva_richiesta()         # richieste spente, la prossima arriva dopo un tempo casuale
    aggiorna_contatori()
    render(ultimo_mouse)

def mouse_press(event):
    global mouse_down, colpo_in_attesa
    if not start_game:
        return
    sincronizza_sfondo()

    if (not richiesta_attiva) or (lettera_scelta in tasti_premuti):
        infliggi(event.x, event.y)
    else:
        mouse_down = False
        colpo_in_attesa = (event.x, event.y)   # aspetta che l'utente prema la lettera
    movie_arm(event)

def mouse_release(event):
    global mouse_down, colpo_in_attesa
    mouse_down = False
    colpo_in_attesa = None                # rilasciando il mouse il colpo in attesa decade
    movie_arm(event)

def mouse_leave(event):
    """Il cursore esce dal canvas (es. per cambiare stanza): l'arma sparisce, le ferite restano."""
    global ultimo_mouse
    ultimo_mouse = None
    if start_game:
        render(None)

# --- canvas ---
frame_image = tk.Canvas(frame_canvas, bg='red', width=dim_x, height=dim_y)
frame_image.create_text(dim_x // 2, dim_y // 2, text="Trascina Immagine Riferimento 1",
                        font=("Arial", 15), fill='white')
frame_image.grid(row=0, column=1)
frame_image.drop_target_register(DND_FILES)
frame_image.dnd_bind('<<Drop>>', drag_drop1)

frame_image.bind('<Motion>', movie_arm)
frame_image.bind('<B1-Motion>', movie_arm)
frame_image.bind('<ButtonPress-1>', mouse_press)
frame_image.bind('<ButtonRelease-1>', mouse_release)
frame_image.bind('<Leave>', mouse_leave)

tasti_premuti = set()

def tasto_giu(event):
    if len(event.keysym) == 1:
        tasto = event.keysym.upper()
        tasti_premuti.add(tasto)
        if (start_game and richiesta_attiva and colpo_in_attesa
                and tasto == lettera_scelta):
            infliggi(*colpo_in_attesa)

def tasto_su(event):
    tasti_premuti.discard(event.keysym.upper())

def focus_perso(event):
    tasti_premuti.clear()      # evita tasti "bloccati" se la finestra perde il focus

window.bind_all('<KeyPress>', tasto_giu)
window.bind_all('<KeyRelease>', tasto_su)
window.bind('<FocusOut>', focus_perso)

def f_dx():
    global idx
    if start_game and idx < len(locations) - 1:
        idx += 1
        mostra_location()

freccia_dx = tk.Button(frame_canvas, text='->', fg='orange', font=("Arial", 20, "bold"), command=f_dx)
freccia_dx.grid(row=0, column=2)


# --- riferimenti laterali
frame_CanvasAltri = tk.Frame(window)
frame_CanvasAltri.grid(row=2, column=1, padx=5, pady=5, sticky='n')


def crea_canvas_riferimento(row, idx, colore):
    c = tk.Canvas(frame_CanvasAltri, width=128, height=128, bg=colore)
    c.grid(row=row, column=0)
    c.create_text(64, 64, text=f"Trascina Immagine\nRiferimento {idx + 1}",
                  font=("Arial", 10), fill='white')
    c.drop_target_register(DND_FILES)
    c.dnd_bind('<<Drop>>', lambda e, c=c, i=idx: drag_dropA(e, c, i))
    return c


frame_canvas2 = crea_canvas_riferimento(0, 1, 'blue')
frame_canvas3 = crea_canvas_riferimento(1, 2, 'violet')
frame_canvas4 = crea_canvas_riferimento(2, 3, 'orange')

import os
import tkinter as tk
from PIL import Image, ImageTk



canvas_gun = tk.Canvas(frame_CanvasAltri, width=128, height=128, bg='gray')
canvas_gun.grid(row=3, column=0)

def carica_arma(i):
    img = Image.open(f"./armi/{arms[i]}").resize((128, 128), Image.BICUBIC)
    return ImageTk.PhotoImage(img)

arm_photo = carica_arma(idx_a)
img_id = canvas_gun.create_image(0, 0, image=arm_photo, anchor='nw')
canvas_gun.image = arm_photo  # riferimento per evitare il garbage collection

def scroll_armi(event):
    global idx_a,start_game
    if start_game:
        # Windows/macOS: event.delta;
        if event.num == 4 or getattr(event, 'delta', 0) > 0:
            step = -1
        else:
            step = 1
        idx_a = (idx_a + step) % len(arms)

        nuova = carica_arma(idx_a)
        canvas_gun.itemconfig(img_id, image=nuova)
        canvas_gun.image = nuova  # aggiorna il riferimento

# Windows / macOS
canvas_gun.bind('<MouseWheel>', scroll_armi)




# --- rilevamento
frame_rilevamento = tk.Frame(window)
frame_rilevamento.grid(row=2, column=2, padx=5, pady=5, sticky='n')

rileva = tk.Button(frame_rilevamento, text='Rileva Elementi', bg='light gray')
rileva.grid(row=0, column=0, sticky='nw', padx=2)

PROMPT_SAM = "person, face, hair, shirt, pants, shoes, hands,outfit,dress"
# prompt predefinito, cambialo a piacere

def on_check_sam():
    text.delete('1.0', tk.END)
    if var_sam.get():
        text.insert('1.0', PROMPT_SAM)

var_sam = tk.BooleanVar(value=False)
prompt_rileva = tk.Checkbutton(frame_rilevamento, text='usa prompt Sam 3',
                               variable=var_sam, command=on_check_sam)
prompt_rileva.grid(row=0, column=1, sticky='nw', padx=2)

lab_elementi = tk.Label(frame_rilevamento, text='Elementi Rilevati')
lab_elementi.grid(row=1, column=0, columnspan=2, sticky='w', padx=2, pady=(8, 0))

lista_elementi = tk.Listbox(frame_rilevamento, height=15, width=30,
                            exportselection=False)
lista_elementi.grid(row=2, column=0, columnspan=2, sticky='we', padx=2)

# --- prompt
frame_text_down = tk.Frame(window)
frame_text_down.grid(row=3, column=0, padx=10, pady=5)

text = tk.Text(frame_text_down, width=60, height=5)
text.grid(row=0, column=0, sticky='nw')

# --- Sam 3
sam_model = None       # cache: caricati una sola volta
sam_processor = None
sam_results = {}       # maschere/box per un uso successivo


def f_sam(path_image, concepts):
    """Gira in un thread: NON tocca widget Tkinter. Ritorna le righe per la lista."""
    global sam_model, sam_processor, sam_results
    import torch
    from transformers import Sam3Model, Sam3Processor

    if sam_model is None:
        sam_model = Sam3Model.from_pretrained("facebook/sam3", device_map="auto")
        sam_processor = Sam3Processor.from_pretrained("facebook/sam3")

    image = Image.open(path_image).convert("RGB")
    righe, sam_results = [], {}

    for concept in concepts:
        inputs = sam_processor(images=image, text=concept, return_tensors="pt").to(sam_model.device)
        with torch.no_grad():
            outputs = sam_model(**inputs)
        res = sam_processor.post_process_instance_segmentation(
            outputs,
            threshold=0.5,
            mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]

        n = len(res["masks"])
        print(f"'{concept}': trovati {n} oggetti")
        for i in range(n):
            score = float(res["scores"][i])
            righe.append(f"{concept} #{i + 1}  ({score:.2f})")
            sam_results[(concept, i)] = {
                "mask": res["masks"][i],
                "box": res["boxes"][i],
                "score": score,
            }
    torch.cuda.empty_cache()
    return righe


def run_sam():
    # i widget si leggono qui, nel thread principale
    path_image = paths_riferimenti[0]
    if not path_image or not os.path.exists(path_image):
        print("Trascina prima l'immagine di riferimento 1.")
        return

    raw = text.get('1.0', tk.END)
    concepts = [c.strip() for c in re.split(r"[,\n]", raw) if c.strip()]
    if not concepts:
        print("Scrivi almeno un prompt nella text box.")
        return

    rileva.config(state='disabled', text='Rilevo...')

    def draw_boxes():
        """Ridisegna l'immagine e sopra i box di SAM, convertiti in coordinate canvas."""
        show_image(frame_image, path_image, dim_x, dim_y, 'main')   # cancella i vecchi rettangoli

        w, h = Image.open(path_image).size
        s = min(dim_x / w, dim_y / h)
        rw, rh = max(1, int(w * s)), max(1, int(h * s))   # stessa formula di show_image
        ox, oy = (dim_x - rw) // 2, (dim_y - rh) // 2     # l'immagine e' centrata

        colori = ["red", "yellow", "cyan", "lime", "magenta", "orange"]
        cmap = {}
        for (concept, i), d in sam_results.items():
            col = cmap.setdefault(concept, colori[len(cmap) % len(colori)])
            x0, y0, x1, y1 = [float(v) for v in d["box"]]
            cx0, cy0 = ox + x0 * rw / w, oy + y0 * rh / h
            cx1, cy1 = ox + x1 * rw / w, oy + y1 * rh / h
            frame_image.create_rectangle(cx0, cy0, cx1, cy1, outline=col, width=2,
                                         tags=("sam", f"sam_{concept}_{i}"))
            frame_image.create_text(cx0 + 3, cy0 + 3, text=f"{concept} #{i + 1}",
                                    anchor='nw', fill=col, tags="sam")
        frame_image.update_idletasks()

    def done(righe):
        rileva.config(state='normal', text='Rileva Elementi')
        lista_elementi.delete(0, tk.END)
        for r in righe or []:
            lista_elementi.insert(tk.END, r)
        if righe:
            draw_boxes()

    def worker():
        righe = None
        try:
            righe = f_sam(path_image, concepts)
        except Exception as e:
            print(f"Errore Sam 3: {type(e).__name__}: {e}")
        finally:
            window.after(0, lambda: done(righe))

    threading.Thread(target=worker, daemon=True).start()


rileva.config(command=run_sam)

import numpy as np


def riempi_img(img, x, y, n, k, sx, dx, alto, basso):
    """Copia n colonne/righe vicino al bordo e le replica k volte verso l'esterno.
    Restituisce (nuova_immagine, nuovo_x, nuovo_y)."""
    # 1) sinistra / destra
    w, h = img.size
    nn = min(n, w)
    add_l = nn * k if sx else 0
    add_r = nn * k if dx else 0
    if add_l or add_r:
        new = Image.new("RGBA", (w + add_l + add_r, h), (0, 0, 0, 0))
        new.paste(img, (add_l, 0))
        if sx:
            strip = img.crop((0, 0, nn, h))
            for j in range(1, k + 1):
                new.paste(strip, (add_l - j * nn, 0))
        if dx:
            strip = img.crop((w - nn, 0, w, h))
            for j in range(k):
                new.paste(strip, (add_l + w + j * nn, 0))
        img = new
        x -= add_l

    # 2) alto / basso, sull'immagine già allargata (gli angoli si riempiono da soli)
    w, h = img.size
    nn = min(n, h)
    add_t = nn * k if alto else 0
    add_b = nn * k if basso else 0
    if add_t or add_b:
        new = Image.new("RGBA", (w, h + add_t + add_b), (0, 0, 0, 0))
        new.paste(img, (0, add_t))
        if alto:
            strip = img.crop((0, 0, w, nn))
            for j in range(1, k + 1):
                new.paste(strip, (0, add_t - j * nn))
        if basso:
            strip = img.crop((0, h - nn, w, h))
            for j in range(k):
                new.paste(strip, (0, add_t + h + j * nn))
        img = new
        y -= add_t
    return img, x, y


import math
from PIL import ImageDraw


def regione(img, ox, oy, box):
    """Ritaglia 'box' (coordinate canvas) da img posizionata in (ox, oy).
    Le zone fuori dall'immagine restano trasparenti."""
    x0, y0, x1, y1 = box
    out = Image.new("RGBA", (max(1, x1 - x0), max(1, y1 - y0)), (0, 0, 0, 0))
    out.paste(img, (ox - x0, oy - y0))
    return out


def maschera_pennello(d):
    m = Image.new("L", (d, d), 0)
    ImageDraw.Draw(m).ellipse((0, 0, d - 1, d - 1), fill=255)
    return m
import math
import tkinter as tk
from PIL import Image, ImageTk

DIZ = {"dress": "vestito", "shirt": "camicia", "t-shirt": "maglietta",
       "pants": "pantaloni", "skirt": "gonna", "jacket": "giacca",
       "hat": "cappello", "shoes": "scarpe", "coat": "cappotto"}

from deep_translator import GoogleTranslator
def traduci_it(parola):
    if not parola or not parola.strip():
        return ""
    try:
        t = GoogleTranslator(source='en', target='it').translate(parola)
        if t:
            return t.lower()
    except Exception as e:
        print(f"Errore traduzione: {type(e).__name__}: {e}")
    return DIZ.get(parola.lower(), parola)


use_clone=False
use_gomma=False
def f_modify(img_elemento, pos=(0, 0), nome=""):
    """Apre una finestra secondaria con l'elemento ritagliato. Nel thread principale."""
    win = tk.Toplevel(window)
    win.title("Modifica")
    win.geometry("1300x900")

    frame_canvas2 = tk.Frame(win)
    frame_canvas2.grid(row=0, column=0, sticky='n')
    canvas = tk.Canvas(frame_canvas2, width=dim_x, height=dim_y, bg='gray30',
                       highlightthickness=0)
    canvas.grid(row=0, column=0, sticky='n')

    frame_strumenti = tk.Frame(win)
    frame_strumenti.grid(row=0, column=1, sticky='n', padx=10)

    stato = {
        'base': img_elemento, 'x': pos[0], 'y': pos[1],
        'src': None,      # punto sorgente del timbro (Alt+click)
        'off': None,      # offset sorgente - punto di partenza
        'snap': None,     # copia dell'immagine a inizio tratto
        'undo': [],       # storico per Ctrl+Z
        'last': None,     # ultimo punto del tratto
        'mouse': None,    # ultima posizione del mouse sul canvas
        'in': False,      # mouse dentro il canvas
        'hide': None,     # id del timer che nasconde il cerchio
        'azione': None,   # 'clone' / 'gomma': ultima azione di pennello non ancora "applicata"
        'nome_it': None,  # traduzione in cache
    }

    # --- lati ---
    ck_s = tk.BooleanVar(master=win, value=False)
    ck_d = tk.BooleanVar(master=win, value=False)
    ck_a = tk.BooleanVar(master=win, value=False)
    ck_b = tk.BooleanVar(master=win, value=False)
    ck_t = tk.BooleanVar(master=win, value=False)

    checks = [("Sinistra", ck_s), ("Destra", ck_d), ("Alto", ck_a),
              ("Basso", ck_b), ("Tutto", ck_t)]
    for i, (testo_ck, var) in enumerate(checks):
        tk.Checkbutton(frame_strumenti, text=testo_ck, variable=var,
                       command=lambda: aggiorna()).grid(row=0, column=i, sticky='n')

    # --- scala ---
    tk.Label(frame_strumenti, text="Scala (pixel)").grid(row=1, column=0, columnspan=2)
    Scala = tk.Scale(frame_strumenti, from_=-50, to=50, orient=tk.HORIZONTAL, length=250)
    Scala.grid(row=2, column=0, columnspan=3)

    # --- riempimento ---
    tk.Label(frame_strumenti, text='Pixel da copiare').grid(row=3, column=0, columnspan=2)
    pixels_copiati = tk.Scale(frame_strumenti, from_=1, to=50, orient=tk.HORIZONTAL)
    pixels_copiati.grid(row=4, column=0, columnspan=2)

    tk.Label(frame_strumenti, text='Quante volte replicare (0 = off)').grid(row=3, column=2, columnspan=2)
    pixels_replica = tk.Scale(frame_strumenti, from_=0, to=50, orient=tk.HORIZONTAL)
    pixels_replica.grid(row=4, column=2, columnspan=2)

    # --- timbro clone ---
    ck_clone = tk.BooleanVar(master=win, value=False)
    tk.Checkbutton(frame_strumenti, text="Timbro clone", variable=ck_clone,
                   indicatoron=False, padx=10, pady=4,
                   command=lambda: toggle_clone()).grid(row=6, column=0, columnspan=2, pady=(15, 0))
    tk.Label(frame_strumenti, justify='left', fg='gray40',
             text="Alt+click (o tasto destro) = scegli sorgente\n"
                  "click/trascina = clona\nCtrl+Z = annulla").grid(row=6, column=2, columnspan=3, pady=(15, 0))

    # --- pennello (condiviso da timbro e gomma) ---
    tk.Label(frame_strumenti, text='Dimensione pennello').grid(row=7, column=0, columnspan=2)
    Pennello = tk.Scale(frame_strumenti, from_=2, to=200, orient=tk.HORIZONTAL, length=250)
    Pennello.grid(row=8, column=0, columnspan=3)
    Pennello.set(30)

    # --- gomma ---
    ck_gomma = tk.BooleanVar(master=win, value=False)
    tk.Checkbutton(frame_strumenti, text="Gomma", variable=ck_gomma,
                   indicatoron=False, padx=10, pady=4,
                   command=lambda: toggle_gomma()).grid(row=9, column=0, columnspan=2, pady=(10, 0))
    tk.Label(frame_strumenti, justify='left', fg='gray40',
             text="click/trascina = cancella\nCtrl+Z = annulla").grid(row=9, column=2, columnspan=3, pady=(10, 0))

    # --- anteprima dell'immagine di riferimento (ritaglio 1:1) ---
    tk.Label(frame_strumenti, text='Riferimento 2 (ritaglio 1:1)').grid(row=11, column=0, columnspan=5, pady=(15, 0))
    lbl_rif = tk.Label(frame_strumenti, bg='gray30', width=36, height=17)
    lbl_rif.grid(row=12, column=0, columnspan=5)

    # ---------------- funzioni ----------------
    def lati():
        if ck_t.get():
            return True, True, True, True
        return ck_s.get(), ck_d.get(), ck_a.get(), ck_b.get()

    def aggiorna(*_):
        sx, dx, alto, basso = lati()
        cur = stato['base']
        x, y = stato['x'], stato['y']

        v = int(Scala.get())
        if v != 0 and (sx or dx or alto or basso):
            w, h = cur.size
            d_sx = v if sx else 0
            d_dx = v if dx else 0
            d_al = v if alto else 0
            d_ba = v if basso else 0
            cur = cur.resize((max(1, w + d_sx + d_dx), max(1, h + d_al + d_ba)), Image.LANCZOS)
            x -= d_sx
            y -= d_al

        k = int(pixels_replica.get())
        if k > 0 and (sx or dx or alto or basso):
            cur, x, y = riempi_img(cur, x, y, int(pixels_copiati.get()), k,
                                   sx, dx, alto, basso)

        photo = ImageTk.PhotoImage(cur)
        photo_refs['modify'] = photo
        canvas.delete('elemento')
        canvas.create_image(x, y, image=photo, anchor='nw', tags='elemento')
        canvas.tag_raise('pennello')
        canvas.tag_raise('sorgente')
        stato['preview'] = (cur, x, y)

    def reset_slider():
        for s in (Scala, pixels_replica):
            s.config(command=None)
        Scala.set(0)
        pixels_replica.set(0)
        Scala.config(command=aggiorna)
        pixels_replica.config(command=aggiorna)

    def nome_italiano():
        if stato['nome_it'] is None:
            stato['nome_it'] = traduci_it(nome)
        return stato['nome_it']

    def applica():
        global frame_canvas2
        """Conferma l'anteprima, scrive il prompt e salva il ritaglio 1:1 di riferimento."""
        # 1) leggo i valori PRIMA del reset degli slider
        scala = int(Scala.get())
        riemp = int(pixels_replica.get())
        sx, dx, alto, basso = lati()
        azione = stato['azione']
        stato['azione'] = None

        # 2) consolido l'anteprima e azzero gli slider
        if 'preview' in stato:
            stato['base'], stato['x'], stato['y'] = stato['preview']
        reset_slider()

        # 3) nome tradotto: "dress" -> "vestito"
        elemento = nome_italiano()

        # ---- testo1: scala ----
        if sx and dx and alto and basso:
            parte, tutti = "la grandezza", " in tutti i lati"
        elif sx and dx:
            parte, tutti = "la larghezza", ""
        elif alto and basso:
            parte, tutti = "l'altezza", ""
        elif sx:
            parte, tutti = "la larghezza del lato sinistro", ""
        elif dx:
            parte, tutti = "la larghezza del lato destro", ""
        elif alto:
            parte, tutti = "l'altezza del lato superiore", ""
        elif basso:
            parte, tutti = "l'altezza del lato inferiore", ""
        else:
            parte, tutti = None, ""

        testo1 = ""
        if parte and scala != 0:
            verbo = "Aumenta" if scala > 0 else "Diminuisci"
            testo1 = f"{verbo} {parte} del {elemento} nel image 1{tutti} come nel image 2"

        # ---- testo2: riempimento ----
        testo2 = ""
        if riemp > 0 and (sx or dx or alto or basso):
            testo2 = f"Aumenta il riempimento del {elemento} nel image 1 in tutti i lati come nel image 2"

        # ---- timbro / gomma (solo se scala e riempimento non hanno fatto nulla) ----
        if not testo1 and not testo2:
            if azione == 'clone':
                testo2 = f"Modifica il {elemento} del image 1 come quello del image 2"
            elif azione == 'gomma':
                testo2 = f"Accorcia il {elemento} del image 1 come quello del image 2"

        testo_completo = " e ".join(t for t in (testo1, testo2) if t)
        if testo_completo:
            text.delete('1.0', tk.END)
            text.insert('1.0', testo_completo)
            text.update_idletasks()

        # ---- ritaglio 1:1: solo pixel colorati, senza trasparenza ----
        rgba = stato['base'].convert('RGBA')
        bbox = rgba.getchannel('A').getbbox()
        if bbox is None:                       # tutto cancellato
            return
        rgba = rgba.crop(bbox)
        lato = max(rgba.size)
        sfondo = Image.new('RGB', (lato, lato), (255, 255, 255))
        sfondo.paste(rgba, ((lato - rgba.width) // 2, (lato - rgba.height) // 2),
                     mask=rgba.getchannel('A'))
        sfondo.save(f"{BASE_DIR}/ritaglio.jpg", quality=95)

        # anteprima nella finestra
        thumb = ImageTk.PhotoImage(sfondo.resize((256, 256), Image.LANCZOS))
        photo_refs['rif'] = thumb
        lbl_rif.config(image=thumb, width=256, height=256)
        # anteprima nel canvas Riferimento 2 della finestra principale (128x128)
        lato_c = int(frame_canvas2['width'])          # 128
        thumb = ImageTk.PhotoImage(sfondo.resize((lato_c, lato_c), Image.LANCZOS))
        photo_refs['rif'] = thumb                     # tiene viva l'immagine
        frame_canvas2.delete('all')
        frame_canvas2.create_image(0, 0, image=thumb, anchor='nw')
        frame_canvas2.update_idletasks()

        percorso = f"{BASE_DIR}/ritaglio.jpg"
        if len(paths_riferimenti) < 2:
            paths_riferimenti.append(percorso)
        else:
            paths_riferimenti[1] = percorso

    tk.Button(frame_strumenti, text="Applica", command=applica).grid(row=5, column=0, columnspan=2, pady=5)

    # ---------- cursore pennello ----------
    def disegna_cursore(px, py):
        canvas.delete('pennello', 'sorgente')
        r = int(Pennello.get()) / 2
        canvas.create_oval(px - r, py - r, px + r, py + r, outline='white', width=1, tags='pennello')
        canvas.create_oval(px - r - 1, py - r - 1, px + r + 1, py + r + 1, outline='black',
                           dash=(3, 3), tags='pennello')
        if ck_clone.get() and stato['src']:
            if stato['off']:
                sx_, sy_ = px + stato['off'][0], py + stato['off'][1]
            else:
                sx_, sy_ = stato['src']
            canvas.create_oval(sx_ - r, sy_ - r, sx_ + r, sy_ + r, outline='red', tags='sorgente')
            canvas.create_line(sx_ - 6, sy_, sx_ + 6, sy_, fill='red', tags='sorgente')
            canvas.create_line(sx_, sy_ - 6, sx_, sy_ + 6, fill='red', tags='sorgente')

    def nascondi_cursore():
        canvas.delete('pennello', 'sorgente')

    def pennello_attivo():
        return ck_clone.get() or ck_gomma.get()

    def mostra_temporaneo(*_):
        """Mostra il cerchio quando cambia la dimensione; sparisce dopo 1,2 s se nessuno strumento è attivo."""
        px, py = stato['mouse'] or (dim_x // 2, dim_y // 2)
        disegna_cursore(px, py)
        if stato['hide']:
            win.after_cancel(stato['hide'])
            stato['hide'] = None
        if not (pennello_attivo() and stato['in']):
            stato['hide'] = win.after(1200, nascondi_cursore)

    Pennello.config(command=mostra_temporaneo)

    # ---------- modalità (timbro e gomma si escludono a vicenda) ----------
    def aggiorna_modalita():
        canvas.config(cursor='crosshair' if pennello_attivo() else '')
        stato['last'] = None
        if not pennello_attivo():
            nascondi_cursore()

    def toggle_clone():
        if ck_clone.get():
            ck_gomma.set(False)
        aggiorna_modalita()

    def toggle_gomma():
        if ck_gomma.get():
            ck_clone.set(False)
        aggiorna_modalita()

    # ---------- timbro ----------
    def timbra(px, py):
        d = int(Pennello.get())
        r = d // 2
        dest = (px - r, py - r, px - r + d, py - r + d)

        cur, ox, oy = stato['base'], stato['x'], stato['y']
        # allarga l'immagine (entro il canvas) per coprire il pennello
        x0 = min(ox, max(0, dest[0]))
        y0 = min(oy, max(0, dest[1]))
        x1 = max(ox + cur.width, min(dim_x, dest[2]))
        y1 = max(oy + cur.height, min(dim_y, dest[3]))
        if (x0, y0, x1, y1) != (ox, oy, ox + cur.width, oy + cur.height):
            new = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
            new.paste(cur, (ox - x0, oy - y0))
            cur, ox, oy = new, x0, y0
            stato['base'], stato['x'], stato['y'] = cur, ox, oy

        # sorgente = stessa zona spostata dell'offset, campionata dalla copia a inizio tratto
        sbox = (dest[0] + stato['off'][0], dest[1] + stato['off'][1],
                dest[2] + stato['off'][0], dest[3] + stato['off'][1])
        snap_img, snap_x, snap_y = stato['snap']
        src = regione(snap_img, snap_x, snap_y, sbox)
        cur.paste(src, (dest[0] - ox, dest[1] - oy), maschera_pennello(d))

    # ---------- gomma ----------
    def cancella(px, py):
        """Rende trasparenti i pixel sotto il pennello circolare."""
        d = int(Pennello.get())
        r = d // 2
        cur, ox, oy = stato['base'], stato['x'], stato['y']
        alpha = cur.getchannel('A')
        alpha.paste(0, (px - r - ox, py - r - oy), maschera_pennello(d))
        cur.putalpha(alpha)

    # ---------- tratto generico (timbra o cancella) ----------
    def tratto(a, b, fn):
        d = int(Pennello.get())
        passo = max(1, d // 4)
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) // passo))
        for i in range(1, n + 1):
            t = i / n
            fn(round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t))

    def imposta_sorgente(e):
        if not ck_clone.get():
            return
        stato['src'] = (e.x, e.y)
        stato['off'] = None            # l'offset si ricalcola al prossimo click
        disegna_cursore(e.x, e.y)

    def salva_undo():
        stato['undo'].append((stato['base'].copy(), stato['x'], stato['y']))
        del stato['undo'][:-20]

    def press(e):
        if ck_gomma.get():
            if int(Scala.get()) != 0 or int(pixels_replica.get()) > 0:
                applica()              # consolida resize/riempimento prima di cancellare
            salva_undo()
            stato['azione'] = 'gomma'
            stato['last'] = (e.x, e.y)
            cancella(e.x, e.y)
            aggiorna()
            disegna_cursore(e.x, e.y)
            return

        if not ck_clone.get():
            return
        if not stato['src']:           # nessuna sorgente: il primo click la imposta
            imposta_sorgente(e)
            return
        if int(Scala.get()) != 0 or int(pixels_replica.get()) > 0:
            applica()                  # consolida resize/riempimento prima di dipingere
        if stato['off'] is None:
            stato['off'] = (stato['src'][0] - e.x, stato['src'][1] - e.y)
        salva_undo()
        stato['snap'] = (stato['base'].copy(), stato['x'], stato['y'])
        stato['azione'] = 'clone'
        stato['last'] = (e.x, e.y)
        timbra(e.x, e.y)
        aggiorna()
        disegna_cursore(e.x, e.y)

    def drag(e):
        stato['mouse'] = (e.x, e.y)
        if not stato['last']:
            return
        if ck_gomma.get():
            tratto(stato['last'], (e.x, e.y), cancella)
        elif ck_clone.get() and stato['off'] is not None:
            tratto(stato['last'], (e.x, e.y), timbra)
        else:
            return
        stato['last'] = (e.x, e.y)
        aggiorna()
        disegna_cursore(e.x, e.y)

    def release(e):
        fine_tratto = stato['last'] is not None and stato['azione'] is not None
        stato['last'] = None
        if fine_tratto:
            applica()                  # aggiorna prompt e ritaglio.jpg a fine tratto

    def muovi(e):
        stato['mouse'] = (e.x, e.y)
        stato['in'] = True
        if pennello_attivo():
            disegna_cursore(e.x, e.y)

    def esci(e):
        stato['in'] = False
        if pennello_attivo():
            nascondi_cursore()

    def annulla(e=None):
        if stato['undo']:
            stato['base'], stato['x'], stato['y'] = stato['undo'].pop()
            aggiorna()

    canvas.bind('<Button-1>', press)
    canvas.bind('<B1-Motion>', drag)
    canvas.bind('<ButtonRelease-1>', release)
    canvas.bind('<Alt-Button-1>', imposta_sorgente)
    canvas.bind('<Button-3>', imposta_sorgente)
    canvas.bind('<Motion>', muovi)
    canvas.bind('<Leave>', esci)
    win.bind('<Control-z>', annulla)

    # collego i command per ultimi, quando tutti i widget esistono
    Scala.config(command=aggiorna)
    pixels_copiati.config(command=aggiorna)
    pixels_replica.config(command=aggiorna)

    win.ck_vars = {'sinistra': ck_s, 'destra': ck_d, 'alto': ck_a, 'basso': ck_b, 'tutto': ck_t}
    win.stato = stato

    aggiorna()   # disegno iniziale
    return win, canvas


def on_select_elemento(event=None):
    sel = lista_elementi.curselection()
    if not sel:
        return
    key = list(sam_results.keys())[sel[0]]     # stesso ordine delle righe della lista
    d = sam_results[key]
    concept, i = key

    # evidenzia il box nel canvas
    frame_image.itemconfig("sam", width=2)
    frame_image.itemconfig(f"sam_{concept}_{i}", width=5)

    path_image = paths_riferimenti[0]
    img = Image.open(path_image).convert("RGBA")

    mask = d["mask"]
    if hasattr(mask, "cpu"):
        mask = mask.cpu().numpy()
    mask = np.squeeze(mask).astype(bool)

    if mask.shape != (img.height, img.width):   # sicurezza se le dimensioni non coincidono
        m = Image.fromarray((mask * 255).astype("uint8")).resize(img.size, Image.NEAREST)
        mask = np.array(m) > 127

    # stessa geometria di show_image: ridimensiona mantenendo le proporzioni e centra
    w, h = img.size
    s = min(dim_x / w, dim_y / h)
    rw, rh = max(1, int(w * s)), max(1, int(h * s))
    ox, oy = (dim_x - rw) // 2, (dim_y - rh) // 2

    img_r = img.resize((rw, rh), Image.BICUBIC)
    mask_r = Image.fromarray((mask * 255).astype("uint8")).resize((rw, rh), Image.NEAREST)

    # tela trasparente grande come il canvas, con solo l'elemento nella sua posizione
    out = Image.new("RGBA", (dim_x, dim_y), (0, 0, 0, 0))
    out.paste(img_r, (ox, oy), mask_r)

    out.save(f"{BASE_DIR}/elemento.png")
    print(f"Salvato elemento.png {out.size} ({concept} #{i + 1})")

    # ritaglia l'elemento al suo rettangolo e passa la posizione reale sul canvas
    bbox = out.getbbox()            # (sinistra, alto, destra, basso) dei pixel non trasparenti
    if bbox is None:
        print("Maschera vuota")
        return
    elemento = out.crop(bbox)
    f_modify(elemento, (bbox[0], bbox[1]), nome=concept)


lista_elementi.bind('<<ListboxSelect>>', on_select_elemento)

# --- controlli in basso
frame_button_down = tk.Frame(window)
frame_button_down.grid(row=4, column=0, padx=10, pady=5)


def upstep(value):
    lab_steps.config(text=f"Steps: {round(float(value))}")


lab_steps = tk.Label(frame_button_down, text="Steps: 8")
lab_steps.grid(row=0, column=0, sticky='nw')
steps = ttk.Scale(frame_button_down, from_=1, to=50, command=upstep)
steps.grid(row=0, column=1, sticky='nw')
steps.set(8)

def f_lora():
    """Rilegge le cartelle lora ogni volta che si apre la tendina."""
    files2 = [p.stem for p in sorted(LORA_DIR2.glob("*.safetensors"))]
    files3 = [p.stem for p in sorted(LORA_DIR3.glob("*.safetensors"))]
    valori = [NO_LORA, "#Lora Flux2", *files2, "#Lora Flux3", *files3]
    for combo in (Lora1, Lora2):
        combo['values'] = valori


def crea_lora(num, col, peso):
    lab = tk.Label(frame_button_down, text=f"Lora{num}: ")
    lab.grid(row=0, column=col, sticky='nw')

    combo = ttk.Combobox(frame_button_down, values=[NO_LORA], width=12,
                         state='readonly', postcommand=f_lora)
    combo.grid(row=0, column=col + 1, sticky='nw')
    combo.current(0)

    prev = NO_LORA          # lora attualmente scritto nel text per QUESTA combo

    SEP = ", "   # separatore tra i trigger e tra i trigger e il testo

    def on_select(event=None):
        nonlocal prev
        new = combo.get()

        # le righe "#..." sono solo intestazioni: ripristina la scelta precedente
        if new.startswith("#"):
            combo.set(prev)
            return
        if new == prev:
            return

        # 1) togli il vecchio nome (con la virgola e lo spazio che lo seguono)
        pos = None
        if prev != NO_LORA:
            token = prev + SEP
            pos = text.search(token, "1.0", tk.END)
            if pos:
                text.delete(pos, f"{pos}+{len(token)}c")
            else:
                # caso limite: nome a fine testo, senza separatore
                pos = text.search(prev, "1.0", tk.END)
                if pos:
                    text.delete(pos, f"{pos}+{len(prev)}c")

        # 2) inserisci il nuovo nome (stessa posizione se è un cambio, altrimenti all'inizio)
        if new != NO_LORA:
            if not text.search(new + SEP, "1.0", tk.END):   # evita duplicati
                text.insert(pos or "1.0", new + SEP)

        prev = new

    combo.bind("<<ComboboxSelected>>", on_select)

    # label che mostra il valore della scala
    lab_val = tk.Label(frame_button_down, text=f"{peso:.2f}", width=5, anchor='w')
    lab_val.grid(row=1, column=col, sticky='ne')

    def on_scale(v):
        lab_val.config(text=f"{float(v):.2f}")

    scale = ttk.Scale(frame_button_down, from_=0.10, to=1.0, command=on_scale)
    scale.set(peso)
    scale.grid(row=1, column=col + 1, sticky='nw')
    return combo, scale


Lora1, scale_lora1 = crea_lora(1, 2, 0.8)
Lora2, scale_lora2 = crea_lora(2, 4, 0.5)
f_lora()

ck = tk.BooleanVar(value=False)
ck_flux2 = tk.Checkbutton(frame_button_down, text='Flux 2', variable=ck)
ck_flux2.grid(row=0, column=6, sticky='nw', padx=5)

# Sostituisce TUTTO il blocco che va da "import threading as T" fino a prima di
# window.protocol(...). Lascia in fondo window.protocol(...) e window.mainloop().
# chiudi_clip() e drag_drop1() restano come nella versione precedente.

import io
import threading as T

ck_save = tk.BooleanVar(value=False)

clip_lock = T.Lock()          # protegge il clip principale (usato solo per i frame a piena risoluzione)
cache = {}                    # indice frame -> JPEG in bytes, già ridimensionato per il canvas
cache_info = {'stride': 1}    # ogni quanti frame è salvato nella cache
_req = {'idx': None}          # ultimo frame richiesto (vince sempre l'ultimo)
_ev = T.Event()               # sveglia il thread "al volo"
_save_job = None


def adatta(im):
    """Ridimensiona come show_image (proporzioni mantenute). Si può chiamare in un thread."""
    w, h = im.size
    s = min(dim_x / w, dim_y / h)
    return im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)


# ---------------------------------------------------------------- disegno (thread principale)
def disegna(im):
    photo = ImageTk.PhotoImage(im)
    photo_refs['scorri'] = photo
    ox, oy = (dim_x - im.width) // 2, (dim_y - im.height) // 2
    frame_image.delete('sam')                       # i box SAM non valgono più su un altro frame
    if frame_image.find_withtag('video'):
        # riuso lo stesso elemento: niente cancella/ricrea, niente sfarfallio
        frame_image.itemconfig('video', image=photo)
        frame_image.coords('video', ox, oy)
    else:
        frame_image.delete('all')                   # toglie l'immagine messa da show_image
        frame_image.create_image(ox, oy, image=photo, anchor='nw', tags='video')


# ---------------------------------------------------------------- slider
def f_scorri(*_):
    """Comando dello slider: risponde subito, senza attese."""
    idx = int(scorri_frame.get())
    lab_scorri.config(text=f"frame {idx}")
    if clip is None or not path_video:
        return
    _req['idx'] = idx

    k = (idx // cache_info['stride']) * cache_info['stride']
    b = cache.get(k)
    if b is not None:                               # già in cache: istantaneo
        disegna(Image.open(io.BytesIO(b)))
    else:                                           # non ancora pronto: lo decodifica il thread
        _ev.set()
    programma_salvataggio()


def worker_loop():
    """Thread permanente: decodifica solo l'ULTIMO frame richiesto, scarta i vecchi."""
    while True:
        _ev.wait()
        _ev.clear()
        idx = _req['idx']
        if idx is None:
            continue
        try:
            with clip_lock:
                c = clip
                if c is None or getattr(c, "reader", None) is None:
                    continue
                fps = c.fps or 25
                t = min(idx / fps, max(0, c.duration - 1 / fps))
                arr = c.get_frame(t)
            im = adatta(Image.fromarray(arr).convert("RGB"))
        except Exception as e:
            print(f"Errore frame: {type(e).__name__}: {e}")
            continue
        if idx == _req['idx']:                      # lo slider non si è mosso nel frattempo
            window.after(0, lambda im=im: disegna(im))


T.Thread(target=worker_loop, daemon=True).start()


# ---------------------------------------------------------------- cache in background
def prefetch(path, n_tot, stride):
    """Legge il video UNA volta in sequenza (veloce) e salva ogni frame ridimensionato in JPEG."""
    c2 = None
    try:
        c2 = VideoFileClip(path, audio=False)       # lettore separato: non disturba lo slider
        for i, arr in enumerate(c2.iter_frames()):
            if clip is None or path_video != path:  # video cambiato o chiuso: mi fermo
                return
            if i % stride:
                continue
            buf = io.BytesIO()
            adatta(Image.fromarray(arr).convert("RGB")).save(buf, "JPEG", quality=80)
            cache[i] = buf.getvalue()
            if i % (stride * 40) == 0:
                window.after(0, lambda p=int(100 * i / max(1, n_tot)):
                             lab_cache.config(text=f"anteprime {p}%"))
        window.after(0, lambda: lab_cache.config(text="anteprime pronte"))
    except Exception as e:
        print(f"Errore cache: {type(e).__name__}: {e}")
    finally:
        if c2 is not None:
            try:
                c2.close()
            except Exception:
                pass


def imposta_scorri():
    """Chiamala dopo aver caricato il video: adatta lo slider e avvia la cache."""
    fps = clip.fps or 25
    n = max(1, int(clip.duration * fps) - 1)
    scorri_frame.config(to=n)
    cache.clear()
    cache_info['stride'] = max(1, n // 1500)        # al massimo ~1500 frame in cache
    lab_cache.config(text="anteprime 0%")
    T.Thread(target=prefetch, args=(path_video, n, cache_info['stride']), daemon=True).start()
    scorri_frame.set(0)


# ---------------------------------------------------------------- salva frame (piena risoluzione)
def programma_salvataggio(*_):
    """Salva il frame a piena risoluzione solo quando lo slider si ferma (250 ms)."""
    global _save_job
    if _save_job:
        window.after_cancel(_save_job)
        _save_job = None
    if ck_save.get() and clip is not None and path_video:
        _save_job = window.after(250, lambda: T.Thread(
            target=salva_worker, args=(int(scorri_frame.get()),), daemon=True).start())


def salva_worker(idx):
    try:
        with clip_lock:
            c = clip
            if c is None or getattr(c, "reader", None) is None:
                return
            fps = c.fps or 25
            t = min(idx / fps, max(0, c.duration - 1 / fps))
            arr = c.get_frame(t)
        percorso = f"{BASE_DIR}/framecurrent.png"
        Image.fromarray(arr).convert("RGB").save(percorso)
    except Exception as e:
        print(f"Errore salvataggio: {type(e).__name__}: {e}")
        return
    window.after(0, lambda: imposta_p0(percorso))


def imposta_p0(percorso):
    if len(paths_riferimenti) == 0:
        paths_riferimenti.append(percorso)
    else:
        paths_riferimenti[0] = percorso


# ---------------------------------------------------------------- widget
ck_saveframe = tk.Checkbutton(frame_button_down, text='salva frame', variable=ck_save,
                              command=programma_salvataggio)
ck_saveframe.grid(row=0, column=7, sticky='nw', padx=5)
import os
import shutil
import subprocess
import tkinter as tk
import webbrowser
import winreg

def trova_daz3d():
    # 1. Controlla se è nel PATH
    path = shutil.which("DAZStudio.exe")
    if path:
        return path

    # 2. Controlla i percorsi predefiniti di Windows (64-bit e 32-bit)
    percorsi_comuni = [
        r"C:\Program Files\DAZ 3D\DAZStudio4\DAZStudio.exe",
        r"C:\Program Files\DAZ 3D\DAZStudio6\DAZStudio.exe",
        r"C:\Program Files (x86)\DAZ 3D\DAZStudio4\DAZStudio.exe",
    ]
    for p in percorsi_comuni:
        if os.path.exists(p):
            return p

    # 3. Controlla il Registro di sistema di Windows
    chiavi_registro = [
        (winreg.HKEY_CURRENT_USER, r"Software\DAZ\Studio4"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\DAZ\Studio4"),
        (winreg.HKEY_CURRENT_USER, r"Software\DAZ\Studio6"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\DAZ\Studio6"),
    ]
    for hive, subkey in chiavi_registro:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                install_dir, _ = winreg.QueryValueEx(key, "InstallPath")
                exe_path = os.path.join(install_dir, "DAZStudio.exe")
                if os.path.exists(exe_path):
                    return exe_path
        except FileNotFoundError:
            continue

    return None

def f_daz3d():
    path = trova_daz3d()
    
    if path is not None:
        print(f"Il software Daz 3D è installato in: {path}")
        
        # Costruisce il percorso assoluto relativo alla cartella dello script Python
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_pose = os.path.join(base_dir, "pose.duf")
        
        if os.path.exists(file_pose):
            print(f"Apertura del file: {file_pose}")
            # Avvia direttamente l'eseguibile di Daz passando il file come argomento
            subprocess.Popen([path, file_pose])
        else:
            print("Il file pose.duf non esiste; avvio Daz 3D vuoto.")
            subprocess.Popen([path])
    else:
        print("Il software Daz 3D NON è stato trovato sul PC.")
        print("Apertura pagina di download: https://www.daz3d.com/")
        webbrowser.open("https://www.daz3d.com/")

# Pulsante Tkinter
daz3d = tk.Button(frame_button_down, text="Daz 3d", bg="green", command=f_daz3d)
daz3d.grid(row=0, column=8, sticky='nw', padx=5)


frame_scorri = tk.Frame(window)
frame_scorri.grid(row=5, column=0, sticky='n')

lab_scorri = tk.Label(frame_scorri, text="frame 0")
lab_scorri.grid(row=2, column=0, sticky='nw', padx=5)

scorri_frame = tk.Scale(frame_scorri, from_=0, to=100, length=500, orient=tk.HORIZONTAL,
                        showvalue=False, command=f_scorri)
scorri_frame.grid(row=2, column=1, sticky='nw', padx=5)

lab_cache = tk.Label(frame_scorri, text="", fg='gray40')
lab_cache.grid(row=2, column=2, sticky='nw', padx=5)



window.protocol("WM_DELETE_WINDOW", lambda: (chiudi_clip(), window.destroy()))

window.mainloop()