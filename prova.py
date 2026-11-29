from safetensors import safe_open

p = r"G:\Dark edit images\lora\FL3KL-PissFilterRemover.safetensors"
with safe_open(p, "pt") as f:
    keys = sorted(f.keys())
    print(len(keys), "chiavi")
    for k in keys[:8]:
        print(k, tuple(f.get_slice(k).get_shape()))
    print("prefissi:", {k.split(".")[0] for k in keys})