from pathlib import Path
import time
import torch
from diffusers import StableDiffusionPipeline

MODEL_PATH = "/home/belikan/models/models--SG161222--Realistic_Vision_V5.1_noVAE"
OUT_DIR = Path("/home/belikan/visual_rag/outputs/generated")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROMPT = "ultra realistic portrait of a beautiful woman, cinematic lighting, highly detailed skin, sharp focus, realistic eyes, masterpiece"
NEGATIVE = "blurry, low quality, bad anatomy, bad hands, extra fingers, deformed, cropped, worst quality"

def main():
    assert torch.cuda.is_available(), "CUDA GPU required for this test"

    device = "cuda"
    dtype = torch.float16

    print("Loading model:", MODEL_PATH)
    print("Device:", device)
    print("dtype:", dtype)

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_PATH,
        torch_dtype=dtype,
        safety_checker=None,
        local_files_only=True,
    )

    pipe = pipe.to(device)

    try:
        pipe.enable_attention_slicing()
        print("attention slicing enabled")
    except Exception as e:
        print("attention slicing skipped:", e)

    try:
        pipe.enable_vae_slicing()
        print("vae slicing enabled")
    except Exception as e:
        print("vae slicing skipped:", e)

    seed = 1234
    generator = torch.Generator(device=device).manual_seed(seed)

    print("Generating...")
    t0 = time.time()

    result = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE,
        width=512,
        height=768,
        num_inference_steps=28,
        guidance_scale=7.5,
        generator=generator,
    )

    image = result.images[0]
    dt = time.time() - t0

    out = OUT_DIR / f"test_gen_{seed}.png"
    image.save(out)

    print("Saved:", out)
    print(f"Done in {dt:.2f}s")

if __name__ == "__main__":
    main()
