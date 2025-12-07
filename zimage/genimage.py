#!/usr/bin/env python3

import argparse
from diffusers import ZImagePipeline

MODEL_ID="Tongyi-MAI/Z-Image-Turbo"
DEVICE="cpu"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o","--output",type=str, default="out.png")
    parser.add_argument("-H","--height",type=int, default=320)
    parser.add_argument("-W","--width",type=int, default=240)
    parser.add_argument("-s","--steps",type=int, default=9)
    parser.add_argument("prompt", type=str)
    args = parser.parse_args()

    pipe = ZImagePipeline.from_pretrained(
        MODEL_ID,
        low_cpu_mem_usage=False,
    )
    pipe.to(DEVICE)
    
    image = pipe(
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,  # This actually results in 8 DiT forwards
        guidance_scale=0.0,     # Guidance should be 0 for the Turbo models
    #    generator=torch.Generator("cuda").manual_seed(42),
    ).images[0]

    image.save(args.output)

if __name__ == "__main__":
    main()
