#!/usr/bin/env python3

import argparse
from diffusers import StableDiffusionPipeline, DDPMScheduler

MODEL_ID="stable-diffusion-v1-5/stable-diffusion-v1-5"
DEVICE="cpu"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", type=str, default="out.png")
    parser.add_argument("-H","--height",type=int, default=640)
    parser.add_argument("-W","--width",type=int, default=480)
    parser.add_argument("-s","--steps",type=int, default=50)
    parser.add_argument("prompt", type=str)
    args = parser.parse_args()

    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID)
    pipe.to(DEVICE)

    scheduler = DDPMScheduler(beta_start=0.00085, beta_end=0.012,
                            beta_schedule="scaled_linear")
    image = pipe(
        args.prompt,
        scheduler=scheduler,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=7.5,
    ).images[0]
    image.save(args.output)

if __name__ == '__main__':
    main()
