#!/usr/bin/env python3

import argparse
import torch
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel, UniPCMultistepScheduler
from tqdm.auto import tqdm

MODEL_ID="stable-diffusion-v1-5/stable-diffusion-v1-5"
DEVICE="cpu"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", type=str, default="out.png")
    parser.add_argument("-H","--height",type=int, default=640)
    parser.add_argument("-W","--width",type=int, default=480)
    parser.add_argument("-s","--steps",type=int, default=10)
    parser.add_argument("prompt", type=str)
    args = parser.parse_args()

    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", use_safetensors=True)
    vae.to(DEVICE)

    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    
    text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", use_safetensors=True)
    text_encoder.to(DEVICE)

    unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", use_safetensors=True)
    unet.to(DEVICE)

    scheduler = UniPCMultistepScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

    prompt = [args.prompt]
    height = args.height
    width = args.width
    num_inference_steps = args.steps
    guidance_scale = 7.5
    generator = torch.manual_seed(0)
    batch_size = len(prompt)

    text_input = tokenizer(
        prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt"
    )

    with torch.no_grad():
        text_embeddings = text_encoder(text_input.input_ids.to(DEVICE))[0]

    max_length = text_input.input_ids.shape[-1]
    uncond_input = tokenizer([""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt")
    uncond_embeddings = text_encoder(uncond_input.input_ids.to(DEVICE))[0]

    text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

    latents = torch.randn(
        (batch_size, unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=DEVICE,
    )

    latents = latents * scheduler.init_noise_sigma

    scheduler.set_timesteps(num_inference_steps)

    i = 1
    for t in tqdm(scheduler.timesteps):
        # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
        latent_model_input = torch.cat([latents] * 2)

        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep=t)

        # predict the noise residual
        with torch.no_grad():
            noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

        # perform guidance
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        # compute the previous noisy sample x_t -> x_t-1
        latents = scheduler.step(noise_pred, t, latents).prev_sample

        latents2 = 1 / 0.18215 * latents
        with torch.no_grad():
            image = vae.decode(latents2).sample

        image = (image / 2 + 0.5).clamp(0, 1).squeeze()
        image = (image.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
        image = Image.fromarray(image)
        image.save(f"{i:02d}_{args.output}")
        i += 1


    latents = 1 / 0.18215 * latents
    with torch.no_grad():
        image = vae.decode(latents).sample

    image = (image / 2 + 0.5).clamp(0, 1).squeeze()
    image = (image.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
    image = Image.fromarray(image)
    image.save(args.output)

if __name__ == '__main__':
    main()
