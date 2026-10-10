import torch
from diffusers import AutoencoderKLFlux2
from torch import nn


class VAECodec(nn.Module):
    def __init__(self, model_id="black-forest-labs/FLUX.2-klein-4B"):
        super().__init__()
        self.vae = AutoencoderKLFlux2.from_pretrained(model_id, subfolder="vae").eval()
        # 潜在の標準偏差を1に揃える係数
        self.scale = 1 / (self.vae.bn.running_var + self.vae.config.batch_norm_eps).sqrt().mean().item()

    @torch.no_grad()
    def encode(self, images):
        with torch.amp.autocast(images.device.type, dtype=torch.bfloat16):
            z = self.vae.encode(images).latent_dist.mode()
        return z.float() * self.scale

    @torch.no_grad()
    def decode(self, latents):
        with torch.amp.autocast(latents.device.type, dtype=torch.bfloat16):
            images = self.vae.decode(latents / self.scale).sample
        return images.float().clamp(-1, 1)
