#!/usr/bin/env python3
"""
Custom Pipeline for Automatic Lip-Sync Adjustment in Hindi-Dubbed Videos
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from omegaconf import OmegaConf
import torch
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from accelerate.utils import set_seed
from latentsync.whisper.audio2feature import Audio2Feature
from DeepCache import DeepCacheSDHelper


def extract_audio(video_path: str, audio_path: str):
    command = [
        "ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1", audio_path
    ]
    subprocess.run(command, check=True)


def main(config, args):
    if not os.path.exists(args.input_video_path):
        raise RuntimeError(f"Input video path '{args.input_video_path}' not found")

    # temp audio directory
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_audio_path = os.path.join(temp_dir, "extracted_audio.wav")
        extract_audio(args.input_video_path, temp_audio_path)

        if not os.path.exists(temp_audio_path):
            raise RuntimeError("Audio extraction failed.")

        # fp16 check
        is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
        dtype = torch.float16 if is_fp16_supported else torch.float32

        print(f"Input video path: {args.input_video_path}")
        print(f"Extracted audio path: {temp_audio_path}")
        print(f"Loaded checkpoint path: {args.inference_ckpt_path}")

        # Scheduler
        scheduler = DDIMScheduler.from_pretrained("configs")

        # >>> FIXED WHISPER MODEL LOADING (NO LOCAL .pt FILE REQUIRED) <<<
        if config.model.cross_attention_dim == 768:
            whisper_model = "small"     # downloads automatically
        elif config.model.cross_attention_dim == 384:
            whisper_model = "tiny"      # downloads automatically
        else:
            raise NotImplementedError("cross_attention_dim must be 768 or 384")

        print(f"Using Whisper model: {whisper_model}")

        audio_encoder = Audio2Feature(
            model_path=whisper_model,   # <--- FIX
            device="cuda" if torch.cuda.is_available() else "cpu",
            num_frames=config.data.num_frames,
            audio_feat_length=config.data.audio_feat_length,
        )

        # VAE
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
        vae.config.scaling_factor = 0.18215
        vae.config.shift_factor = 0

        # UNet
        unet, _ = UNet3DConditionModel.from_pretrained(
            OmegaConf.to_container(config.model),
            args.inference_ckpt_path,
            device="cpu",
        )

        unet = unet.to(dtype=dtype)

        pipeline = LipsyncPipeline(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        ).to("cuda" if torch.cuda.is_available() else "cpu")

        # DeepCache
        if args.enable_deepcache:
            helper = DeepCacheSDHelper(pipe=pipeline)
            helper.set_params(cache_interval=3, cache_branch_id=0)
            helper.enable()

        # Seed
        if args.seed != -1:
            set_seed(args.seed)
        else:
            torch.seed()

        print(f"Initial seed: {torch.initial_seed()}")

        # Run pipeline
        pipeline(
            video_path=args.input_video_path,
            audio_path=temp_audio_path,
            video_out_path=args.output_video_path,
            num_frames=config.data.num_frames,
            num_inference_steps=args.inference_steps,
            guidance_scale=args.guidance_scale,
            weight_dtype=dtype,
            width=config.data.resolution,
            height=config.data.resolution,
            mask_image_path=config.data.mask_image_path,
            temp_dir=temp_dir,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Custom Pipeline for Lip-Sync Adjustment")
    parser.add_argument("--input_video_path", type=str, required=True)
    parser.add_argument("--output_video_path", type=str, required=True)
    parser.add_argument("--unet_config_path", type=str, default="configs/unet/stage2_512.yaml")
    parser.add_argument("--inference_ckpt_path", type=str, default="checkpoints/latentsync_unet.pt")
    parser.add_argument("--inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=1247)
    parser.add_argument("--enable_deepcache", action="store_true")

    args = parser.parse_args()
    config = OmegaConf.load(args.unet_config_path)
    main(config, args)
