#!/usr/bin/env python3
"""Experimental training-free AudioDec latent-statistics VC baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from charamelvc.latent_transfer import transfer_latent_statistics
from utils.audiodec import AudioDec, assign_model


def read_mono(path: str, expected_sample_rate: int) -> torch.Tensor:
    audio, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"{path}: expected {expected_sample_rate} Hz, got {sample_rate} Hz. "
            "Resample the file before conversion."
        )
    mono = audio.mean(axis=1, dtype=np.float32)
    if mono.size == 0:
        raise ValueError(f"{path}: audio file is empty")
    return torch.from_numpy(np.ascontiguousarray(mono))[None, None, :]


def encode_quantized(model: AudioDec, audio: torch.Tensor, device: str) -> torch.Tensor:
    model.tx_encoder.reset_buffer()
    z = model.tx_encoder.encode(audio.to(device))
    indices = model.tx_encoder.quantize(z)
    return model.rx_encoder.lookup(indices)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Training-free experimental voice conversion using AudioDec latents."
    )
    parser.add_argument("--source", required=True, help="Source speech WAV")
    parser.add_argument("--reference", required=True, help="Target-speaker reference WAV")
    parser.add_argument("--output", required=True, help="Output WAV path")
    parser.add_argument("--model", default="vctk_v1", help="AudioDec model (default: vctk_v1)")
    parser.add_argument("--strength", type=float, default=0.35,
                        help="Latent-statistics transfer strength, 0.0-1.0 (default: 0.35)")
    parser.add_argument("--cuda", type=int, default=0,
                        help="CUDA device index; use -1 for CPU")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()

    if not 0.0 <= args.strength <= 1.0:
        parser.error("--strength must be between 0 and 1")
    if args.cuda >= 0 and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access CUDA")

    device = "cpu" if args.cuda < 0 else f"cuda:{args.cuda}"
    torch.set_num_threads(args.num_threads)

    sample_rate, encoder_checkpoint, decoder_checkpoint = assign_model(args.model)
    for checkpoint in (encoder_checkpoint, decoder_checkpoint):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(
                f"Missing AudioDec checkpoint: {checkpoint}\n"
                "Download the official AudioDec pretrained exp/ directory "
                "and place it at the repository root."
            )

    source = read_mono(args.source, sample_rate)
    reference = read_mono(args.reference, sample_rate)

    print(f"Loading {args.model} on {device}...")
    model = AudioDec(tx_device=device, rx_device=device)
    model.load_transmitter(encoder_checkpoint)
    model.load_receiver(encoder_checkpoint, decoder_checkpoint)

    with torch.inference_mode():
        print("Encoding source...")
        source_latents = encode_quantized(model, source, device)
        print("Encoding reference...")
        reference_latents = encode_quantized(model, reference, device)

        print(f"Applying latent-statistics transfer (strength={args.strength:.2f})...")
        converted_latents = transfer_latent_statistics(
            source_latents, reference_latents, strength=args.strength
        )

        model.decoder.reset_buffer()
        generated = model.decoder.decode(converted_latents)
        generated = generated[0, 0, : source.shape[-1]].float().cpu().numpy()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), generated, sample_rate, subtype="PCM_16")
    print(f"Saved: {output_path} ({sample_rate} Hz)")


if __name__ == "__main__":
    main()
