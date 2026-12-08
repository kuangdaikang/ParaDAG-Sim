#!/usr/bin/env python3
"""
Run OpenVLA-7B end-to-end inference with PyTorch and KV caching.
Reports latency metrics in key=value format, aligned with Qwen benchmarking style.
"""

import argparse
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(values, p))


def make_dummy_image(image_size: int) -> Image.Image:
    """Generate a synthetic gradient image."""
    x = np.linspace(0, 255, image_size, dtype=np.uint8)
    y = np.linspace(0, 255, image_size, dtype=np.uint8)
    grid_x = np.tile(x[None, :], (image_size, 1))
    grid_y = np.tile(y[:, None], (1, image_size))
    img = np.stack([grid_x, grid_y, np.full_like(grid_x, 127)], axis=-1)
    return Image.fromarray(img, mode="RGB")


def load_image(image_path: Optional[str], image_size: int) -> Image.Image:
    if image_path and os.path.isfile(image_path):
        return Image.open(image_path).convert("RGB")
    return make_dummy_image(image_size)


def generate_with_kv_cache(
    model: AutoModelForVision2Seq,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pixel_values: Optional[torch.Tensor],
    max_new_tokens: int,
    eos_token_id: int,
    max_seq_len: int,
) -> Tuple[torch.Tensor, float]:
    """
    Manually implement greedy generation with KV caching.
    Returns (generated_ids, total_generate_time_ms).
    """
    device = input_ids.device
    generated_ids = input_ids.clone()
    past_key_values = None
    total_time_ms = 0.0

    # First step: encode vision + prompt
    if pixel_values is not None:
        inputs = {
            "input_ids": generated_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "use_cache": True,
        }
    else:
        inputs = {
            "input_ids": generated_ids,
            "attention_mask": attention_mask,
            "use_cache": True,
        }

    with torch.inference_mode():
        t0 = time.perf_counter()
        outputs = model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        total_time_ms += (t1 - t0) * 1000.0

        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Check EOS after first generated token
        if next_token_id.item() == eos_token_id:
            return generated_ids, total_time_ms

    # Subsequent steps: only the new token, reuse KV cache
    for _ in range(1, max_new_tokens):
        # Truncate to max_seq_len if needed (rare)
        if generated_ids.shape[1] > max_seq_len:
            generated_ids = generated_ids[:, -max_seq_len:]
            # KV cache will also be truncated automatically by model if use_cache=True

        with torch.inference_mode():
            t0 = time.perf_counter()
            outputs = model(
                input_ids=next_token_id,          # only the last token
                attention_mask=None,               # not needed when past is provided
                past_key_values=past_key_values,
                use_cache=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            total_time_ms += (t1 - t0) * 1000.0

            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

            if next_token_id.item() == eos_token_id:
                break

    return generated_ids, total_time_ms


def run_inference(
    model: AutoModelForVision2Seq,
    processor: AutoProcessor,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int,
    eos_token_id: int,
    max_seq_len: int,
) -> Tuple[float, float, float, float, str, int, List[int]]:
    """
    Perform one end-to-end run. Returns:
    (tokenize_ms, generate_ms, decode_ms, total_ms, output_text, num_new_tokens, output_tokens)
    """
    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype

    # Ensure proper prompt format for OpenVLA
    if not prompt.startswith("In:"):
        prompt = f"In: {prompt}\nOut:"

    # --- Tokenization & preprocessing ---
    t0 = time.perf_counter()
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, device=device)
    else:
        attention_mask = attention_mask.to(device)

    pixel_values = inputs.get("pixel_values")
    if pixel_values is not None:
        pixel_values = pixel_values.to(device=device, dtype=model_dtype)

    t1 = time.perf_counter()
    tokenize_ms = (t1 - t0) * 1000.0

    # --- Generation with KV cache ---
    generated_ids, generate_ms = generate_with_kv_cache(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
        max_seq_len=max_seq_len,
    )
    t2 = time.perf_counter()

    # --- Decoding ---
    output_tokens = generated_ids[0].cpu().tolist()
    # 使用 processor.decode 替代 tokenizer.decode 避免乱码
    output_text = processor.decode(output_tokens, skip_special_tokens=True)
    # 只保留 Out: 之后的部分
    if "Out:" in output_text:
        output_text = output_text.split("Out:", 1)[-1].strip()
    
    t3 = time.perf_counter()
    decode_ms = (t3 - t2) * 1000.0

    total_ms = tokenize_ms + generate_ms + decode_ms
    num_new_tokens = generated_ids.shape[1] - input_ids.shape[1]

    return tokenize_ms, generate_ms, decode_ms, total_ms, output_text, num_new_tokens, output_tokens


def main():
    parser = argparse.ArgumentParser(description="Benchmark OpenVLA-7B PyTorch inference")
    parser.add_argument("--model", type=str, default="openvla/openvla-7b",
                        help="HuggingFace model ID or local path")
    parser.add_argument("--prompt", type=str, default="pick up the red block",
                        help="Instruction prompt")
    parser.add_argument("--image", type=str, default="",
                        help="Path to input image (empty = synthetic gradient)")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Synthetic image resolution if no image provided")
    parser.add_argument("--max-seq-len", type=int, default=256,
                        help="Maximum total sequence length")
    parser.add_argument("--max-new-tokens", type=int, default=10,
                        help="Maximum tokens to generate")
    parser.add_argument("--runs", type=int, default=20,
                        help="Number of measured runs")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Number of warmup runs")
    args = parser.parse_args()

    # Set visible device if not already set
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Load processor and model
    print(f"Loading processor from {args.model}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    print(f"Loading model from {args.model}...", flush=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Model dtype: {next(model.parameters()).dtype}", flush=True)

    eos_token_id = processor.tokenizer.eos_token_id

    # Prepare image once
    image = load_image(args.image, args.image_size)

    # Metrics accumulators
    tokenize_list, generate_list, decode_list, full_latency_list = [], [], [], []
    tokens_per_run = []
    last_output = ""
    last_tokens = []  # 新增：保存最后的token列表

    # Warmup
    print("Warming up...", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for i in range(args.warmup + args.runs):
        is_warmup = i < args.warmup
        if not is_warmup:
            print(f"Run {i - args.warmup + 1}/{args.runs}...", flush=True)

        tok_ms, gen_ms, dec_ms, total_ms, out_text, num_tokens, out_tokens = run_inference(
            model=model,
            processor=processor,
            image=image,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_token_id,
            max_seq_len=args.max_seq_len,
        )

        if not is_warmup:
            tokenize_list.append(tok_ms)
            generate_list.append(gen_ms)
            decode_list.append(dec_ms)
            full_latency_list.append(total_ms)
            tokens_per_run.append(num_tokens)
            last_output = out_text
            last_tokens = out_tokens  # 保存token列表

    if not full_latency_list:
        raise RuntimeError("No measurement runs completed.")

    # Compute tokens per second (based on generation time only)
    tokens_per_sec_list = [t / (g / 1000.0) for t, g in zip(tokens_per_run, generate_list)]

    # Print metrics in key=value format
    print(f"\nstage_id=openvla_7b_pytorch")
    print(f"sim_scope=end_to_end_full_algorithm")
    print(f"model={args.model}")
    print(f"tokenizer={args.model}")
    print(f"runs={args.runs}")
    print(f"warmup={args.warmup}")
    print(f"generated_tokens_last_run={tokens_per_run[-1]}")
    print(f"profile_max_seq_len={args.max_seq_len}")

    print(f"tokenize_avg_ms={np.mean(tokenize_list):.3f}")
    print(f"generate_avg_ms={np.mean(generate_list):.3f}")
    print(f"decode_avg_ms={np.mean(decode_list):.3f}")

    print(f"full_latency_avg_ms={np.mean(full_latency_list):.3f}")
    print(f"full_latency_p50_ms={percentile(full_latency_list, 50):.3f}")
    print(f"full_latency_p90_ms={percentile(full_latency_list, 90):.3f}")
    print(f"full_latency_p99_ms={percentile(full_latency_list, 99):.3f}")
    print(f"full_latency_min_ms={np.min(full_latency_list):.3f}")
    print(f"full_latency_max_ms={np.max(full_latency_list):.3f}")

    print(f"tokens_per_sec_avg={np.mean(tokens_per_sec_list):.3f}")
    print(f"tokens_per_sec_p50={percentile(tokens_per_sec_list, 50):.3f}")

    # 修复：使用 last_tokens 和 last_output 而不是未定义的 output_tokens/output_text
    print(f"\nlast_output_tokens={last_tokens}")
    print(f"last_output_summary={last_output}")

    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()