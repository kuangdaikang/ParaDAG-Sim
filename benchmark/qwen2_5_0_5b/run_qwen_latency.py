#!/usr/bin/env python3
"""Run end-to-end Qwen2.5-0.5B decode latency on Orin using TensorRT.

Pipeline scope:
1. Prompt tokenization
2. TensorRT decode with KV-cache loop
3. Decode generated tokens to text
"""

import argparse
import ctypes
import os
import re
import time
from typing import Dict, List, Tuple

import numpy as np
import tensorrt as trt
from transformers import AutoTokenizer


def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    arr = np.array(values, dtype=np.float64)
    return float(np.percentile(arr, p))


class CudaRt:
    cudaMemcpyHostToDevice = 1
    cudaMemcpyDeviceToHost = 2

    def __init__(self):
        self.lib = self._load_libcudart()
        self._bind()

    def _load_libcudart(self):
        candidates = [
            "libcudart.so",
            "libcudart.so.12",
            "libcudart.so.11.0",
            "/usr/local/cuda/lib64/libcudart.so",
        ]
        last_err = None
        for name in candidates:
            try:
                return ctypes.CDLL(name)
            except OSError as e:
                last_err = e
        raise RuntimeError(f"Cannot load libcudart: {last_err}")

    def _bind(self):
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int

        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int

        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int

        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int

        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int

        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int

    @staticmethod
    def _check(code: int, msg: str):
        if code != 0:
            raise RuntimeError(f"CUDA error {code} at {msg}")

    def malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return int(ptr.value)

    def free(self, ptr: int):
        if ptr:
            self._check(self.lib.cudaFree(ctypes.c_void_p(ptr)), "cudaFree")

    def stream_create(self) -> int:
        s = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return int(s.value)

    def stream_destroy(self, stream: int):
        if stream:
            self._check(self.lib.cudaStreamDestroy(ctypes.c_void_p(stream)), "cudaStreamDestroy")

    def stream_sync(self, stream: int):
        self._check(self.lib.cudaStreamSynchronize(ctypes.c_void_p(stream)), "cudaStreamSynchronize")

    def memcpy_h2d_async(self, dst_ptr: int, src: np.ndarray, stream: int):
        self._check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_ptr),
                ctypes.c_void_p(src.ctypes.data),
                ctypes.c_size_t(src.nbytes),
                ctypes.c_int(self.cudaMemcpyHostToDevice),
                ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def memcpy_d2h_async(self, dst: np.ndarray, src_ptr: int, stream: int):
        self._check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst.ctypes.data),
                ctypes.c_void_p(src_ptr),
                ctypes.c_size_t(dst.nbytes),
                ctypes.c_int(self.cudaMemcpyDeviceToHost),
                ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync(D2H)",
        )


def _extract_layer_idx(name: str, prefix: str) -> int:
    pat = rf"^{re.escape(prefix)}\.(\d+)\."
    m = re.match(pat, name)
    if not m:
        raise ValueError(f"Unexpected tensor name: {name}")
    return int(m.group(1))


class TrtQwenDecoder:
    def __init__(self, engine_path: str):
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to load TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        self.cuda = CudaRt()
        self.stream = self.cuda.stream_create()

        self.input_ids_name = "input_ids"
        self.attention_mask_name = "attention_mask"
        self.position_ids_name = "position_ids"
        self.logits_name = "logits"

        self.past_key_names: List[str] = []
        self.past_value_names: List[str] = []
        self.present_key_names: List[str] = []
        self.present_value_names: List[str] = []

        self._analyze_tensors()
        self._load_profile_limits()

    def _analyze_tensors(self):
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                if name.startswith("past_key_values.") and name.endswith(".key"):
                    self.past_key_names.append(name)
                elif name.startswith("past_key_values.") and name.endswith(".value"):
                    self.past_value_names.append(name)
            else:
                if name.startswith("present.") and name.endswith(".key"):
                    self.present_key_names.append(name)
                elif name.startswith("present.") and name.endswith(".value"):
                    self.present_value_names.append(name)

        self.past_key_names.sort(key=lambda n: _extract_layer_idx(n, "past_key_values"))
        self.past_value_names.sort(key=lambda n: _extract_layer_idx(n, "past_key_values"))
        self.present_key_names.sort(key=lambda n: _extract_layer_idx(n, "present"))
        self.present_value_names.sort(key=lambda n: _extract_layer_idx(n, "present"))

        self.num_layers = len(self.past_key_names)
        if self.num_layers == 0:
            raise RuntimeError("No KV-cache inputs found in engine")
        if not (
            len(self.past_key_names)
            == len(self.past_value_names)
            == len(self.present_key_names)
            == len(self.present_value_names)
        ):
            raise RuntimeError("KV tensor count mismatch between past/present key/value tensors")

        min_shape, _, _ = self.engine.get_tensor_profile_shape(self.past_key_names[0], 0)
        if len(min_shape) != 4:
            raise RuntimeError("Unexpected KV cache tensor rank")
        self.kv_heads = int(min_shape[1])
        self.head_dim = int(min_shape[3])

    def _load_profile_limits(self):
        am_min, am_opt, am_max = self.engine.get_tensor_profile_shape(self.attention_mask_name, 0)
        pk_min, pk_opt, pk_max = self.engine.get_tensor_profile_shape(self.past_key_names[0], 0)

        self.max_attention_len = int(am_max[1])
        self.max_past_len = int(pk_max[2])
        self.opt_past_len = int(pk_opt[2])

    def init_past_cache(self, past_len: int = 1) -> List[Tuple[np.ndarray, np.ndarray]]:
        if past_len < 1 or past_len > self.max_past_len:
            raise ValueError(f"past_len must be in [1, {self.max_past_len}], got {past_len}")

        zeros = []
        shape = (1, self.kv_heads, past_len, self.head_dim)
        for _ in range(self.num_layers):
            k = np.zeros(shape, dtype=np.float16)
            v = np.zeros(shape, dtype=np.float16)
            zeros.append((k, v))
        return zeros

    def infer_step(
        self,
        input_token_id: int,
        position_id: int,
        past_kv: List[Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        if len(past_kv) != self.num_layers:
            raise ValueError(f"past_kv layer count mismatch. expected={self.num_layers}, got={len(past_kv)}")

        past_len = int(past_kv[0][0].shape[2])
        attn_len = past_len + 1
        if attn_len > self.max_attention_len:
            raise ValueError(
                f"attention length exceeds profile max. attn_len={attn_len}, max={self.max_attention_len}"
            )

        host_inputs: Dict[str, np.ndarray] = {
            self.input_ids_name: np.array([[input_token_id]], dtype=np.int64),
            self.position_ids_name: np.array([[position_id]], dtype=np.int64),
            self.attention_mask_name: np.ones((1, attn_len), dtype=np.int64),
        }

        for i in range(self.num_layers):
            host_inputs[self.past_key_names[i]] = past_kv[i][0]
            host_inputs[self.past_value_names[i]] = past_kv[i][1]

        for name, arr in host_inputs.items():
            self.context.set_input_shape(name, tuple(arr.shape))

        buffers: Dict[str, np.ndarray] = {}
        ptrs: Dict[str, int] = {}
        try:
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                mode = self.engine.get_tensor_mode(name)
                dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))

                if mode == trt.TensorIOMode.INPUT:
                    host = host_inputs[name].astype(dtype, copy=False)
                else:
                    shape = tuple(self.context.get_tensor_shape(name))
                    if any(d < 0 for d in shape):
                        raise RuntimeError(f"Unresolved dynamic output shape for tensor '{name}': {shape}")
                    host = np.empty(shape, dtype=dtype)

                ptr = self.cuda.malloc(host.nbytes)
                self.context.set_tensor_address(name, ptr)
                buffers[name] = host
                ptrs[name] = ptr

            for name, host in buffers.items():
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.cuda.memcpy_h2d_async(ptrs[name], host, self.stream)

            ok = self.context.execute_async_v3(stream_handle=self.stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")

            for name, host in buffers.items():
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                    self.cuda.memcpy_d2h_async(host, ptrs[name], self.stream)

            self.cuda.stream_sync(self.stream)

            logits = np.array(buffers[self.logits_name], copy=True)
            next_kv: List[Tuple[np.ndarray, np.ndarray]] = []
            for i in range(self.num_layers):
                k = np.array(buffers[self.present_key_names[i]], copy=True)
                v = np.array(buffers[self.present_value_names[i]], copy=True)
                next_kv.append((k, v))
            return logits, next_kv

        finally:
            for ptr in ptrs.values():
                self.cuda.free(ptr)

    def close(self):
        self.cuda.stream_destroy(self.stream)


def sample_from_logits(logits_1d: np.ndarray, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    logits = logits_1d.astype(np.float64, copy=False)

    if temperature <= 0.0:
        return int(np.argmax(logits))

    logits = logits / max(temperature, 1e-6)
    logits = logits - np.max(logits)
    probs = np.exp(logits)
    probs = probs / (np.sum(probs) + 1e-12)

    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        sorted_probs = probs[order]
        cdf = np.cumsum(sorted_probs)
        keep = cdf <= top_p
        if not np.any(keep):
            keep[0] = True
        cutoff = np.where(keep)[0][-1]
        keep_indices = order[: cutoff + 1]
        filtered = probs[keep_indices]
        filtered = filtered / (np.sum(filtered) + 1e-12)
        return int(rng.choice(keep_indices, p=filtered))

    return int(rng.choice(len(probs), p=probs))


def one_run(
    decoder: TrtQwenDecoder,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_token_id: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float, int]:
    t0 = time.perf_counter()
    input_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    if not input_ids:
        input_ids = [eos_token_id if eos_token_id is not None else 0]
    t1 = time.perf_counter()

    # This engine is decode-oriented (input_ids length fixed to 1).
    # We feed prompt tokens one-by-one into the decode loop.
    max_prompt_tokens = max(1, decoder.max_past_len - 1)
    if len(input_ids) > max_prompt_tokens:
        input_ids = input_ids[-max_prompt_tokens:]

    past_kv = decoder.init_past_cache(past_len=1)
    position_id = 1
    logits = None

    for tok in input_ids:
        logits, past_kv = decoder.infer_step(int(tok), position_id, past_kv)
        position_id += 1
        if past_kv[0][0].shape[2] >= decoder.max_past_len:
            break

    generated_ids: List[int] = []
    if logits is not None:
        for _ in range(max_new_tokens):
            token_id = sample_from_logits(logits[0, 0], temperature, top_p, rng)
            generated_ids.append(token_id)
            if eos_token_id is not None and token_id == eos_token_id:
                break
            if past_kv[0][0].shape[2] >= decoder.max_past_len:
                break

            logits, past_kv = decoder.infer_step(token_id, position_id, past_kv)
            position_id += 1

    t2 = time.perf_counter()
    _ = tokenizer.decode(generated_ids, skip_special_tokens=True)
    t3 = time.perf_counter()

    tokenization_ms = (t1 - t0) * 1000.0
    generate_ms = (t2 - t1) * 1000.0
    decode_ms = (t3 - t2) * 1000.0
    generated_tokens = len(generated_ids)
    return tokenization_ms, generate_ms, decode_ms, generated_tokens


def run(args):
    if args.seed >= 0:
        rng = np.random.default_rng(args.seed)
    else:
        rng = np.random.default_rng()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    eos_token_id = tokenizer.eos_token_id

    decoder = TrtQwenDecoder(args.engine)

    tokenization_ms_list: List[float] = []
    generate_ms_list: List[float] = []
    decode_ms_list: List[float] = []
    total_ms_list: List[float] = []
    tps_list: List[float] = []
    generated_tokens_last = 0

    try:
        for i in range(args.warmup + args.runs):
            tok_ms, gen_ms, dec_ms, gen_tokens = one_run(
                decoder,
                tokenizer,
                args.prompt,
                args.max_new_tokens,
                args.temperature,
                args.top_p,
                eos_token_id,
                rng,
            )

            if i >= args.warmup:
                total_ms = tok_ms + gen_ms + dec_ms
                tokenization_ms_list.append(tok_ms)
                generate_ms_list.append(gen_ms)
                decode_ms_list.append(dec_ms)
                total_ms_list.append(total_ms)
                generated_tokens_last = gen_tokens
                if gen_ms > 0.0:
                    tps_list.append(gen_tokens / (gen_ms / 1000.0))

        if not total_ms_list:
            raise RuntimeError("No measured runs. Check --runs value.")

        print("stage_id=qwen2_5_0_5b_trt")
        print("sim_scope=end_to_end_full_algorithm")
        print(f"engine={args.engine}")
        print(f"tokenizer={args.model}")
        print(f"runs={args.runs}")
        print(f"warmup={args.warmup}")
        print(f"generated_tokens_last_run={generated_tokens_last}")
        print(f"profile_max_past_len={decoder.max_past_len}")
        print(f"profile_max_attention_len={decoder.max_attention_len}")

        print(f"tokenize_avg_ms={np.mean(tokenization_ms_list):.3f}")
        print(f"generate_avg_ms={np.mean(generate_ms_list):.3f}")
        print(f"decode_avg_ms={np.mean(decode_ms_list):.3f}")

        print(f"full_latency_avg_ms={np.mean(total_ms_list):.3f}")
        print(f"full_latency_p50_ms={percentile(total_ms_list, 50):.3f}")
        print(f"full_latency_p90_ms={percentile(total_ms_list, 90):.3f}")
        print(f"full_latency_p99_ms={percentile(total_ms_list, 99):.3f}")
        print(f"full_latency_min_ms={np.min(total_ms_list):.3f}")
        print(f"full_latency_max_ms={np.max(total_ms_list):.3f}")

        if tps_list:
            print(f"tokens_per_sec_avg={np.mean(tps_list):.3f}")
            print(f"tokens_per_sec_p50={percentile(tps_list, 50):.3f}")

    finally:
        decoder.close()


def parse_args():
    p = argparse.ArgumentParser(description="Run Qwen2.5-0.5B decode benchmark on TensorRT engine")
    p.add_argument("--engine", default="model/model.engine", help="Path to TensorRT engine")
    p.add_argument(
        "--model",
        default="model",
        help="Tokenizer path or HF model id (defaults to local model tokenizer folder)",
    )
    p.add_argument(
        "--prompt",
        default="A",
        help="Prompt text",
    )
    p.add_argument("--max-new-tokens", type=int, default=1, help="Max generated tokens")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 means greedy)")
    p.add_argument("--top-p", type=float, default=0.95, help="Top-p for sampling")
    p.add_argument("--runs", type=int, default=20, help="Measured runs")
    p.add_argument("--warmup", type=int, default=3, help="Warmup runs")
    p.add_argument("--seed", type=int, default=2026, help="Random seed; <0 disables seeding")
    return p.parse_args()


if __name__ == "__main__":
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    args = parse_args()
    if not os.path.isfile(args.engine):
        raise FileNotFoundError(f"Engine not found: {args.engine}")
    run(args)