#!/usr/bin/env python3
"""Run end-to-end ShViT-S1 latency on Orin using TensorRT.

Pipeline scope:
1. Input preparation (image/npy/synthetic)
2. TensorRT inference
3. Output post-processing (top-1 index)
"""

import argparse
import ctypes
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorrt as trt


def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.array(values, dtype=np.float64), p))


def parse_triplet(text: str, name: str) -> Tuple[float, float, float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"{name} must contain 3 comma-separated numbers, got: {text}")
    return float(parts[0]), float(parts[1]), float(parts[2])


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


class TrtVisionRunner:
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

        self.input_names: List[str] = []
        self.output_names: List[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        if not self.input_names:
            raise RuntimeError("Engine has no input tensors")
        if not self.output_names:
            raise RuntimeError("Engine has no output tensors")

        self.data_input_name = self._choose_data_input()

    def _choose_data_input(self) -> str:
        best_name = self.input_names[0]
        best_score = -1
        for name in self.input_names:
            shape = self.engine.get_tensor_shape(name)
            score = 0
            if len(shape) == 4:
                score += 10
            if self.engine.get_tensor_dtype(name) in (trt.float16, trt.float32):
                score += 5
            if "input" in name.lower() or "pixel" in name.lower() or "image" in name.lower():
                score += 3
            if score > best_score:
                best_name = name
                best_score = score
        return best_name

    def get_preferred_shape(self, batch_size: int) -> Tuple[int, ...]:
        shape = list(self.engine.get_tensor_shape(self.data_input_name))
        min_shape, opt_shape, max_shape = self.engine.get_tensor_profile_shape(self.data_input_name, 0)

        if shape and shape[0] == -1:
            shape = list(opt_shape)
            shape[0] = batch_size
        else:
            for i, dim in enumerate(shape):
                if dim == -1:
                    shape[i] = opt_shape[i] if opt_shape[i] > 0 else max(1, max_shape[i])
            if shape:
                shape[0] = batch_size

        for i, dim in enumerate(shape):
            if dim <= 0:
                shape[i] = 1

        return tuple(int(d) for d in shape)

    def infer(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        batch_size = None
        if self.data_input_name in inputs and inputs[self.data_input_name].ndim >= 1:
            batch_size = int(inputs[self.data_input_name].shape[0])

        resolved_inputs: Dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name in inputs:
                arr = inputs[name]
                self.context.set_input_shape(name, tuple(int(d) for d in arr.shape))
                resolved_inputs[name] = arr
                continue

            raw_shape = list(self.engine.get_tensor_shape(name))
            _, opt_shape, _ = self.engine.get_tensor_profile_shape(name, 0)
            fill_shape = []
            for i, dim in enumerate(raw_shape):
                if dim > 0:
                    fill_shape.append(int(dim))
                else:
                    fill_shape.append(int(opt_shape[i]) if int(opt_shape[i]) > 0 else 1)

            if batch_size is not None and fill_shape:
                fill_shape[0] = batch_size

            self.context.set_input_shape(name, tuple(fill_shape))
            np_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            resolved_inputs[name] = np.zeros(tuple(fill_shape), dtype=np_dtype)

        buffers: Dict[str, np.ndarray] = {}
        ptrs: Dict[str, int] = {}
        try:
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                mode = self.engine.get_tensor_mode(name)
                dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))

                if mode == trt.TensorIOMode.INPUT:
                    if name not in resolved_inputs:
                        raise ValueError(f"Missing required input tensor: {name}")
                    host = resolved_inputs[name].astype(dtype, copy=False)
                else:
                    shape = tuple(self.context.get_tensor_shape(name))
                    if any(d < 0 for d in shape):
                        raise RuntimeError(f"Unresolved dynamic output shape for tensor '{name}': {shape}")
                    host = np.empty(shape, dtype=dtype)

                ptr = self.cuda.malloc(host.nbytes)
                self.context.set_tensor_address(name, ptr)
                buffers[name] = host
                ptrs[name] = ptr

            for name in self.input_names:
                self.cuda.memcpy_h2d_async(ptrs[name], buffers[name], self.stream)

            ok = self.context.execute_async_v3(stream_handle=self.stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")

            for name in self.output_names:
                self.cuda.memcpy_d2h_async(buffers[name], ptrs[name], self.stream)

            self.cuda.stream_sync(self.stream)

            outputs: Dict[str, np.ndarray] = {}
            for name in self.output_names:
                outputs[name] = np.array(buffers[name], copy=True)
            return outputs

        finally:
            for ptr in ptrs.values():
                self.cuda.free(ptr)

    def close(self):
        self.cuda.stream_destroy(self.stream)


def infer_layout(shape: Tuple[int, ...]) -> str:
    if len(shape) != 4:
        return "flat"
    if shape[1] in (1, 3):
        return "nchw"
    if shape[3] in (1, 3):
        return "nhwc"
    return "nchw"


def load_image_tensor(
    image_path: str,
    input_shape: Tuple[int, ...],
    layout: str,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    dtype: np.dtype,
) -> np.ndarray:
    try:
        from PIL import Image
    except Exception as e:
        raise RuntimeError("Pillow is required for --image input, install via: pip3 install pillow") from e

    if len(input_shape) != 4:
        raise ValueError(f"Image preprocessing requires 4D input shape, got: {input_shape}")

    if layout == "nchw":
        _, c, h, w = input_shape
    elif layout == "nhwc":
        _, h, w, c = input_shape
    else:
        raise ValueError(f"Unsupported layout for image preprocessing: {layout}")

    if c not in (1, 3):
        raise ValueError(f"Only 1 or 3 channel image input is supported, got channels={c}")

    mode = "RGB" if c == 3 else "L"
    img = Image.open(image_path).convert(mode).resize((w, h))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    if c == 1:
        arr = arr[..., None]

    if c == 3:
        arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)

    if layout == "nchw":
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
    else:
        arr = arr[None, ...]

    return arr.astype(dtype, copy=False)


def build_input_tensor(args, runner: TrtVisionRunner, rng: np.random.Generator) -> np.ndarray:
    input_shape = runner.get_preferred_shape(args.batch_size)
    input_dtype = np.dtype(trt.nptype(runner.engine.get_tensor_dtype(runner.data_input_name)))
    layout = infer_layout(input_shape)
    mean = parse_triplet(args.mean, "--mean")
    std = parse_triplet(args.std, "--std")

    if args.input_npy:
        tensor = np.load(args.input_npy)
        tensor = tensor.astype(input_dtype, copy=False)
        if tuple(tensor.shape) != tuple(input_shape):
            raise ValueError(
                f"Input npy shape mismatch. expected={input_shape}, got={tuple(tensor.shape)}"
            )
        return tensor

    if args.image and os.path.isfile(args.image):
        return load_image_tensor(args.image, input_shape, layout, mean, std, input_dtype)

    if layout in ("nchw", "nhwc"):
        return rng.standard_normal(size=input_shape, dtype=np.float32).astype(input_dtype)

    return rng.standard_normal(size=input_shape, dtype=np.float32).astype(input_dtype)


def one_run(args, runner: TrtVisionRunner, rng: np.random.Generator) -> Tuple[float, float, float, int]:
    t0 = time.perf_counter()
    input_tensor = build_input_tensor(args, runner, rng)
    t1 = time.perf_counter()

    outputs = runner.infer({runner.data_input_name: input_tensor})
    t2 = time.perf_counter()

    out = outputs[runner.output_names[0]]
    flat = out.reshape(out.shape[0], -1)
    top1 = int(np.argmax(flat[0]))
    t3 = time.perf_counter()

    preprocess_ms = (t1 - t0) * 1000.0
    infer_ms = (t2 - t1) * 1000.0
    post_ms = (t3 - t2) * 1000.0
    return preprocess_ms, infer_ms, post_ms, top1


def run(args):
    rng = np.random.default_rng(args.seed) if args.seed >= 0 else np.random.default_rng()

    runner = TrtVisionRunner(args.engine)

    preprocess_ms_list: List[float] = []
    infer_ms_list: List[float] = []
    post_ms_list: List[float] = []
    total_ms_list: List[float] = []
    fps_list: List[float] = []
    top1_last = -1

    try:
        for i in range(args.warmup + args.runs):
            prep_ms, infer_ms, post_ms, top1 = one_run(args, runner, rng)
            if i >= args.warmup:
                total_ms = prep_ms + infer_ms + post_ms
                preprocess_ms_list.append(prep_ms)
                infer_ms_list.append(infer_ms)
                post_ms_list.append(post_ms)
                total_ms_list.append(total_ms)
                top1_last = top1
                if total_ms > 0:
                    fps_list.append(1000.0 / total_ms)

        if not total_ms_list:
            raise RuntimeError("No measured runs. Check --runs value.")

        print("stage_id=shvit_s1_trt")
        print("sim_scope=end_to_end_full_algorithm")
        print(f"engine={args.engine}")
        print(f"input_tensor={runner.data_input_name}")
        print(f"input_shape={runner.get_preferred_shape(args.batch_size)}")
        print(f"image={args.image if args.image else 'N/A'}")
        print(f"input_npy={args.input_npy if args.input_npy else 'N/A'}")
        print(f"runs={args.runs}")
        print(f"warmup={args.warmup}")
        print(f"top1_last_run={top1_last}")

        print(f"preprocess_avg_ms={np.mean(preprocess_ms_list):.3f}")
        print(f"infer_avg_ms={np.mean(infer_ms_list):.3f}")
        print(f"postprocess_avg_ms={np.mean(post_ms_list):.3f}")

        print(f"full_latency_avg_ms={np.mean(total_ms_list):.3f}")
        print(f"full_latency_p50_ms={percentile(total_ms_list, 50):.3f}")
        print(f"full_latency_p90_ms={percentile(total_ms_list, 90):.3f}")
        print(f"full_latency_p99_ms={percentile(total_ms_list, 99):.3f}")
        print(f"full_latency_min_ms={np.min(total_ms_list):.3f}")
        print(f"full_latency_max_ms={np.max(total_ms_list):.3f}")

        if fps_list:
            print(f"fps_avg={np.mean(fps_list):.3f}")
            print(f"fps_p50={percentile(fps_list, 50):.3f}")

    finally:
        runner.close()


def parse_args():
    p = argparse.ArgumentParser(description="Run ShViT-S1 benchmark on TensorRT engine")
    p.add_argument("--engine", default="model/model.engine", help="Path to TensorRT engine")
    p.add_argument("--image", default="model/test.jpg", help="Input image path; if missing, synthetic input is used")
    p.add_argument("--input-npy", default="", help="Optional input tensor .npy path (overrides --image)")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size used for dynamic shape input")
    p.add_argument("--mean", default="0.485,0.456,0.406", help="Normalization mean for RGB input")
    p.add_argument("--std", default="0.229,0.224,0.225", help="Normalization std for RGB input")
    p.add_argument("--runs", type=int, default=50, help="Measured runs")
    p.add_argument("--warmup", type=int, default=5, help="Warmup runs")
    p.add_argument("--seed", type=int, default=2026, help="Random seed; <0 disables seeding")
    # Keep --dtype for compatibility with existing wrapper conventions.
    p.add_argument("--dtype", default="fp16", help="Compatibility arg; TensorRT engine dtype is fixed")
    return p.parse_args()


if __name__ == "__main__":
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    args = parse_args()
    if not os.path.isfile(args.engine):
        raise FileNotFoundError(f"Engine not found: {args.engine}")
    run(args)
