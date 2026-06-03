#!/usr/bin/env python3
"""vLLM serving optimized for AMD Instinct GPUs"""
import subprocess, argparse

def start_server(args):
    cmd = [
        "python3", "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--dtype", "float16",
        "--max-model-len", str(args.max_len),
        "--gpu-memory-utilization", str(args.gpu_mem),
        "--port", str(args.port),
        "--host", "0.0.0.0",
    ]
    if args.quantization:
        cmd.extend(["--quantization", args.quantization])
    if args.tp_size > 1:
        cmd.extend(["--tensor-parallel-size", str(args.tp_size)])
    
    print(f"Starting vLLM server for {args.model}")
    print(f"Port: {args.port} | TP: {args.tp_size} | Max len: {args.max_len}")
    subprocess.run(cmd)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HuggingFace model ID")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--gpu-mem", type=float, default=0.9)
    p.add_argument("--quantization", default=None, choices=["awq", "gptq", None])
    p.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size")
    start_server(p.parse_args())
