#!/usr/bin/env python3

"""
Yalis Benchmark Script
---------------------
A self-contained benchmarking tool for Yalis's /v1/chat/completions endpoint.
Supports random, ShareGPT, and extensible datasets, request rate, burstiness, and concurrency control.

Usage example:
    python serve.py --dataset-name random --num-prompts 100 --request-rate 10 --burstiness 1.0 --max-concurrency 5 --host 127.0.0.1 --port 8000
    python serve.py --dataset-name sharegpt --dataset-path /path/to/sharegpt.json --num-prompts 100
"""
import argparse
import asyncio
import aiohttp
import time
import numpy as np
from datasets import get_dataset, SampleRequest

# ----------------------
# Benchmarking Logic
# ----------------------


async def send_request(session, url, payload, semaphore):
    async with semaphore:
        start = time.perf_counter()
        try:
            async with session.post(url, json=payload) as resp:
                resp_json = await resp.json()
                latency = (time.perf_counter() - start) * 1000
                return True, latency, resp.status, resp_json
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return False, latency, None, str(e)


async def run_benchmark(args, samples: List[SampleRequest]):
    url = f"http://{args.host}:{args.port}{args.endpoint}"
    semaphore = asyncio.Semaphore(args.max_concurrency)
    results = []
    async with aiohttp.ClientSession() as session:
        tasks = []
        send_times = []
        next_send = time.perf_counter()
        for i, sample in enumerate(samples):
            # Rate/burstiness control
            if args.request_rate != float("inf"):
                if args.burstiness == 1.0:
                    interval = np.random.exponential(1.0 / args.request_rate)
                else:
                    interval = np.random.gamma(
                        args.burstiness, 1.0 / (args.request_rate * args.burstiness)
                    )
                next_send += interval
                now = time.perf_counter()
                delay = max(0, next_send - now)
                await asyncio.sleep(delay)
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": sample.prompt}],
                "max_tokens": sample.expected_output_len,
            }
            tasks.append(
                asyncio.create_task(send_request(session, url, payload, semaphore))
            )
        results = await asyncio.gather(*tasks)
    return results


# ----------------------
# Metrics & Reporting
# ----------------------


def print_stats(results):
    latencies = [r[1] for r in results if r[0]]
    failures = [r for r in results if not r[0]]
    print(f"Total requests: {len(results)}")
    print(f"Success: {len(latencies)} | Failures: {len(failures)}")
    if latencies:
        print(f"Mean latency: {np.mean(latencies):.2f} ms")
        print(f"Median latency: {np.median(latencies):.2f} ms")
        print(f"p99 latency: {np.percentile(latencies, 99):.2f} ms")
        print(f"Throughput: {len(latencies) / (sum(latencies)/1000):.2f} req/s")
    if failures:
        print(f"Failures: {failures}")


def save_results_json(results, args, filename):
    import json

    latencies = [r[1] for r in results if r[0]]
    failures = [r for r in results if not r[0]]
    summary = {
        "total_requests": len(results),
        "success": len(latencies),
        "failures": len(failures),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else None,
        "median_latency_ms": float(np.median(latencies)) if latencies else None,
        "p99_latency_ms": float(np.percentile(latencies, 99)) if latencies else None,
        "throughput_rps": (
            float(len(latencies) / (sum(latencies) / 1000)) if latencies else None
        ),
        "args": vars(args),
    }
    detailed = [
        {
            "success": r[0],
            "latency_ms": r[1],
            "status_code": r[2],
            "response": r[3],
        }
        for r in results
    ]
    out = {"summary": summary, "details": detailed}
    with open(filename, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {filename}")


# ----------------------
# CLI & Main
# ----------------------


def main():
    parser = argparse.ArgumentParser(description="Yalis Benchmark Script")
    parser.add_argument(
        "--dataset-name", type=str, choices=["random", "sharegpt"], required=True
    )
    parser.add_argument(
        "--dataset-path", type=str, help="Path to ShareGPT dataset (for sharegpt)"
    )
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--model", type=str, default="yalis-model")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--endpoint", type=str, default="/v1/chat/completions")
    parser.add_argument("--request-rate", type=float, default=float("inf"))
    parser.add_argument("--burstiness", type=float, default=1.0)
    parser.add_argument("--max-concurrency", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save-result",
        type=str,
        default=None,
        help="Path to save results as JSON (optional)",
    )
    args = parser.parse_args()

    dataset = get_dataset(args.dataset_name, args)
    samples = dataset.sample(args.num_prompts)

    results = asyncio.run(run_benchmark(args, samples))
    print_stats(results)
    if args.save_result:
        save_results_json(results, args, args.save_result)


if __name__ == "__main__":
    main()
