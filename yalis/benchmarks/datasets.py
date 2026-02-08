"""
Yalis Benchmark Datasets
-----------------------
Dataset sampling logic for benchmarking Yalis, inspired by vLLM's datasets.py.
Supports random, sharegpt, and extensible to other datasets.
"""

import json
import random
import numpy as np
import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger("yalis.benchmarks.datasets")
logging.basicConfig(level=logging.INFO)


@dataclass
class SampleRequest:
    prompt: str
    prompt_len: int
    expected_output_len: int
    request_id: Optional[str] = None


class RandomDataset:
    def __init__(self, input_len=1024, output_len=128, seed=0):
        self.input_len = input_len
        self.output_len = output_len
        self.rng = np.random.default_rng(seed)

    def sample(self, num_requests: int) -> List[SampleRequest]:
        requests = []
        for i in range(num_requests):
            prompt = self._generate_random_prompt(self.input_len)
            requests.append(
                SampleRequest(
                    prompt=prompt,
                    prompt_len=self.input_len,
                    expected_output_len=self.output_len,
                    request_id=f"random-{i}",
                )
            )
        return requests

    def _generate_random_prompt(self, length: int) -> str:
        return "".join(
            self.rng.choice(list("abcdefghijklmnopqrstuvwxyz "), size=length)
        )


class ShareGPTDataset:
    def __init__(self, path: str, seed=0):
        self.path = path
        self.rng = random.Random(seed)
        self.data = self._load_data()

    def _load_data(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load ShareGPT dataset from {self.path}: {e}")
            raise
        filtered = [
            conv
            for conv in data
            if any(turn.get("from") == "human" for turn in conv.get("conversations", []))
        ]
        if not filtered:
            logger.warning(
                f"No valid conversations with human turns found in {self.path}"
            )
        return filtered

    def sample(self, num_requests: int) -> List[SampleRequest]:
        if not self.data:
            logger.error(f"No data loaded for ShareGPT dataset from {self.path}")
            return []
        try:
            samples = self.rng.sample(self.data, k=min(num_requests, len(self.data)))
        except Exception as e:
            logger.error(f"Failed to sample from ShareGPT dataset: {e}")
            return []
        requests = []
        for i, conv in enumerate(samples):
            human_turns = [
                turn
                for turn in conv.get("conversations", [])
                if turn.get("from") == "human"
            ]
            if not human_turns:
                logger.warning(f"Conversation {i} has no human turns. Skipping.")
                continue
            prompt = human_turns[0].get("value", "")
            if not prompt:
                logger.warning(f"Conversation {i} human turn has empty value. Skipping.")
                continue
            requests.append(
                SampleRequest(
                    prompt=prompt,
                    prompt_len=len(prompt.split()),
                    expected_output_len=128,
                    request_id=f"sharegpt-{i}",
                )
            )
        if not requests:
            logger.error(
                f"No valid requests generated from ShareGPT dataset {self.path}"
            )
        return requests


# TODO: Add more dataset classes (Sonnet, HF, etc.) as needed, following vLLM's structure.


def get_dataset(name, args):
    if name == "random":
        return RandomDataset(seed=args.seed)
    elif name == "sharegpt":
        return ShareGPTDataset(args.dataset_path, seed=args.seed)
    # TODO: Add more dataset options here
    else:
        raise ValueError(f"Unsupported dataset: {name}")
