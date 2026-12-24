# coding=utf-8
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reward functions for GRPO training."""

# Adapted for Think-with-me. Preserve the experiment's substring criterion.
import re


def accuracy_reward(completions, solution, **kwargs):
    from math_verify import parse
    scores = []
    for item, gold in zip(completions, solution):
        values = parse(gold, extraction_mode="first_match")
        scores.append(float(any(str(v) in item[0]["content"] for v in values)) if values else None)
    return scores


def format_reward(completions, **kwargs):
    pattern = r"^.*?<reasoning_feedback>.*?</reasoning_feedback>.*?\n</think>\n.*?$"
    return [float(bool(re.match(pattern, item[0]["content"], re.S | re.M))) for item in completions]



def length_reward(completions, solution, **kwargs):
    texts = [item[0]["content"] for item in completions]
    lengths = [len(text) for text in texts]
    low, high = min(lengths), max(lengths)
    if low == high:
        return [0.0] * len(texts)
    rewards = []
    for text, correct in zip(texts, accuracy_reward(completions, solution)):
        score = 0.5 - (len(text) - low) / (high - low)
        rewards.append(score if correct else min(0.0, score))
    return rewards
