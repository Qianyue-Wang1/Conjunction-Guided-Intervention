"""Bounded feedback loop, independent of the tensor backend."""
from feedback import STOPS


def rollout(question, sample, decode, encode, evaluate, budget, max_feedback):
    tokens = []
    count = 0
    while len(tokens) < budget:
        remaining = budget - len(tokens)
        interactive = count < max_feedback
        segment, ended = sample(tokens, remaining, interactive)
        if not segment or len(segment) > remaining:
            raise RuntimeError("Invalid generated segment length")
        tokens.extend(segment)
        if ended or not interactive or len(tokens) == budget:
            break
        text = decode(segment)
        if not any(marker in text for marker in STOPS):
            raise RuntimeError("Generation stopped without a feedback marker or EOS")
        feedback = encode(evaluate(question, decode(tokens)))
        if len(tokens) + len(feedback) >= budget:
            # Never insert a truncated feedback block.
            count = max_feedback
            continue
        tokens.extend(feedback)
        count += 1
    return tokens
