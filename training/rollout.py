"""Interactive generation from the v2 experiment notes, using unpadded rows."""


def rollout(question, prompt, sample, decode, encode, evaluate, settings):
    boundary = len(prompt)
    sequence = list(prompt)
    while True:
        segment, ended = sample(sequence)
        if not segment:
            raise RuntimeError("Empty generation segment")
        sequence.extend(segment)
        completion = sequence[boundary:]
        if ended or sequence[-1] == 151643:
            return completion
        reasoning = decode(completion)
        if "boxed" in reasoning:
            return completion
        if len(sequence) > settings["sequence_limit"]:
            if boundary >= settings["truncate_to"]:
                raise ValueError("The configured cutoff would remove the entire completion")
            return sequence[boundary:settings["truncate_to"]]

        feedback = evaluate(question, reasoning)
        # v2 re-tokenizes the whole conversation and retains the initial prompt boundary.
        updated = encode(decode(sequence) + feedback)
        if len(updated) <= boundary:
            raise ValueError("Re-encoding removed the completion")
        if "accurate and comprehensive" in feedback:
            return updated[boundary:]
        if len(updated) <= len(sequence) - len(segment):
            raise RuntimeError("Feedback loop made no progress")
        sequence = updated
