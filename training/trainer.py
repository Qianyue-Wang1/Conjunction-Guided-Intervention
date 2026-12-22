"""Project-local adaptation of the generation step in TRL GRPOTrainer."""
from copy import deepcopy
from unittest.mock import patch

import torch
from torch.nn.utils.rnn import pad_sequence
from trl import GRPOTrainer

from feedback import judge, STOPS
from rollout import rollout


class InteractiveGRPOTrainer(GRPOTrainer):
    max_feedback = 6

    def _generate_and_score_completions(self, inputs):
        # TRL owns chat templating, log probabilities, grouped rewards and loss.
        # Its non-vLLM path calls generate once on the unwrapped PEFT model.
        model = self.accelerator.unwrap_model(self.model_wrapped)
        generate = model.generate
        tokenizer = self.processing_class
        questions = [example["prompt"][-1]["content"] for example in inputs]
        called = False

        def interactive(input_ids=None, attention_mask=None, generation_config=None, **kwargs):
            nonlocal called
            called = True
            if input_ids is None:
                input_ids = kwargs.pop("inputs")
            if len(input_ids) != len(questions):
                raise RuntimeError("Unexpected TRL generation batch")
            rows = []
            for i, question in enumerate(questions):
                prompt = input_ids[i:i + 1]
                mask = attention_mask[i:i + 1] if attention_mask is not None else torch.ones_like(prompt)

                def sample(prefix, remaining, interactive):
                    ids = torch.cat((prompt, prompt.new_tensor([prefix])), dim=1)
                    attn = torch.cat((mask, mask.new_ones((1, len(prefix)))), dim=1)
                    config = deepcopy(generation_config or self.generation_config)
                    config.max_new_tokens = remaining
                    config.stop_strings = STOPS if interactive else None
                    output = generate(input_ids=ids, attention_mask=attn,
                                      generation_config=config, tokenizer=tokenizer)
                    tokens = output[0, ids.shape[1]:].tolist()
                    eos = config.eos_token_id
                    eos = eos if isinstance(eos, list) else [eos, tokenizer.eos_token_id]
                    return tokens, bool(tokens and tokens[-1] in eos)

                tokens = rollout(
                    question, sample,
                    lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                    lambda text: tokenizer.encode(text, add_special_tokens=False),
                    judge, self.max_completion_length, self.max_feedback,
                )
                rows.append(prompt.new_tensor(tokens))
            padded = pad_sequence(rows, batch_first=True, padding_value=tokenizer.eos_token_id)
            return torch.cat((input_ids, padded), dim=1)

        with patch.object(model, "generate", interactive):
            result = super()._generate_and_score_completions(inputs)
        if not called:
            raise RuntimeError("TRL bypassed interactive generation. Check the pinned version.")
        return result
