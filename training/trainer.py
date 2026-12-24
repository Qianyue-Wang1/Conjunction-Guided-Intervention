"""Project-local adaptation of the generation step in TRL GRPOTrainer."""
from copy import deepcopy
from unittest.mock import patch

import torch
from torch.nn.utils.rnn import pad_sequence
from trl import GRPOTrainer

from feedback import judge
from rollout import rollout


class InteractiveGRPOTrainer(GRPOTrainer):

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
                prompt = input_ids[i]
                if attention_mask is not None:
                    prompt = prompt[attention_mask[i].bool()]

                def sample(sequence):
                    ids = prompt.new_tensor([sequence])
                    config = deepcopy(generation_config or self.generation_config)
                    config.max_new_tokens = self.max_completion_length
                    config.stop_strings = self.interaction["stop_strings"]
                    output = generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      generation_config=config, tokenizer=tokenizer)
                    tokens = output[0, ids.shape[1]:].tolist()
                    return tokens, bool(tokens and tokens[-1] == tokenizer.eos_token_id)

                tokens = rollout(
                    question, prompt.tolist(), sample,
                    lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                    lambda text: tokenizer.encode(text, add_special_tokens=False),
                    lambda q, text: judge(q, text, self.interaction),
                    self.interaction,
                )
                rows.append(prompt.new_tensor(tokens))
            padded = pad_sequence(rows, batch_first=True, padding_value=tokenizer.eos_token_id)
            return torch.cat((input_ids, padded), dim=1)

        with patch.object(model, "generate", interactive):
            result = super()._generate_and_score_completions(inputs)
        if not called:
            raise RuntimeError("TRL bypassed interactive generation. Check the pinned version.")
        return result
