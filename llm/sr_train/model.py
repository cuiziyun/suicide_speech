from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel


@dataclass
class HeadOutput:
    logits: torch.FloatTensor


class TransformerWithHead(PreTrainedModel):
    """
    This class initializes the linear head to zeros
    """

    def __init__(self, path, linear_probe=False, **kwargs):
        config = AutoConfig.from_pretrained(path, **kwargs)
        super().__init__(config)
        self.num_labels = config.num_labels
        lm = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        # self.lm = lm
        self.model_type = "gpt"
        if 'opt-' in path:
            self.transformer = lm.model.decoder
        elif 'pythia-' in path:
            self.transformer = lm.gpt_neox
        elif 'baichuan' in path or 'Yi-' in path or "Qwen" in path:
            self.transformer = lm.model
        elif 'bert' in path:
            self.transformer = lm.bert
            self.model_type = "bert"
        else:
            self.transformer = lm.transformer
        hidden_size = getattr(config, "n_embd", getattr(config, "hidden_size", None))
        print(hidden_size)
        if 'pythia-' in path:
            self.score = torch.nn.Linear(hidden_size, self.num_labels, bias=False).to(
                lm.embed_out.weight.dtype
            )
        elif 'bert' in path:
            self.score = torch.nn.Linear(hidden_size, self.num_labels, bias=False).to(
                torch.float32
            )
        else:
            self.score = torch.nn.Linear(hidden_size, self.num_labels, bias=False).to(
                lm.lm_head.weight.dtype
            )
        torch.nn.init.normal_(self.score.weight, std=0.0)
        self.linear_probe = linear_probe

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        return cls(name, **kwargs)

    def gradient_checkpointing_enable(self):
        model = self.transformer
        (
            model if hasattr(model, "save_pretrained") else model.module
        )
        # ).gradient_checkpointing_enable()

    def forward(self, 
                input_ids: torch.LongTensor, 
                attention_mask: Optional[torch.Tensor] = None,
                inputs_embeds: Optional[torch.FloatTensor] = None):
        """
        Forward pass of the model with a linear head.

        Parameters:
        input_ids (torch.LongTensor): Input tensor containing the token ids.

        Returns:
        HeadOutput: Output dataclass containing the logits.
        """
        input_lens = (input_ids != 0).sum(dim=-1)
        # if self.model_type == "gpt":
        transformer_outputs = self.transformer(input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds)
        hidden_states = torch.stack(
            [transformer_outputs[0][i, input_lens[i] - 1, :] for i in range(len(input_lens))]
        )
        # hidden_state_save = torch.stack(
        #     [transformer_outputs[0][i, :input_lens[i]-1, :] for i in range(len(input_lens))], dim=0
        # )
        # hidden_states = hidden_state_save.mean(dim=1)
        # hidden_states = torch.stack(
        #     [transformer_outputs[0][i, :input_lens[i]-1, :].mean(dim=-2) for i in range(len(input_lens))], dim=0
        # )
        # elif self.model_type == "bert":
        #     transformer_outputs = self.transformer(input_ids, output_hidden_states=True)
        #     hidden_states = torch.mean(transformer_outputs.last_hidden_states, dim=-2)
        self.score.to(hidden_states.device)
        if self.linear_probe:
            hidden_states = hidden_states.detach()
        logits = self.score(hidden_states)
        return logits, hidden_states
