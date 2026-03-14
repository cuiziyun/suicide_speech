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

    def __init__(self, path, speech_dim=1280, **kwargs):
        config = AutoConfig.from_pretrained(path, **kwargs)
        super().__init__(config)
        self.num_labels = config.num_labels
        hidden_size = getattr(config, "n_embd", getattr(config, "hidden_size", None))
        print(hidden_size)
        lm = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        self.speech_fc = torch.nn.Linear(speech_dim, out_features=hidden_size).to(
            lm.lm_head.weight.dtype
        ).to(lm.device)
        self.embed = lm.model.embed_tokens
        self.transformer = lm.model.layers
        self.norm = lm.model.norm
        self.score = torch.nn.Linear(hidden_size, self.num_labels, bias=False).to(
            lm.lm_head.weight.dtype
        ).to(lm.device)
        torch.nn.init.normal_(self.score.weight, std=0.0)
        torch.nn.init.normal_(self.speech_fc.weight, std=0.0)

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
                speech_fea: torch.Tensor,
                # attention_mask: Optional[torch.Tensor] = None,
                # inputs_embeds: Optional[torch.FloatTensor] = None
                ):
        """
        Forward pass of the model with a linear head.

        Parameters:
        input_ids (torch.LongTensor): Input tensor containing the token ids.

        Returns:
        HeadOutput: Output dataclass containing the logits.
        """
        input_lens = (input_ids != 0).sum(dim=-1)
        # input_lens += 1
        input_lens += speech_fea.shape[1]
        # print(self.embed.weight.device, self.speech_fc.modules_to_save.default.weight.device, input_ids.device, speech_fea.device) 
        # print(self.embed.weight.dtype, self.speech_fc.modules_to_save.default.weight.dtype, input_ids.dtype, speech_fea.dtype) 
        self.speech_fc.to(speech_fea.device)
        text_embed = self.embed(input_ids)
        # speech_fea.to(text_embed.dtype)
        speech_fea = self.speech_fc(speech_fea.to(text_embed.dtype)).to(text_embed.device)
        # print(self.embed.weight.device, self.speech_fc.modules_to_save.default.weight.device, text_embed.device, speech_fea.device) 
        # print(self.embed.weight.dtype, self.speech_fc.modules_to_save.default.weight.dtype, text_embed.dtype, speech_fea.dtype) 
        # print(speech_fea.shape, text_embed.shape)
        lm_embed = torch.concat((speech_fea, text_embed), dim=1)
        for DecoderLayer in self.transformer:
            lm_embed = DecoderLayer(lm_embed)[0]
        transformer_outputs = self.norm(lm_embed)
        # hidden_states = torch.stack(
        #     [transformer_outputs[0][i, input_lens[i] - 1, :] for i in range(len(input_lens))]
        # )
        hidden_states = torch.stack(
            [transformer_outputs[i, input_lens[i] - 1, :] for i in range(len(input_lens))]
        )
        self.score.to(hidden_states.device)
        logits = self.score(hidden_states)
        return logits, hidden_states

