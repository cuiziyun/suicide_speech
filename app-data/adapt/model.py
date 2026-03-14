import os
from dataclasses import dataclass
from typing import Optional
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel, WhisperModel
from transformers.modeling_utils import load_sharded_checkpoint
from peft import PeftModel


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
        if "opt-" in path:
            self.transformer = lm.model.decoder
        elif "pythia-" in path:
            self.transformer = lm.gpt_neox
        elif "baichuan" in path or "Yi-" in path or "Qwen1.5" in path:
            self.transformer = lm.model
        else:
            self.transformer = lm.transformer
        hidden_size = getattr(config, "n_embd", getattr(config, "hidden_size"))
        print(hidden_size)
        if "pythia-" in path:
            self.score = torch.nn.Linear(hidden_size, self.num_labels, bias=False).to(
                lm.embed_out.weight.dtype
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
        (model if hasattr(model, "save_pretrained") else model.module)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ):
        """
        Forward pass of the model with a linear head.

        Parameters:
        input_ids (torch.LongTensor): Input tensor containing the token ids.

        Returns:
        HeadOutput: Output dataclass containing the logits.
        """
        input_lens = (input_ids != 0).sum(dim=-1)
        transformer_outputs = self.transformer(
            input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds
        )
        hidden_states = torch.stack(
            [
                transformer_outputs[0][i, input_lens[i] - 1, :]
                for i in range(len(input_lens))
            ]
        )
        return hidden_states


@lru_cache(maxsize=None)
def mel_filters(device, n_mels: int) -> torch.Tensor:
    """
    load the mel filterbank matrix for projecting STFT into a Mel spectrogram.
    Allows decoupling librosa dependency; saved using:

        np.savez_compressed(
            "mel_filters.npz",
            mel_80=librosa.filters.mel(sr=16000, n_fft=400, n_mels=80),
            mel_128=librosa.filters.mel(sr=16000, n_fft=400, n_mels=128),
        )
    """
    assert n_mels in {80, 128}, f"Unsupported n_mels: {n_mels}"

    filters_path = os.path.join(os.path.dirname(__file__), "assets", "mel_filters.npz")
    with np.load(filters_path, allow_pickle=False) as f:
        return torch.from_numpy(f[f"mel_{n_mels}"]).to(device)


class WhisperWrapper(nn.Module):
    def __init__(self, model_path, hidden_dim=256, class_num=2):
        # config = AutoConfig.from_pretrained(model_path)
        super(WhisperWrapper, self).__init__()
        # super().__init__(config)
        self.backbone_model = WhisperModel.from_pretrained(
            pretrained_model_name_or_path=model_path,
            local_files_only=True,
            output_hidden_states=True,
        )

        # del self.backbone_model.decoder

        self.out_layer = nn.Sequential(
            nn.Linear(1280, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, class_num),
        )

    def forward(self, features, task_id=None, speaker_id=None, length=None):
        if length is not None:
            length = self.get_feat_extract_output_lengths(length.detach().cpu())
            max_len = length.max()

        features = self.backbone_model.encoder(features).last_hidden_state.mean(dim=1)

        return features

    # From huggingface
    def get_feat_extract_output_lengths(self, input_lengths):
        """
        Computes the output length of the convolutional layers
        """
        input_lengths = input_lengths // 160
        input_lengths = (input_lengths - 1) // 2 + 1
        return input_lengths


def prepare_mask(length, shape, dtype):
    mask = torch.zeros(shape, dtype=dtype)
    mask[(torch.arange(mask.shape[0]), length.cpu() - 1)] = 1
    mask = mask.flip([-1]).cumsum(-1).flip([-1]).bool()
    return mask


class ConcatModel(nn.Module):
    def __init__(
        self, speech_input_dim=1280, text_input_dim=4096, hidden_dim=256, out_dim=2
    ):
        super().__init__()
        self.speech_fc = nn.Linear(speech_input_dim, hidden_dim)
        self.text_fc = nn.Linear(text_input_dim, hidden_dim)

        input_dim = int(2 * hidden_dim)

        self.out_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, speech_feature, text_feature):
        speech_feature = self.speech_fc(speech_feature.to(self.speech_fc.weight.device))
        text_feature = self.text_fc(text_feature.to(self.text_fc.weight.device))
        combine_feature = torch.cat((speech_feature, text_feature), dim=-1)
        combine_feature = F.relu(combine_feature)
        output = self.out_layer(combine_feature)
        return output


class ConcatWrapper(nn.Module):
    def __init__(self, 
                 args,
                 whisper_path, 
                 whisper_checkpoint_path, 
                 baichuan_path, 
                 baichuan_checkpoint_path, 
                 classify_checkpoint_path,
                 num_class,
                 device):

        super().__init__()
        print("Loading Whisper Model")
        self.whisper_feature_model = WhisperWrapper(model_path=whisper_path, class_num=num_class).to(device)
        if not args.whisper_no_checkpoint:
            print("Loading Whisper checkpoint")
            if os.path.isdir(whisper_checkpoint_path) and os.path.exists(os.path.join(whisper_checkpoint_path, "adapter_model.bin")):
                del self.whisper_feature_model.out_layer
                self.whisper_feature_model = PeftModel.from_pretrained(self.whisper_feature_model, whisper_checkpoint_path)
                self.whisper_feature_model = self.whisper_feature_model.merge_and_unload()
            else:
                self.whisper_feature_model.load_state_dict(torch.load(whisper_checkpoint_path), strict=False)

        print("Loading Baichuan model")
        print("CUDA Count: ", torch.cuda.device_count())
        self.baichuan_feature_model = TransformerWithHead.from_pretrained(
            baichuan_path,
            num_labels=num_class,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=1 if torch.cuda.device_count() >= 2 else "auto",
        )
        if not args.baichuan_no_checkpoint:
            print("Loading text model checkpoint")
            if os.path.isdir(baichuan_checkpoint_path) and os.path.exists(os.path.join(baichuan_checkpoint_path, "adapter_model.bin")):
                self.baichuan_feature_model = PeftModel.from_pretrained(self.baichuan_feature_model, baichuan_checkpoint_path)
                self.baichuan_feature_model = self.baichuan_feature_model.merge_and_unload()
            else:
                load_sharded_checkpoint(self.baichuan_feature_model, baichuan_checkpoint_path, strict=False)

        self.classify_model = ConcatModel(out_dim=num_class)
        if not args.classify_no_checkpoint:
            print("Loading classify checkpoint")
            self.classify_model.load_state_dict(torch.load(classify_checkpoint_path), strict=False)
        self.classify_model.to(device)

    def forward(self, speech_input_values, text_input_ids, text_attention_mask):
        whisper_feature = self.whisper_feature_model(speech_input_values)
        # whisper_feature = torch.mean(whisper_feature, dim=1)
        text_feature = self.baichuan_feature_model(text_input_ids.to(self.baichuan_feature_model.device), text_attention_mask.to(self.baichuan_feature_model.device))
        output = self.classify_model(whisper_feature, text_feature)
        return output
    
class JointTransformerWithHead(PreTrainedModel):
    """
    This class initializes the linear head to zeros
    """

    def __init__(self, path, speech_dim=1280, **kwargs):
        config = AutoConfig.from_pretrained(path, **kwargs)
        super().__init__(config)
        self.num_labels = config.num_labels
        hidden_size = getattr(config, "n_embd", getattr(config, "hidden_size"))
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
    

class IncontextWrapper(nn.Module):
    def __init__(self, 
                 args,
                 whisper_path, 
                 whisper_checkpoint_path, 
                 baichuan_path, 
                 baichuan_checkpoint_path, 
                 num_class=2,
                 device="cuda"):
        super().__init__()
        self.whisper_feature_model = WhisperWrapper(model_path=whisper_path, class_num=num_class).to(device)
        if not args.whisper_no_checkpoint:
            print("Loading Whisper checkpoint")
            if os.path.isdir(whisper_checkpoint_path) and os.path.exists(os.path.join(whisper_checkpoint_path, "adapter_model.bin")):
                self.whisper_feature_model = PeftModel.from_pretrained(self.whisper_feature_model, whisper_checkpoint_path)
                self.whisper_feature_model = self.whisper_feature_model.merge_and_unload()
            else:
                self.whisper_feature_model.load_state_dict(torch.load(whisper_checkpoint_path), strict=False)

        self.text_model = JointTransformerWithHead.from_pretrained(
            baichuan_path,
            num_labels=num_class,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=1 if torch.cuda.device_count() >= 2 else "auto",
        )
        del self.text_model.speech_fc

        if not args.baichuan_no_checkpoint:
            print("Loading text model checkpoint")
            # if os.path.isdir(baichuan_checkpoint_path) and os.path.exists(os.path.join(baichuan_checkpoint_path, "adapter_model.bin")):
            self.text_model = PeftModel.from_pretrained(self.text_model, baichuan_checkpoint_path)
            self.text_model = self.text_model.merge_and_unload()
        self.text_model.speech_fc = torch.nn.Linear(1280, out_features=4096).to(
                self.text_model.score.weight.dtype
            ).to(self.text_model.score.weight.device)
        torch.nn.init.normal_(self.text_model.speech_fc.weight, std=0.0)

    def forward(self, speech_input_values, text_input_ids, text_attention_mask=None):
        whisper_feature = self.whisper_feature_model(speech_input_values).unsqueeze(1)
        # whisper_feature = torch.mean(whisper_feature, dim=1)
        output, _ = self.text_model(text_input_ids.to(self.text_model.device),whisper_feature.to(self.text_model.device))
        return output