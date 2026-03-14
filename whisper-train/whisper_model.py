import os
import copy
import torch
import numpy as np

from functools import lru_cache

from torch import nn
from torch.nn import functional as F
from transformers import WhisperModel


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
    def __init__(self, args):
        super(WhisperWrapper, self).__init__()
        # 1. We Load the model first with weights
        self.args = args
        self.backbone_model = WhisperModel.from_pretrained(
            pretrained_model_name_or_path=self.args.model_path,
            local_files_only=True,
            output_hidden_states=True,
        )
        self.embed_positions = copy.deepcopy(
            self.backbone_model.encoder.embed_positions.weight
        )
        self.embed_positions.requires_grad = False
        # state_dict = self.backbone_model.state_dict()
        # 2. Read the model config
        self.model_config = self.backbone_model.config
        # self.model_config.lora_rank = args.lora_rank

        # # 3. Config encoder layers with adapter or embedding prompt
        # self.backbone_model.encoder.layers = nn.ModuleList(
        #     [WhisperEncoderLayer(self.model_config) for _ in range(self.model_config.encoder_layers)]
        # )
        # # 4. Load the weights back
        # msg = self.backbone_model.load_state_dict(state_dict, strict=False)
        # # 5. Freeze the weights
        # if self.args.finetune_method == "adapter" or self.args.finetune_method == "adapter_l" or self.args.finetune_method == "embedding_prompt" or self.args.finetune_method == "finetune" or self.args.finetune_method == "lora" or self.args.finetune_method == "combined":
        #     for name, p in self.backbone_model.named_parameters():
        #         if name in msg.missing_keys: p.requires_grad = True
        #         else: p.requires_grad = False
        # self.finetune_method = self.args.finetune_method

        self.speaker_fc = nn.Linear(3200, 32)
        self.task_fc = nn.Linear(11, 16)

        del self.backbone_model.decoder

        # 6. Downstream models
        if args.downstream == 'cnn':
            self.model_seq = nn.Sequential(
                nn.Conv1d(self.model_config.hidden_size, args.hidden_dim, 1, padding=0),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Conv1d(args.hidden_dim, args.hidden_dim, 1, padding=0),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Conv1d(args.hidden_dim, args.hidden_dim, 1, padding=0),
            )
        elif args.downstream == 'rnn':
            encoder_layers = nn.TransformerEncoderLayer(
                d_model=args.hidden_dim, nhead=4, dim_feedforward=args.hidden_dim, dropout=0.2
            )
            self.model_seq = nn.Sequential(
                nn.Linear(self.model_config.hidden_size, args.hidden_dim),
                nn.TransformerEncoder(encoder_layers, num_layers=2),
            )
        elif args.downstream == 'dnn':
            self.model_seq = nn.Linear(self.model_config.hidden_size, args.hidden_dim)
        
        if args.use_conv_output:
            num_layers = (
                self.model_config.num_hidden_layers + 1
            )  # transformer layers + input embeddings
            self.weights = nn.Parameter(torch.ones(num_layers) / num_layers)
        else:
            num_layers = self.model_config.num_hidden_layers
            self.weights = nn.Parameter(torch.ones(num_layers) / num_layers)

        self.out_layer = nn.Sequential(
            nn.Linear(self.model_config.hidden_size, args.hidden_dim),
            nn.ReLU(),
            # nn.Linear(args.hidden_dim + 16 + 16, args.hidden_dim),
            nn.Linear(args.hidden_dim, args.hidden_dim),
            nn.ReLU(),
            nn.Linear(args.hidden_dim, args.class_num),
        )
        self.speaker_out = nn.Linear(self.model_config.hidden_size, 3200)

    def forward(self, features, task_id=None, speaker_id=None, length=None):
        # 2. get length and mask
        if length is not None:
            length = self.get_feat_extract_output_lengths(length.detach().cpu())
            max_len = length.max()
            # Replace positional embeddings
            # self.backbone_model.encoder.embed_positions = self.backbone_model.encoder.embed_positions.from_pretrained(self.embed_positions[:max_len])
        # else:
        #     tmp_length = self.get_feat_extract_output_lengths(len(x[0]))
        #     # Replace positional embeddings
        #     self.backbone_model.encoder.embed_positions = self.backbone_model.encoder.embed_positions.from_pretrained(self.embed_positions[:tmp_length])

        if self.args.weighted_layer:
            # 3. transformer encoding features
            features = self.backbone_model.encoder(
                features, output_hidden_states=True
            ).hidden_states

            # 4. stacked feature
            if self.args.use_conv_output:
                stacked_feature = torch.stack(features, dim=0)
            else:
                stacked_feature = torch.stack(features, dim=0)[1:]

            # 5. Weighted sum
            norm_weights = F.softmax(self.weights, dim=-1)
            features = (stacked_feature * norm_weights.view(-1, 1, 1, 1)).sum(dim=0)

        else:
            features = self.backbone_model.encoder(features).last_hidden_state

        fea_to_save = features

        # 6. Pass the weighted average to point-wise 1D Conv
        # B x T x D
        # if self.args.downstream == 'cnn':
        #     features = features.transpose(1, 2)
        #     features = self.model_seq(features)
        #     features = features.transpose(1, 2)
        # elif self.args.downstream == 'dnn':
        #     features = self.model_seq(features)

        # 7. Pooling
        if length is not None:
            length = length.cuda()
            masks = torch.arange(features.size(1)).expand(
                length.size(0), -1
            ).cuda() < length.unsqueeze(1)
            masks = masks.float()
            features = (features * masks.unsqueeze(-1)).sum(1) / length.unsqueeze(1)
        else:
            features = torch.mean(features, dim=1)

        # Concatante speaker id and task id
        # speaker_one_hot = F.one_hot(speaker_id, num_classes=3200).float()
        # speaker_one_hot = self.speaker_fc(speaker_one_hot)
        # features = torch.cat((features, speaker_one_hot), dim=1)

        # task_one_hot = F.one_hot(task_id, num_classes=11).float()
        # task_one_hot = self.task_fc(task_one_hot)
        # print(features.shape, speaker_one_hot.shape, task_one_hot.shape)
        # features = torch.cat((features, speaker_one_hot, task_one_hot), dim=1)

        # 8. Output predictions
        # B x D
        predicted = self.out_layer(features)
        speaker_pred = self.speaker_out(features)
        return predicted, fea_to_save, speaker_pred

    # From huggingface
    def get_feat_extract_output_lengths(self, input_lengths):
        """
        Computes the output length of the convolutional layers
        """
        input_lengths = input_lengths // 160
        input_lengths = (input_lengths - 1) // 2 + 1
        return input_lengths


def prepare_mask(length, shape, dtype):
    # Modified from huggingface
    mask = torch.zeros(shape, dtype=dtype)
    # these two operations makes sure that all values
    # before the output lengths indices are attended to
    mask[(torch.arange(mask.shape[0]), length.cpu() - 1)] = 1
    mask = mask.flip([-1]).cumsum(-1).flip([-1]).bool()
    return mask


class WhisperWrapperSpeaker(nn.Module):
    def __init__(self, args):
        super(WhisperWrapperSpeaker, self).__init__()
        # 1. We Load the model first with weights
        self.args = args
        self.backbone_model = WhisperModel.from_pretrained(
            pretrained_model_name_or_path=self.args.model_path,
            local_files_only=True,
            output_hidden_states=True,
        )
        self.embed_positions = copy.deepcopy(
            self.backbone_model.encoder.embed_positions.weight
        )
        self.embed_positions.requires_grad = False
        # state_dict = self.backbone_model.state_dict()
        # 2. Read the model config
        self.model_config = self.backbone_model.config
        # self.model_config.lora_rank = args.lora_rank


        self.speaker_fc = nn.Linear(3200, 32)
        self.task_fc = nn.Linear(11, 16)

        del self.backbone_model.decoder

        # 6. Downstream models
        if args.downstream == 'cnn':
            self.model_seq = nn.Sequential(
                nn.Conv1d(self.model_config.hidden_size, args.hidden_dim, 1, padding=0),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Conv1d(args.hidden_dim, args.hidden_dim, 1, padding=0),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Conv1d(args.hidden_dim, args.hidden_dim, 1, padding=0),
            )
        elif args.downstream == 'rnn':
            encoder_layers = nn.TransformerEncoderLayer(
                d_model=args.hidden_dim, nhead=4, dim_feedforward=args.hidden_dim, dropout=0.2
            )
            self.model_seq = nn.Sequential(
                nn.Linear(self.model_config.hidden_size, args.hidden_dim),
                nn.TransformerEncoder(encoder_layers, num_layers=2),
            )
        elif args.downstream == 'dnn':
            self.model_seq = nn.Linear(self.model_config.hidden_size, args.hidden_dim)
        
        if args.use_conv_output:
            num_layers = (
                self.model_config.num_hidden_layers + 1
            )  # transformer layers + input embeddings
            self.weights = nn.Parameter(torch.ones(num_layers) / num_layers)
        else:
            num_layers = self.model_config.num_hidden_layers
            self.weights = nn.Parameter(torch.ones(num_layers) / num_layers)

        self.out_layer = nn.Sequential(
            nn.Linear(self.model_config.hidden_size + 32, args.hidden_dim),
            nn.ReLU(),
            # nn.Linear(args.hidden_dim + 16 + 16, args.hidden_dim),
            nn.Linear(args.hidden_dim, args.hidden_dim),
            nn.ReLU(),
            nn.Linear(args.hidden_dim, args.class_num),
        )

    def forward(self, features, task_id=None, speaker_id=None, length=None):
        # 2. get length and mask
        if length is not None:
            length = self.get_feat_extract_output_lengths(length.detach().cpu())
            max_len = length.max()


        if self.args.weighted_layer:
            # 3. transformer encoding features
            features = self.backbone_model.encoder(
                features, output_hidden_states=True
            ).hidden_states

            # 4. stacked feature
            if self.args.use_conv_output:
                stacked_feature = torch.stack(features, dim=0)
            else:
                stacked_feature = torch.stack(features, dim=0)[1:]

            # 5. Weighted sum
            norm_weights = F.softmax(self.weights, dim=-1)
            features = (stacked_feature * norm_weights.view(-1, 1, 1, 1)).sum(dim=0)

        else:
            features = self.backbone_model.encoder(features).last_hidden_state

        fea_to_save = features

        # 7. Pooling
        if length is not None:
            length = length.cuda()
            masks = torch.arange(features.size(1)).expand(
                length.size(0), -1
            ).cuda() < length.unsqueeze(1)
            masks = masks.float()
            features = (features * masks.unsqueeze(-1)).sum(1) / length.unsqueeze(1)
        else:
            features = torch.mean(features, dim=1)

        # Concatante speaker id and task id
        speaker_one_hot = F.one_hot(speaker_id, num_classes=3200).float()
        speaker_one_hot = self.speaker_fc(speaker_one_hot)
        features = torch.cat((features, speaker_one_hot), dim=1)

        # task_one_hot = F.one_hot(task_id, num_classes=11).float()
        # task_one_hot = self.task_fc(task_one_hot)
        # print(features.shape, speaker_one_hot.shape, task_one_hot.shape)
        # features = torch.cat((features, speaker_one_hot, task_one_hot), dim=1)

        # 8. Output predictions
        # B x D
        predicted = self.out_layer(features)
        # speaker_pred = self.speaker_out(features)
        return predicted, fea_to_save

    # From huggingface
    def get_feat_extract_output_lengths(self, input_lengths):
        """
        Computes the output length of the convolutional layers
        """
        input_lengths = input_lengths // 160
        input_lengths = (input_lengths - 1) // 2 + 1
        return input_lengths