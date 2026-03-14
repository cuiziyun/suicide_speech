import torch
import numpy as np
import math

from torch import nn
from torch.nn import functional as F

class ConcatModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.mode = args.mode
        self.speech_fc = nn.Linear(args.speech_input_dim, args.hidden_dim)
        self.text_fc = nn.Linear(args.text_input_dim, args.hidden_dim)
        # self.speaker_fc = nn.Linear(args.speaker_input_dim, int(args.hidden_dim/4))
        self.ds_fc = nn.LazyLinear(args.ds_hidden_dim)

        self.out_layer = nn.Sequential(
            nn.LazyLinear(args.hidden_dim),
            nn.ReLU(),
            nn.Linear(args.hidden_dim, args.hidden_dim),
            nn.ReLU(),
            nn.Linear(args.hidden_dim, args.out_dim)
        )

    def forward(self, speech_feature, text_feature, ds_feature=None):
        speech_feature = self.speech_fc(speech_feature)
        text_feature = self.text_fc(text_feature)

        if self.mode == "s1+t":
            combine_feature = torch.cat((speech_feature, text_feature), dim=-1)
        elif self.mode == "s1":
            combine_feature = speech_feature
        elif self.mode == "t":
            combine_feature = text_feature

        # combine_feature = torch.squeeze(combine_feature)
        combine_feature = F.relu(combine_feature)
        output = self.out_layer(combine_feature)
        return output

