import os
import json
import math
import copy
import numpy as np

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torchaudio

prompt = "关于自杀的访谈：Q: 你觉得自己是一个怎样的人？\nA: {}"

class SuicideDataset(Dataset):
    def __init__(self, json_file, processor, tokenizer, args):
        super(SuicideDataset, self).__init__()
        self.processor = processor
        self.tokenizer = tokenizer
        self.audio_dir = args.audio_dir
        self.trans_dir = args.trans_dir
        self.window_length_second = args.window_length
        self.step_length_second = args.step_length
        self.only_first_window = args.only_first_window
        self.from_json = json_file
        self.preprocess()

    def preprocess(self):
        self.preprocessed_data = []
        with open(self.from_json) as f:
            metadata_list = json.load(f)
        for sample in metadata_list:
            id = sample["id"]
            audio_path = os.path.join(self.audio_dir, f"{id}-02.wav")
            trans_path = os.path.join(self.trans_dir, f"{id}-02.txt")
            if not os.path.exists(trans_path):
                print("Not exist: ", trans_path)
                continue
            if not os.path.exists(audio_path):
                print("Not exist: ", audio_path)
                continue
            

            with open(trans_path) as f:
                text = f.read().strip()
            sample["text_input_ids"] = self.tokenizer(prompt.format(text), max_length=512, truncation=True, return_tensors="pt")["input_ids"][0]

            audio, sr = torchaudio.load(audio_path)
            audio = torch.mean(audio, dim=0)
            assert sr == 16000
            audio_sec = len(audio) / 16000
            window_num = math.ceil((audio_sec - (self.window_length_second - self.step_length_second)) / self.step_length_second) - 1

            # if only one window
            if window_num <= 0:
                sample["speech_input_values"] = self.processor.feature_extractor(
                    audio, sampling_rate=sr, return_tensors="pt"
                ).input_features[0]
                self.preprocessed_data.append(copy.deepcopy(sample))
                continue
            # more than one window
            if self.only_first_window:
                end = int(self.window_length_second * 16000)
                sample["speech_input_values"] = self.processor.feature_extractor(
                    audio[:end], sampling_rate=sr, return_tensors="pt"
                ).input_features[0]
                self.preprocessed_data.append(copy.deepcopy(sample))
                continue

            for i in range(window_num - 1):
                start = int(i * self.step_length_second * 16000)
                end = int((i * self.step_length_second + self.window_length_second) * 16000)
                sample["speech_input_values"] = self.processor.feature_extractor(
                    audio[start:end], sampling_rate=sr, return_tensors="pt"
                ).input_features[0]
                self.preprocessed_data.append(copy.deepcopy(sample))
            # Last window
            start = int(window_num * self.step_length_second * 16000)
            end = len(audio)
            if (end - start) >= self.step_length_second * 16000:
                sample["speech_input_values"] = self.processor.feature_extractor(
                    audio[start:], sampling_rate=sr, return_tensors="pt"
                ).input_features[0]
                self.preprocessed_data.append(copy.deepcopy(sample))

    def __getitem__(self, index):
        return self.preprocessed_data[index]
    
    def __len__(self):
        return len(self.preprocessed_data)
    

def collate_fn(batch):
    id = [sample["id"] for sample in batch]
    speech_input_values = pad_sequence([sample["speech_input_values"].squeeze() for sample in batch], batch_first=True, padding_value=0)
    text_input_ids = pad_sequence([sample["text_input_ids"].squeeze() for sample in batch], batch_first=True, padding_value=0)
    text_attention_mask = (text_input_ids != 0)
    gender = torch.tensor([sample["gender"] for sample in batch])
    age = torch.tensor([sample["age"] for sample in batch])
    label = torch.tensor([sample["mini_label"] for sample in batch])
    return {
        "id": id,
        "speech_input_values": speech_input_values,
        "text_input_ids": text_input_ids,
        "text_attention_mask": text_attention_mask,
        "genders": gender,
        "ages": age,
        "labels": label
    }
