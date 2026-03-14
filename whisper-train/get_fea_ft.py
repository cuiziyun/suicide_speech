import os
import math
import argparse

import torch
import torchaudio
import numpy as np
import transformers
from transformers import (
    SchedulerType,
    WhisperProcessor,
    get_scheduler,
    set_seed,
)
from whisper_model import WhisperWrapper
from peft import LoraConfig, PeftModel, get_peft_model, PeftConfig

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default="/mnt/nvme_share/cuizy/models/whisper-large-v3",
    )
    parser.add_argument("--use_conv_output", action="store_true")
    parser.add_argument("--weighted_layer", action="store_true")
    parser.add_argument(
        "--seed", type=int, default=None, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--downstream",
        type=str,
        choices=['dnn', 'cnn', 'rnn'],
        default='dnn',
        help="Which type of downstream model will be used."
    )
    parser.add_argument(
        "--hidden_dim", default=256,
    )
    parser.add_argument(
        "--class_num", default=2,
    )
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)

    args = parser.parse_args()
    return args

device = "cuda"
window_length = 30
step_length = 10
task_list = []
for i in range(0, 11):
    task_list.append(str(i).zfill(2))
# del task_list[2]
del task_list[1]
task_list = ["02"]

for task in task_list:
    path_root = f"results_subject/si_label/{task}/whisper_subout"
    for exp in os.listdir(path_root):
        print(exp)
        ft_model_path = os.path.join(path_root, exp)
        if not os.path.isdir(ft_model_path):
            continue
        if os.path.exists(os.path.join(ft_model_path, "embedding.npy")):
            continue
        if not os.path.exists(os.path.join(ft_model_path, "best_checkpoint")):
            continue

        args = parse_args()
        model = WhisperWrapper(args)
        # model = PeftModel.from_pretrained(model, os.path.join(peft_model_path, "best_checkpoint"))
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
            modules_to_save=["out_layer"],
            lora_dropout=args.lora_dropout,
        )
        if "lora" in ft_model_path:
            model = get_peft_model(model, lora_config)
        
        model.load_state_dict(torch.load(os.path.join(ft_model_path, "best_checkpoint/pytorch_model.bin")))
        model.eval()
        model.to(device)
        processor = WhisperProcessor.from_pretrained(args.model_path)

        wav_dir = f"audio/{task}"
        age_dic = np.load('label/age.npy', allow_pickle=True).item()
        mental_dic = np.load('label/gender.npy', allow_pickle=True).item()
        fea_dic = {}
        with torch.no_grad():
            for wav_file in os.listdir(wav_dir):
                wav_id = wav_file.split('.')[0]
                print(wav_id)
                temp = wav_id.split('-')
                speaker_id = "{}-{}-{}".format(temp[0], temp[1], temp[2])
                if speaker_id not in age_dic:
                    continue
                age = age_dic[speaker_id]
                mental = mental_dic[speaker_id]
                wav, sr = torchaudio.load(os.path.join(wav_dir, wav_file))
                wav = torch.mean(wav, dim=0)
                wav_sec = len(wav) / 16000
                window_num = math.ceil((wav_sec - (window_length - step_length)) / step_length) - 1
                # window_num = math.ceil(wav_sec / 30)
                if window_num <= 1:
                    start = 0
                    end = len(wav)
                    input_feature = processor.feature_extractor(
                        wav, sampling_rate=sr, return_tensors="pt"
                        ).input_features[0]
                    input_feature = torch.unsqueeze(input_feature, dim=0)
                    batch = {
                        "input_features": input_feature.to(device),
                        "task_id": torch.Tensor([2]).to(torch.int64).to(device),
                        "speaker_id": torch.Tensor([0]).to(torch.int64).to(device),
                        "age": torch.Tensor([age]).to(device),
                        "mental": torch.Tensor([mental]).to(device),
                        "length": torch.Tensor([end-start]).to(torch.int64).to(device),
                        # "decoder_input_ids": torch.Tensor([[1, 1]]).to(torch.int64).to(device),
                    }
                    # pred, embedding = model(features=batch["input_features"], length=batch["length"], decoder_input_ids=batch["decoder_input_ids"])
                    pred, embedding, _ = model(features=batch["input_features"], length=batch["length"], speaker_id=batch["speaker_id"])
                    # print(embedding.shape) 
                    # fea_dic[wav_id] = embedding.view(1, -1)
                    num_elements_to_keep = (embedding.size(1) // 100) * 100
                    x_trimmed = embedding[:, :num_elements_to_keep, :]
                    x_reshaped = x_trimmed.view(1, 15, 100, 1280)
                    x_pooled = x_reshaped.mean(dim=2)
                    fea_dic[wav_id] = x_pooled
                else:
                    for i in range(window_num):
                        start = i*step_length*16000
                        end = (i*step_length+window_length)*16000
                        wav_input = wav[start:end]
                        # start = i*30*16000
                        # end = (i+1)*30*16000
                        wav_input = wav[start:end] if i + 1 != window_num else wav[start:-1]
                        input_feature = processor.feature_extractor(
                            wav_input, sampling_rate=sr, return_tensors="pt"
                            ).input_features[0]
                        input_feature = torch.unsqueeze(input_feature, dim=0)
                        batch = {
                            "input_features": input_feature.to(device),
                            "task_id": torch.Tensor([2]).to(torch.int64).to(device),
                            "speaker_id": torch.Tensor([0]).to(torch.int64).to(device),
                            "age": torch.Tensor([age]).to(device),
                            "mental": torch.Tensor([mental]).to(device),
                            "length": torch.Tensor([end-start]).to(torch.int64).to(device),
                            # "decoder_input_ids": torch.Tensor([[1, 1]]).to(torch.int64).to(device),
                        }
                        # pred, embedding = model(features=batch["input_features"], length=batch["length"], decoder_input_ids=batch["decoder_input_ids"])
                        pred, embedding, _ = model(features=batch["input_features"], length=batch["length"], speaker_id=batch["speaker_id"])
                        # embedding = embedding.view(1, -1)
                        # if i == 0:
                        #     temp_fea = embedding
                        # else:
                        #     temp_fea = torch.concat((temp_fea, embedding), dim=0)
                        num_elements_to_keep = (embedding.size(1) // 100) * 100
                        x_trimmed = embedding[:, :num_elements_to_keep, :]
                        x_reshaped = x_trimmed.view(1, 15, -1, 1280)
                        x_pooled = x_reshaped.mean(dim=-2)
                        if i == 0:
                            temp_fea = x_pooled
                        else:
                            temp_fea = torch.concat((temp_fea, x_pooled), dim=0)

                    # print(temp_fea.shape)
                    fea_dic[wav_id] = torch.mean(temp_fea, dim=0, keepdim=True)
                    # fea_dic[wav_id] = temp_fea
                print(fea_dic[wav_id].shape)

        np.save(os.path.join(ft_model_path, "embedding.npy"), fea_dic)
        # np.save(f"results_infer/sr_label/whisper/whisper-embedding-{task}.npy", fea_dic)