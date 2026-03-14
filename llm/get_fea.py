import os

import torch
import numpy as np
from transformers.modeling_utils import load_sharded_checkpoint
from peft import PeftConfig, PeftModel
from sklearn import metrics

from sr_train.datasets import tokenize_dataset
from sr_train.model import TransformerWithHead
from sr_train.eval import eval_model_acc
from sr_train.common import get_tokenizer
from datasets import load_dataset

custom_kwargs={
    "trust_remote_code": True,
    # "bf16": torch.cuda.is_bf16_supported(),
    # "fp32": not torch.cuda.is_bf16_supported(),
    # "torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
}

def maybe_load_model(model, save_path):
    if "baichuan" in save_path:
        model_path = os.path.join(save_path, "model_gt/baichuan-inc_Baichuan2-7B-Base")
    elif "qwen1.5" in save_path:
        model_path = os.path.join(save_path, "model_gt/Qwen_Qwen1.5-7B")
    elif "bert" in save_path:
        model_path = os.path.join(save_path, "model_gt/bert-base-chinese")
    if os.path.exists(os.path.join(model_path, "results.pkl")):
        print("loading from", model_path)
        checkpoint_path = os.path.join(model_path, "pytorch_model.bin")
        adapter_path = os.path.join(model_path, "adapter_model.safetensors")
        if os.path.exists(checkpoint_path):
            model.load_state_dict(torch.load(checkpoint_path), strict=False)
        elif os.path.exists(adapter_path):
            model = PeftModel.from_pretrained(model, model_path)
        else:
            try:
                load_sharded_checkpoint(model, model_path)
            except:
                return False
        return True
    return False

def to_batch(x, batch_size):
    for i in range(0, len(x), batch_size):
        yield x[i : i + batch_size]

task_list = []
for i in range(11):
    task_list.append(str(i).zfill(2))
del task_list[6]
del task_list[5]
# del task_list[2]
del task_list[1]
task_list = ["03"]
lr_list = ["3e-6"]

for task in task_list:
    root_path = f"results_subject/sr_label/{task}/qwen1.5/qwen1.5lora_5epoch"
    for dir in os.listdir(root_path):
        save_path = os.path.join(root_path, dir)
        model_local_path = "/mnt/nvme_share/common/LLMs/Qwen1.5-7B"
        # model_local_path = "/mnt/nvme_share/common/LLMs/baichuan2-7b-base"
        model = TransformerWithHead.from_pretrained(
                model_local_path, num_labels=2, linear_probe=False, local_files_only=True, **custom_kwargs
            ).to("cuda:0")
        print(model.device)
        already_trained = maybe_load_model(model, save_path)
        if not already_trained:
            print(f"Don't exist checkpoint in {save_path}")
            continue

        # for task in task_list:

        train_json = f"results_infer/text_data/{task}/train_data.json"
        dev_json = f"results_infer/text_data/{task}/dev_data.json"
        test_json = f"results_infer/text_data/{task}/test_data.json"

        tokenizer = get_tokenizer(model_local_path)
        datasets = load_dataset('json', data_files={'train': train_json, "dev": dev_json, "test": test_json})


        model.eval()

        embedding_dic = {}
        pred_result = []
        true_result = []
        with torch.no_grad():
            for split in datasets:
                dataset = tokenize_dataset(datasets[split], tokenizer, max_ctx=512)
                for batch in to_batch(dataset, 1):
                    print(batch["id"][0])
                    # pad input_ids to common length
                    input_ids = torch.nn.utils.rnn.pad_sequence(
                        [torch.tensor(ex) for ex in batch["input_ids"]], batch_first=True
                    ).to(model.device if hasattr(model, "device") else "cpu")
                    pred, embeddings = model(input_ids)
                    embedding_dic[batch["id"][0]] = embeddings.detach().cpu()
                    print(embeddings.shape)
                    # if split == "test":
                    #     pred_result.append(torch.argmax(pred, dim=-1).detach().cpu())
                    #     true_result.append(batch["label"][0])

        print(len(embedding_dic))
        # print(metrics.classification_report(true_result, pred_result))
        np.save(os.path.join(save_path, f'text-embedding-{task}.npy'), embedding_dic)
        # np.save('/mnt/nvme_share/cuizy/SA-detection/feature/baichuan2.npy', embedding_dic)