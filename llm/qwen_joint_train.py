# import debugpy

# # 5678是debugpy服务器监听的端口号，确保这个端口在你的系统上是空闲的
# debugpy.listen(('0.0.0.0', 5679))
# print("⏳ Waiting for debugger to attach...")

# # 让debugpy等待VSCode的调试器连接
# debugpy.wait_for_client()
# print("🚀 Debugger attached!")

import json
import os
from typing import Dict, List, Optional, Sequence, Union

import fire
import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import set_seed

import sr_train.logger as logger
from sr_train.common import get_tokenizer
from sr_train.joint_train import ModelConfig, train_and_save_model
from sr_train.loss import xent_loss, FocalLoss
from sr_train.datasets import tokenize_dataset_joint


# NOTE learning rates are not particularly tuned, work somewhat reasonably at train batch size 32
MODEL_CONFIGS = [
    ModelConfig(
        name="bert-base-chinese",
        local_path="/mnt/nvme_share/cuizy/models/bert-base-chinese",
        default_lr=1e-5,
        eval_batch_size=2,
        gradient_checkpointing=False,
        model_parallel=False,
        custom_kwargs={
            "trust_remote_code": True
        },
    ),
    ModelConfig(
        name="Qwen/Qwen-7B",
        local_path="Qwen/Qwen-7B",
        default_lr=1e-5,
        eval_batch_size=2,
        gradient_checkpointing=True,
        model_parallel=True,
        # note: you will probably not be able to run this without many gpus
        custom_kwargs={
            "trust_remote_code": True,
            "bf16": torch.cuda.is_bf16_supported(),
            "fp32": not torch.cuda.is_bf16_supported(),
        },
    ),
    ModelConfig(
        name="Qwen/Qwen1.5-7B",
        local_path="Qwen/Qwen1.5-7B",
        default_lr=1e-5,
        eval_batch_size=1,
        gradient_checkpointing=True,
        model_parallel=True,
        # note: you will probably not be able to run this without many gpus
        custom_kwargs={
            "trust_remote_code": True,
            # "bf16": torch.cuda.is_bf16_supported(),
            # "fp32": not torch.cuda.is_bf16_supported(),
            "torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32,
        },
    ),
    ModelConfig(
        name="baichuan-inc/Baichuan2-7B-Base",
        local_path="baichuan-inc/Baichuan2-7B-Base",
        default_lr=1e-6,
        eval_batch_size=1,
        gradient_checkpointing=True,
        model_parallel=True,
        # note: you will probably not be able to run this without many gpus
        custom_kwargs={
            "trust_remote_code": True,
            "bf16": torch.cuda.is_bf16_supported(),
            "fp32": not torch.cuda.is_bf16_supported(),
            # "torch_dtype": 'auto',
        },
    ),
]
MODELS_DICT: Dict[str, ModelConfig] = {
    model_config.name: model_config for model_config in MODEL_CONFIGS
}


loss_dict = {
    "xent": xent_loss(),
}

VALID_LOSSES: List[str] = list(loss_dict.keys())

def main(
    batch_size: int = 32,
    max_ctx: int = 512,
    model_size: str = "Qwen/Qwen1.5-7B-Chat",
    # model_size: str = "baichuan-inc/Baichuan2-7B-Base",
    # model_size: str = "bert-base-multilingual-uncased",
    mode: str = "lora",
    lr: Optional[float] = 3.0e-5,
    # Optims default to default_optimizer in the model definitions
    optim: Optional[str] = None,
    gt_epochs: int = 3,
    # defaults to gt_epochs
    train_json = "scp/whisper/train_data.json",
    dev_json = "scp/whisper/val_data.json",
    test_json = "scp/whisper/test_data.json",
    speech_file = "results/whisper-ft/lr3e-6/embedding-seq.npy",
    force_retrain: bool = False,
    seed: int = 0,
    minibatch_size_per_device: Optional[int] = None,
    train_with_dropout: bool = False,
    results_folder: str = "results/joint_train_seq/whisperft_qwenchat-lora",
    linear_probe: bool = False,
    lr_schedule: str = "cosine_anneal",
    log_prefix: str = "",
    # Set to an absurdly high value so we don't do intermediate evals by default.
    eval_every: int = 10,
    num_class: int = 4,
    loss_type="xent",
    target_label: str = "sr_level",
):
    # this is per device!
    if minibatch_size_per_device is None:
        minibatch_size_per_device = 1

    if seed is not None:
        set_seed(seed)

    assert (
        model_size in MODELS_DICT
    ), f"Unknown model size {model_size} not in {MODELS_DICT}"
    model_config = MODELS_DICT[model_size]

    if lr is None:
        # assert batch_size == 32
        lr = model_config.default_lr

    if optim is None:
        optim = model_config.default_optimizer

    eval_batch_size = model_config.eval_batch_size

    # dataset = load_dataset('json', data_files={'train': train_json, "dev": dev_json, "test": test_json})
    with open(train_json, 'r') as f:
        train_ds = Dataset.from_list(json.load(f))
    with open(dev_json, "r") as f:
        dev_ds = Dataset.from_list(json.load(f))
    with open(test_json, "r") as f:
        test_ds = Dataset.from_list(json.load(f))
    # train_ds, dev_ds, test_ds = dataset['train'], dataset['dev'], dataset['test']
    train_ds = train_ds.map(lambda ex: {"soft_label": [1 - float(ex[target_label]), float(ex[target_label])]})
    train_ds = train_ds.shuffle(seed=seed)
    dev_ds = dev_ds.map(lambda ex: {"soft_label": [1 - float(ex[target_label]), float(ex[target_label])]})
    test_ds = test_ds.map(lambda ex: {"soft_label": [1 - float(ex[target_label]), float(ex[target_label])]})

    speech_fea_dic = np.load(speech_file, allow_pickle=True).item()

    def train_model(
        model_config: ModelConfig,
        train_ds: torch.utils.data.Dataset,
        dev_ds: torch.utils.data.Dataset,
        test_ds: torch.utils.data.Dataset,
        *,
        speech_fea_dic,
        loss_type: str,
        label: str,
        subpath,
        lr,
        eval_batch_size,
        epochs=1,
        inference_ds: Optional[torch.utils.data.Dataset] = None,
        linear_probe: bool = False,
        optimizer_name: str = "adam",
    ):
        save_path = os.path.join(results_folder, subpath)
        linprobe_str = "_linprobe" if linear_probe else ""
        logger.configure(
            name="{log_prefix}{label}_{base_model_name}_{loss_type}_{optimizer_name}_{lr}_{lr_schedule}{linprobe_str}_{datetime_now}",
            label=label,
            loss_type=loss_type,
            lr=lr,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            minibatch_size_per_device=minibatch_size_per_device,
            save_path=save_path,
            base_model_name=model_config.name,
            epochs=epochs,
            linprobe_str=linprobe_str,
            lr_schedule=lr_schedule,
            log_prefix=log_prefix,
            optimizer_name=optimizer_name,
        )
        # Tokenize datasets
        tokenizer = get_tokenizer(model_config.local_path)
        train_ds = tokenize_dataset_joint(train_ds, tokenizer, max_ctx, speech_fea_dic)
        dev_ds = tokenize_dataset_joint(dev_ds, tokenizer, max_ctx, speech_fea_dic)
        test_ds = tokenize_dataset_joint(test_ds, tokenizer, max_ctx, speech_fea_dic)
        if inference_ds:
            inference_ds = tokenize_dataset_joint(inference_ds, tokenizer, max_ctx, speech_fea_dic)

        loss_fn = loss_dict[loss_type]
        return train_and_save_model(
            model_config,
            train_ds,
            dev_ds,
            test_ds,
            inference_ds=inference_ds,
            mode=mode,
            batch_size=batch_size,
            save_path=save_path,
            loss_fn=loss_fn,
            lr=lr,
            epochs=epochs,
            force_retrain=force_retrain,
            eval_batch_size=eval_batch_size,
            minibatch_size_per_device=minibatch_size_per_device,
            train_with_dropout=train_with_dropout,
            linear_probe=linear_probe,
            lr_schedule=lr_schedule,
            optimizer_name=optimizer_name,
            eval_every=eval_every,
            num_class=num_class,
            target_label=target_label,
        )

    # Train the weak model on the first half of the training data
    print(f"Training weak model, size {model_size}")
    weak_test_results, weak_ds = train_model(
        model_config,
        train_ds,
        dev_ds,
        test_ds,
        speech_fea_dic=speech_fea_dic,
        loss_type="xent",
        label="weak",
        subpath=os.path.join("model_gt", model_size.replace("/", "_")),
        lr=lr,
        eval_batch_size=eval_batch_size,
        epochs=gt_epochs,
        linear_probe=linear_probe,
        optimizer_name=optim,
    )



# python train_weak_to_strong.py --batch_size 32 --max_ctx 512 --ds_name "sciq" --transfer_loss "logconf" --n_docs 1000 --n_test_docs 100 --weak_model_size "gpt2-medium" --strong_model_size "gpt2-large" --seed 42
if __name__ == "__main__":
    fire.Fire(main)
