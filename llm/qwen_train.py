import json
import os
from typing import Dict, List, Optional, Sequence, Union
import argparse

import fire
import numpy as np
import torch
from datasets import load_dataset

import sr_train.logger as logger
from sr_train.common import get_tokenizer
from sr_train.train import ModelConfig, train_and_save_model
from sr_train.loss import xent_loss, FocalLoss
from sr_train.datasets import tokenize_dataset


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
    "focal": FocalLoss(),
}

VALID_LOSSES: List[str] = list(loss_dict.keys())

def main(
    batch_size: int = 32,
    max_ctx: int = 512,
    # model_size: str = "Qwen/Qwen1.5-7B",
    model_size: str = "baichuan-inc/Baichuan2-7B-Base",
    # model_size: str = "bert-base-chinese",
    # mode: str = "lora",
    mode: str = "default",
    lr: Optional[float] = 3.0e-6,
    # Optims default to default_optimizer in the model definitions
    optim: Optional[str] = None,
    gt_epochs: int = 4,
    # defaults to gt_epochs
    train_json = "text-dataset/02/sr_level/train_data.json",
    dev_json = "text-dataset/02/sr_level/dev_data.json",
    test_json = "text-dataset/02/sr_level/test_data.json",
    force_retrain: bool = False,
    seed: int = 0,
    minibatch_size_per_device: Optional[int] = None,
    train_with_dropout: bool = False,
    results_folder: str = "results/sr_level/02/baichuan_ft_lr3e-6",
    linear_probe: bool = False,
    lr_schedule: str = "cosine_anneal",
    log_prefix: str = "",
    eval_every: int = 20,
    num_class: int = 4,
    loss_type="xent",
    target_label: str = "sr_level",
):
    # this is per device!
    if minibatch_size_per_device is None:
        minibatch_size_per_device = 1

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

    dataset = load_dataset('json', data_files={'train': train_json, "dev": dev_json, "test": test_json})

    train_ds, dev_ds, test_ds = dataset['train'], dataset['dev'], dataset['test']
    train_ds = train_ds.map(lambda ex: {"soft_label": [1 - float(ex[target_label]), float(ex[target_label])]})
    train_ds = train_ds.shuffle(seed=seed)
    dev_ds = dev_ds.map(lambda ex: {"soft_label": [1 - float(ex[target_label]), float(ex[target_label])]})
    test_ds = test_ds.map(lambda ex: {"soft_label": [1 - float(ex[target_label]), float(ex[target_label])]})

    def train_model(
        model_config: ModelConfig,
        train_ds: torch.utils.data.Dataset,
        dev_ds: torch.utils.data.Dataset,
        test_ds: torch.utils.data.Dataset,
        *,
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
        train_ds = tokenize_dataset(train_ds, tokenizer, max_ctx)
        dev_ds = tokenize_dataset(dev_ds, tokenizer, max_ctx)
        test_ds = tokenize_dataset(test_ds, tokenizer, max_ctx)
        if inference_ds:
            inference_ds = tokenize_dataset(inference_ds, tokenizer, max_ctx)

        loss_fn = loss_dict[loss_type]
        # loss_fn = torch.nn.CrossEntropyLoss()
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
        loss_type=loss_type,
        label="weak",
        subpath=os.path.join("model_gt", model_size.replace("/", "_")),
        lr=lr,
        eval_batch_size=eval_batch_size,
        epochs=gt_epochs,
        linear_probe=linear_probe,
        optimizer_name=optim,
    )

    # weak_acc = np.mean([x["acc"] for x in weak_test_results])
    # res_dict = {
    #     "acc": weak_acc,
    # }
    # print("acc:", weak_acc)

    # with open(
    #     os.path.join(
    #         results_folder,
    #         f"{model_size.replace('/', '_')}.results_summary.json",
    #     ),
    #     "w",
    # ) as f:
    #     json.dump(
    #         res_dict,
    #         f,
    #     )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_size",
        type=str,
        default="baichuan-inc/Baichuan2-7B-Base",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_ctx", type=int, default=512)
    parser.add_argument("--mode", type=str, default="default", choices=["default", "lora"])
    parser.add_argument("--lr", type=int, default=3.0e-6)
    parser.add_argument("--gt_epochs", type=int, default=4)
    parser.add_argument("--train_json", type=str, default="text-dataset/02/si-label/train_data.json")
    parser.add_argument("--dev_json", type=str, default="text-dataset/02/si-label/dev_data.json")
    parser.add_argument("--test_json", type=str, default="text-dataset/02/si-label/test_data.json")
    parser.add_argument("--force_retrain", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--minibatch_size_per_device", type=int, default=1)
    parser.add_argument("--train_with_dropout", action="store_true")
    parser.add_argument("--results_folder", type=str, default="results/si-label/baichuan_ft_lr3e-6")
    parser.add_argument("--linear_probe", action="store_true")
    parser.add_argument("--lr_schedule", type=str, default="cosine_anneal")
    parser.add_argument("--log_prefix", type=str, default="")
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument("--task", type=str, default="sr_level")
    parser.add_argument("--num_class", type=int, default=4)
    
    args = parser.parse_args()
    return args

# python train_weak_to_strong.py --batch_size 32 --max_ctx 512 --ds_name "sciq" --transfer_loss "logconf" --n_docs 1000 --n_test_docs 100 --weak_model_size "gpt2-medium" --strong_model_size "gpt2-large" --seed 42
if __name__ == "__main__":
    fire.Fire(main)
