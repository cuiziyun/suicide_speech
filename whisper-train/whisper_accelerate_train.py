# import debugpy

# # 5678是debugpy服务器监听的端口号，确保这个端口在你的系统上是空闲的
# debugpy.listen(('0.0.0.0', 5679))
# print("⏳ Waiting for debugger to attach...")

# # 让debugpy等待VSCode的调试器连接
# debugpy.wait_for_client()
# print("🚀 Debugger attached!")

import argparse
import gc
import json
import logging
import math
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Union
import torchaudio

# datasets imports
import datasets

# metric imports
import evaluate
import numpy as np
import torch
import transformers

# accelerate imports
from accelerate import Accelerator
from accelerate.logging import get_logger
from datasets import DatasetDict, Dataset

# hf imports
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    SchedulerType,
    WhisperProcessor,
    get_scheduler,
    set_seed,
)
from whisper_model import WhisperWrapper

from loss import FocalLoss
from metric import Metrics

# peft imports
from peft import AdaLoraConfig, LoraConfig, PeftModel, get_peft_model

logger = get_logger(__name__, log_level="INFO")

# def print_gpu_utilization():
#     nvmlInit()
#     handle = nvmlDeviceGetHandleByIndex(2)
#     info = nvmlDeviceGetMemoryInfo(handle)
#     print(f"GPU memory occupied: {info.used//1024**2} MB.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default="openai/whisper-large-v3",
        required=True,
    )
    parser.add_argument(
        "--train_json",
        type=str,
        default="scp/whisper-02/train_data.json",
        required=True,
    )
    parser.add_argument(
        "--dev_json",
        type=str,
        default="scp/whisper-02/dev_data.json",
        required=True,
    )
    parser.add_argument(
        "--test_json",
        type=str,
        default="scp/whisper-02/dev_data.json",
        required=True,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/whisper-02-weight",
        required=True,
    )
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--class_num", type=int, default=2)
    parser.add_argument("--label", type=str, default="sr_label")
    parser.add_argument("--with_tracking", action="store_true")
    parser.add_argument("--dataloader_pin_memory", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=0, help="Number of subprocesses to use for data loading.")
    parser.add_argument("--use_conv_output", action="store_true")
    parser.add_argument("--weighted_layer", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--per_device_train_batch_size", type=int, default=8, help="Batch size (per device) for the training dataloader.")
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--max_train_steps", type=int, default=None, 
                        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
                        )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=[
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
        ],
    )
    parser.add_argument(
        "--num_warmup_steps",
        type=int,
        default=0,
        help="Number of steps for the warmup in the lr scheduler.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.",
    )
    parser.add_argument(
        "--load_best_model",
        action="store_true",
        help="Whether to load the best model at the end of training",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`,'
            ' `"wandb"` and `"comet_ml"`. Use `"all"` (default) to report to all integrations.'
            "Only applicable when `--with_tracking` is passed."
        ),
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=100,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--evaluation_steps",
        type=int,
        default=500,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument(
        "--downstream",
        type=str,
        choices=['dnn', 'cnn', 'rnn'],
        default='dnn',
        help="Which type of downstream model will be used."
    )

    args = parser.parse_args()
    return args


def prepare_dataset_wrapper(processor):
    def prepare_dataset(batch):
        wav, sr = torchaudio.load(batch["wav_path"]) # type: ignore
        wav = torch.mean(wav, dim=0)[batch["start"] : batch["end"]]
        batch["input_features"] = processor.feature_extractor(
            wav, sampling_rate=sr, return_tensors="pt"
        ).input_features[0]
        filename = batch["wav_path"].split("/")[-1]
        batch["speaker_id"] = int(filename.split("-")[0])
        return batch

    def prepare_dataset_eval(batch):
        wav, sr = torchaudio.load(batch["wav_path"]) # type: ignore
        wav = torch.mean(wav, dim=0)[batch["start"] : batch["end"]]
        batch["input_features"] = processor.feature_extractor(
            wav, sampling_rate=sr, return_tensors="pt"
        ).input_features[0]
        filename = batch["wav_path"].split("/")[-1]
        batch["speaker_id"] = 0
        # batch["speaker_id"] = int(filename.split("-")[0])
        return batch

    return prepare_dataset, prepare_dataset_eval


def save_model_hook(models, weights, output_dir):
    for model in models:
        model.save_pretrained(output_dir)
        # make sure to pop weight so that corresponding model is not saved again
        weights.pop()


def load_model_hook(models, input_dir):
    while len(models) > 0:
        model = models.pop()
        # pop models so that they are not loaded again
        PeftModel.from_pretrained(model.base_model.model, input_dir)


@dataclass
class DataCollatorWithPadding:
    processor: Any
    label: str

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        # first treat the audio inputs by simply returning torch tensors
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt", return_attention_mask=True
        )

        batch["labels"] = torch.stack([feature[self.label] for feature in features])
        # batch["sr_score"] = torch.stack([feature["sr_score"] for feature in features])
        batch["speaker_id"] = torch.stack(
            [feature["speaker_id"] for feature in features]
        )
        batch["task_id"] = torch.stack([feature["task_id"] for feature in features])
        batch["length"] = torch.stack([feature["duration"] for feature in features])

        batch["decoder_input_ids"] = torch.stack([torch.Tensor([1, 1]) for feature in features])

        return batch


def get_audio_length_processor(max_input_length):
    def is_audio_in_length_range(length):
        return length < max_input_length

    return is_audio_in_length_range


def evaluation_loop(model, dev_dataloader, metric, loss_fn, device):
    model.eval()
    predictions = []
    references = []
    pred_dic = {}
    total_loss = 0
    eval_step = 0
    for n, batch in enumerate(tqdm(dev_dataloader)):
        with torch.cuda.amp.autocast():
            with torch.no_grad():
                batch.to(device)
                labels = batch["labels"]
                speaker_id = batch["speaker_id"].detach().cpu().numpy()
                preds, _, _ = model(
                    batch["input_features"],
                    batch["task_id"],
                    torch.Tensor([0]).to(torch.int64).to(device),
                    batch["length"],
                    # batch["decoder_input_ids"].to(torch.int64)
                )
                pred_dic["{}-{}".format(speaker_id, eval_step)] = preds
                if metric.num_classes == 1:
                    predictions.extend(preds.cpu())
                else:
                    predictions.extend(torch.argmax(preds, dim=-1).cpu())
                references.extend(labels.cpu())
                total_loss += loss_fn(preds, labels)
                eval_step += 1
            del batch
        gc.collect()
    eval_metrics = metric.compute(predictions=predictions, references=references)
    eval_metrics.update({"loss": total_loss / eval_step})
    return eval_metrics, pred_dic


def main():
    args = parse_args()

    accelerator_kwargs = {
        "gradient_accumulation_steps": args.gradient_accumulation_steps
    }
    if args.with_tracking:
        accelerator_kwargs["log_with"] = args.report_to
        accelerator_kwargs["project_dir"] = args.output_dir
    accelerator = Accelerator(**accelerator_kwargs)
    print(accelerator.device)

    with open(os.path.join(args.output_dir, 'model_config.json'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)
    os.system("cp {} {}".format("script/whisper-train/whisper_accelerate_train.py", os.path.join(args.output_dir, "train.py")))
    os.system("cp {} {}".format("script/whisper-train/whisper_model.py", os.path.join(args.output_dir, "model.py")))

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        filename=os.path.join(args.output_dir, "train.log"),
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    logger.info("Args %s", args)

    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)

    accelerator.wait_for_everyone()

    # print_gpu_utilization()
    # load dataset either in streaming mode or not
    processor = WhisperProcessor.from_pretrained(args.model_path, local_files_only=True)
    prepare_dataset, prepare_dataset_eval = prepare_dataset_wrapper(processor)
    data_collator = DataCollatorWithPadding(processor=processor, label=args.label)

    raw_datasets = DatasetDict()
    if args.debug:
        with open(args.train_json, "r") as f:
            raw_datasets["train"] = Dataset.from_list(json.load(f)[:100])
        with open(args.dev_json, "r") as f:
            raw_datasets["dev"] = Dataset.from_list(json.load(f)[:50])
        with open(args.test_json, "r") as f:
            raw_datasets["test"] = Dataset.from_list(json.load(f)[:50])
    else:
        with open(args.train_json, "r") as f:
            raw_datasets["train"] = Dataset.from_list(json.load(f))
        with open(args.dev_json, "r") as f:
            raw_datasets["dev"] = Dataset.from_list(json.load(f))
        with open(args.test_json, "r") as f:
            raw_datasets["test"] = Dataset.from_list(json.load(f))

    logger.info("Dataset loaded: %s", raw_datasets)
    logger.info(f'{raw_datasets["train"][0]}')

    vectorized_datasets = raw_datasets.map(
        prepare_dataset,
        # remove_columns=list(next(iter(raw_datasets.values())).features),
        num_proc=1,
    ).with_format("torch")

    # get dataloaders
    train_dataloader = DataLoader(
        vectorized_datasets["train"],
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
    )
    dev_dataloader = DataLoader(
        vectorized_datasets["dev"],
        batch_size=args.per_device_eval_batch_size,
        collate_fn=data_collator,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
    )
    test_dataloader = DataLoader(
        vectorized_datasets["test"],
        batch_size=args.per_device_eval_batch_size,
        collate_fn=data_collator,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
    )

    # metric
    # metric = evaluate.combine(["accuracy", "recall", "precision", "f1"])
    metric = Metrics(args.class_num)
    # if args.label == "sr_label" or args.label == "si_label":
    #     target_metric = "accuracy"
    # else:
    # target_metric = "f1"
    if args.class_num == 2:
        target_metric = "accuracy"
    else:
        target_metric = "f1"

    if args.class_num == 1:
        loss_fn = torch.nn.MSELoss()
    elif args.label == "sr_level":
        # weights = torch.tensor([0.08, 0.12, 0.4, 0.4]).cuda()
        # loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        loss_fn = torch.nn.CrossEntropyLoss()
        # alpha = torch.tensor([1, 1, 1, 1]).cuda()
        # alpha = torch.tensor([0.08, 0.12, 0.4, 0.4]).cuda()
        # loss_fn = FocalLoss(gamma=1, alpha=alpha)
        loss_fn_reg = torch.nn.MSELoss()
    elif args.label == "sr_level3":
        alpha = torch.tensor([0.25, 0.25, 0.5]).cuda()
        loss_fn = FocalLoss(gamma=1, alpha=alpha)
        # loss_fn = torch.nn.CrossEntropyLoss()
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    
    # loss_fn = FocalLoss(gamma=1)
    # model
    model = WhisperWrapper(args)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
        # modules_to_save=["speaker_fc", "task_fc", "model_seq", "out_layer", "weights"],
        modules_to_save=["out_layer"],
        lora_dropout=args.lora_dropout,
    )
    if args.use_lora:
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    # print_gpu_utilization()

    # optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    if args.max_train_steps is None:
        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / args.gradient_accumulation_steps
        )
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(
            args.max_train_steps / num_update_steps_per_epoch
        )

    # scheduler
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # Prepare everything with our `accelerator`.
    (
        model,
        optimizer,
        train_dataloader,
        dev_dataloader,
        test_dataloader,
        lr_scheduler,
    ) = accelerator.prepare(
        model,
        optimizer,
        train_dataloader,
        dev_dataloader,
        test_dataloader,
        lr_scheduler,
        device_placement=[True, True, False, False, False, True]
    )
    # print("accelerator prepare")
    # # print_gpu_utilization()
    # accelerator.print(model)

    # Note here that the max steps is adjusted by the accelerator's num_processes
    args.max_train_steps = math.ceil(args.max_train_steps / accelerator.num_processes)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        run_name = f"run-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        experiment_config["lr_scheduler_type"] = experiment_config[
            "lr_scheduler_type"
        ].value
        accelerator.init_trackers("Whisper_PEFT_Fine-Tuning", config=experiment_config)

    # saving and loading checkpoints for resuming training
    # accelerator.register_save_state_pre_hook(save_model_hook)
    # accelerator.register_load_state_pre_hook(load_model_hook)

    total_batch_size = (
        args.per_device_train_batch_size
        * accelerator.num_processes
        * args.gradient_accumulation_steps
    )
    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(
        f"  Instantaneous batch size per device = {args.per_device_train_batch_size}"
    )
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
    )
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(
        range(args.max_train_steps), disable=not accelerator.is_local_main_process
    )
    global_step = 0
    starting_epoch = 0
    best_metric = None
    resume_step = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        accelerator.load_state(args.resume_from_checkpoint)
        path = os.path.basename(args.resume_from_checkpoint)
        training_difference = os.path.splitext(path)[0]
        global_step = resume_step = int(training_difference.replace("step_", ""))
        starting_epoch = resume_step // len(train_dataloader)
        resume_step -= starting_epoch * len(train_dataloader)
        print("global_step", global_step)
        print("resume_step", resume_step)
        output_dir = args.resume_from_checkpoint

    # We need to adjust the progress bar to the current step
    progress_bar.update(global_step)
    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        print("model.train()")
        print(model.backbone_model.device)
        # print_gpu_utilization()
        if args.with_tracking:
            total_loss = 0
            running_loss = 0
        for step, batch in enumerate(
            accelerator.skip_first_batches(train_dataloader, num_batches=resume_step)
        ):
            with accelerator.accumulate(model):
                batch.to(accelerator.device)
                labels = batch["labels"].to(accelerator.device)
                # scores = batch["sr_score"].to(accelerator.device)
                # print(model.backbone_model.device)
                # print(labels.device)
                # print(batch["input_features"].device)
                outputs, _, speaker_pred = model(
                    batch["input_features"],
                    batch["task_id"],
                    batch["speaker_id"],
                    batch["length"],
                    # batch["decoder_input_ids"].to(torch.int64),
                )
                # print(outputs.device)
                # loss = loss_fn(outputs.squeeze(), labels)
                # ce_loss = loss_fn(outputs[:, 0:4], labels)
                # reg_loss = loss_fn(outputs[:, -1], scores)
                speaker_loss = loss_fn(speaker_pred, batch["speaker_id"].to(accelerator.device))
                loss = loss_fn(outputs, labels) + 0.3 * speaker_loss
                # loss = loss_fn(outputs, labels)
                # loss = ce_loss + 0.05 * reg_loss
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()

                optimizer.zero_grad()
                global_step += 1
                progress_bar.update(1)

            if args.with_tracking:
                step_loss = accelerator.reduce(loss.detach().clone()).item()
                total_loss += step_loss
                running_loss += step_loss

            # if global_step % args.checkpointing_steps == 0:
            #     if not global_step / args.checkpointing_steps == 1:
            #         shutil.rmtree(output_dir)
            #     output_dir = os.path.join(args.output_dir, f"step_{global_step}")
            #     accelerator.save_state(output_dir)

            if global_step % args.logging_steps == 0:
                if args.with_tracking:
                    accelerator.log(
                        {"train/running_loss": running_loss / args.logging_steps},
                        step=global_step,
                    )
                    running_loss = 0

            if global_step % args.evaluation_steps == 0:
                eval_metrics, _ = evaluation_loop(
                    model, dev_dataloader, metric, loss_fn, accelerator.device
                )
                if args.with_tracking:
                    logger.info(f"Step {global_step} eval metrics: {eval_metrics}")
                    accelerator.log(eval_metrics, step=global_step)
                if args.class_num == 1:
                    if best_metric is None or eval_metrics["rmse"] < best_metric:
                        best_metric = eval_metrics["rmse"]
                        accelerator.save_state(
                            os.path.join(args.output_dir, "best_checkpoint")
                        )
                else:
                    if best_metric is None or eval_metrics[target_metric] > best_metric:
                        best_metric = eval_metrics[target_metric]
                        accelerator.save_state(
                            os.path.join(args.output_dir, "best_checkpoint")
                        )
                model.train()

            if global_step >= args.max_train_steps:
                break

        if args.with_tracking:
            train_epoch_loss = total_loss / (step + 1)
            logger.info(f"Epoch {epoch} train loss: {train_epoch_loss}")
            accelerator.log({"epoch/train_loss": train_epoch_loss}, step=epoch)

    if args.load_best_model:
        if args.use_lora:
            accelerator.load_state(os.path.join(args.output_dir, "best_checkpoint"))
        else:
            model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_checkpoint/pytorch_model.bin")))
        eval_metrics, pred_dic = evaluation_loop(
            model, test_dataloader, metric, loss_fn, accelerator.device
        )
        np.save(os.path.join(args.output_dir, "prediction.npy"), pred_dic)
        if args.with_tracking:
            logger.info(f"Best checkpoint eval metrics: {eval_metrics}")
            accelerator.log(eval_metrics, step=global_step)

        # eval_metrics, pred_dic = evaluation_loop(
        #     model, train_dataloader, metric, loss_fn, accelerator.device
        # )
        # np.save(os.path.join(args.output_dir, "pred_train.npy"), pred_dic)
        # eval_metrics, pred_dic = evaluation_loop(
        #     model, dev_dataloader, metric, loss_fn, accelerator.device
        # )
        # np.save(os.path.join(args.output_dir, "pred_dev.npy"), pred_dic)


if __name__ == "__main__":
    main()
