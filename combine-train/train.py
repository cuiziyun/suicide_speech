# import debugpy

# # 5679是debugpy服务器监听的端口号，确保这个端口在你的系统上是空闲的
# debugpy.listen(('0.0.0.0', 5679))
# print("⏳ Waiting for debugger to attach...")

# # 让debugpy等待VSCode的调试器连接
# debugpy.wait_for_client()
# print("🚀 Debugger attached!")

import os
import json
import argparse
import shutil
import math
import gc
from typing import Any, Dict, List, Union
from dataclasses import dataclass

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from datasets import DatasetDict, Dataset, load_dataset
from transformers import (
    SchedulerType,
    WhisperProcessor,
    get_scheduler,
    set_seed,
)
from tqdm import tqdm
from torcheval.metrics.functional import multiclass_confusion_matrix

from metric import Metrics
from combine_model import ConcatModel, BilinearModel, GatedModel, DirectConcatModel
from loss import FocalLoss

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="s1+s2+t")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )
    parser.add_argument(
        "--train_json",
        type=str,
        default="/mnt/nvme_share/cuizy/SA-detection/scp-all/whisper/train_data.json",
    )
    parser.add_argument(
        "--dev_json",
        type=str,
        default="/mnt/nvme_share/cuizy/SA-detection/scp-all/whisper/val_data.json",
    )
    parser.add_argument(
        "--test_json",
        type=str,
        default="/mnt/nvme_share/cuizy/SA-detection/scp-all/whisper/test_data.json",
    )
    parser.add_argument(
        "--speech_file",
        type=str,
        default="/mnt/nvme_share/cuizy/SA-detection/results-all/whisper/age+mental+phq9_augment/embedding.npy",
    )
    parser.add_argument(
        "--text_file",
        type=str,
        default="/mnt/nvme_share/cuizy/SA-detection/results-all/baichuan2/02-lr1e-6/model_gt/baichuan-inc_Baichuan2-7B-Base/embedding.npy",
    )
    parser.add_argument(
        "--speaker_file",
        type=str,
        default="/ssd/cuizy/SA-detection/hand_crafted_feature/ds_02.npy",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/nvme_share/cuizy/SA-detection/results-all/combine/whisper",
    )
    parser.add_argument(
        "--speech_input_dim",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--text_input_dim",
        type=int,
        default=768,
    )
    parser.add_argument(
        "--speaker_input_dim",
        type=int,
        default=192,
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--out_dim",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=32,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=1,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument(
        "--weight_decay", type=float, default=0.05, help="Weight decay to use."
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=10,
        help="Total number of training epochs to perform.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="cosine",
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
        default=100,
        help="Number of steps for the warmup in the lr scheduler.",
    )
    parser.add_argument(
        "--seed", type=int, default=3407, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=1,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--evaluation_steps",
        type=int,
        default=20,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--fusion",
        type=str,
        default="concat",
        choices=["concat", "bilinear", "gated", "direct_concat"],
    )
    parser.add_argument(
        "--target_label",
        type=str,
        default="sr_label"
    )
    parser.add_argument("--speech_only", action="store_true")
    parser.add_argument("--loss_type", type=str, default='xent', choices=["xent", "focal"])
    parser.add_argument("--confusion_matrix_loss", action="store_true")
    parser.add_argument("--alpha_aux", default=1, type=float)
    parser.add_argument("--target_metric", type=str, default="accuracy")
    parser.add_argument("--ds_hidden_dim", default=256, type=int)

    args = parser.parse_args()
    return args

def prepare_dataset_wrapper(speech_fea_dic, text_fea_dic, speaker_fea_dic, target_label, speech_only=False):
    def prepare_dataset(batch):
        batch["bad_sample"] = False
        filename = batch["wav_path"].split("/")[-1]
        id = filename.split(".")[0]
        batch["speaker_id"] = id
        speech_fea = torch.Tensor(speech_fea_dic[id])
        if len(speech_fea.shape) == 3:
            speech_fea = torch.mean(speech_fea, dim=1)
        # speech_fea = torch.mean(speech_fea_dic[id], dim=1)
        # batch["speech_feature"] = torch.squeeze(torch.Tensor(speech_fea_dic[id]))
        # batch["speech_feature"] = torch.squeeze(speech_fea_dic[id]).cpu()
        batch["speech_feature"] = torch.squeeze(speech_fea).cpu()
        if not speech_only:
            batch["text_feature"] = torch.squeeze(text_fea_dic[id].type(torch.float32)).cpu()
        else:
            batch["text_feature"] = torch.rand(size=(1, 4096)).squeeze()
        batch["label"] = batch[target_label]
        # try:
        #     batch["speaker_feature"] = torch.squeeze(torch.tensor(speaker_fea_dic[id]))
        # except:
            # print(id)
        batch["speaker_feature"] = torch.rand(size=(1, 6)).squeeze()
            # batch["bad_sample"] = True
            # return None
        return batch
    
    return prepare_dataset


@dataclass
class DataCollator:

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        batch = {}
        batch["speech_feature"] = torch.stack([feature["speech_feature"] for feature in features]) # type: ignore
        batch["text_feature"] = torch.stack([feature["text_feature"] for feature in features]) # type: ignore
        batch["speaker_feature"] = torch.stack([feature["speaker_feature"] for feature in features]) # type: ignore
        batch["labels"] = torch.stack([feature["label"] for feature in features]) # type: ignore
        # batch["sr_score"] = torch.stack([feature["sr_score"] for feature in features])
        # batch["speaker_id"] = torch.stack(
        #     [feature["speaker_id"] for feature in features] # type: ignore
        # )
        batch["speaker_id"] = [feature["speaker_id"] for feature in features]

        return batch

def evaluation_loop(model, dataloader, metric, loss_fn, device):
    model.eval()
    predictions = []
    references = []
    pred_dic = {}
    total_loss = 0
    eval_step = 0
    for n, batch in enumerate(dataloader):
        with torch.cuda.amp.autocast():
            with torch.no_grad():
                # batch.to(device)
                labels = batch["labels"].to(device)
                # speaker_id = batch["speaker_id"].detach().cpu().numpy()
                speaker_id = batch["speaker_id"][0]
                preds = model(batch["speech_feature"].to(device), batch["text_feature"].to(device), batch["speaker_feature"].to(device))
                # preds = model(batch["speech_feature"].to(device), batch["text_feature"].to(device))
                pred_dic["{}_{}".format(speaker_id, eval_step)] = preds
                # pred_dic[speaker_id] = preds
                preds = preds[:, 0:4]
                total_loss += loss_fn(preds, labels)
                preds = preds.cpu()
                labels = labels.cpu()
                predictions.extend(torch.argmax(preds, dim=-1))
                references.extend(labels)
                eval_step += 1
            del batch
        gc.collect()
    model.train()
    eval_metrics = metric.compute(predictions=predictions, references=references)
    eval_metrics.update({"loss": total_loss / eval_step})
    return eval_metrics, pred_dic


def main():
    args = parse_args()
    print(args)

    if args.seed is not None:
        set_seed(args.seed)

    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)
    writer = SummaryWriter(os.path.join(args.output_dir, "tensorboard"))

    with open(os.path.join(args.output_dir, 'model_config.json'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)
    os.system("cp {} {}".format("/ssd/cuizy/SA-detection/script/combine-train/train.py", os.path.join(args.output_dir, "train.py")))
    os.system("cp {} {}".format("/ssd/cuizy/SA-detection/script/combine-train/combine_model.py", os.path.join(args.output_dir, "model.py")))

    speech_fea_dic = np.load(args.speech_file, allow_pickle=True).item()
    if args.speech_only:
        text_fea_dic = {}
    else:
        text_fea_dic = np.load(args.text_file, allow_pickle=True).item()
    speaker_fea_dic = np.load(args.speaker_file, allow_pickle=True).item()
    prepare_dataset = prepare_dataset_wrapper(speech_fea_dic, text_fea_dic, speaker_fea_dic, args.target_label, speech_only=args.speech_only)
    data_collator = DataCollator()
    raw_datasets = DatasetDict()
    with open(args.train_json, "r") as f:
        raw_datasets["train"] = Dataset.from_list(json.load(f))
    with open(args.dev_json, "r") as f:
        raw_datasets["dev"] = Dataset.from_list(json.load(f))
    with open(args.test_json, "r") as f:
        raw_datasets["test"] = Dataset.from_list(json.load(f))
    # raw_datasets = load_dataset('json', data_files={'train': args.train_json, "dev": args.dev_json, "test": args.test_json})

    vectorized_datasets = raw_datasets.map(
        prepare_dataset,
        # remove_columns=list(next(iter(raw_datasets.values())).features),
        num_proc=1,
    )

    vectorized_datasets = vectorized_datasets.filter(lambda x: x["bad_sample"] is False)
    vectorized_datasets = vectorized_datasets.remove_columns("bad_sample").with_format("torch")

    train_dataloader = DataLoader(
        vectorized_datasets["train"], # type: ignore
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=data_collator,
    )
    dev_dataloader = DataLoader(
        vectorized_datasets["dev"], # type: ignore
        batch_size=args.per_device_eval_batch_size,
        collate_fn=data_collator,
    )
    test_dataloader = DataLoader(
        vectorized_datasets["test"], # type: ignore
        batch_size=args.per_device_eval_batch_size,
        collate_fn=data_collator,
    )

    if args.loss_type == "xent":
        weight = None
    #     if args.target_label == "si_label":
    #         weight = torch.tensor([0.3, 0.7]).to(args.device)
    #     else:
    #         weight = None
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    elif args.loss_type == "focal":
        if args.target_label == "sr_level":
            alpha = torch.tensor([0.08, 0.12, 0.4, 0.4]).to(args.device)
        elif args.target_label == "sr_level3":
            alpha = torch.tensor([0.25, 0.25, 0.5]).to(args.device)
        loss_fn = FocalLoss(gamma=1, alpha=alpha)
    # metric = evaluate.combine(["accuracy", "recall", "precision", "f1"])
    metric = Metrics(num_classes=args.out_dim)

    if args.fusion == "concat":
        model = ConcatModel(args).to(args.device)
    elif args.fusion == "bilinear":
        model = BilinearModel(args).to(args.device)
    elif args.fusion == "gated":
        model = GatedModel(args).to(args.device)
    elif args.fusion == "direct_concat":
        model = DirectConcatModel(args).to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    num_update_steps_per_epoch = len(train_dataloader)
    max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=max_train_steps,
    )

    progress_bar = tqdm(range(max_train_steps))
    global_step = 0
    best_metric = None
    # target_metric = "accuracy" if (args.out_dim == 2) else "f1"
    # target_metric = "f1"
    target_metric = args.target_metric
    
    for epoch in range(args.num_train_epochs):
        model.train()
        total_loss = 0
        running_loss = 0
        predictions = []
        references = []
        for step, batch in enumerate(train_dataloader):
            # batch.to(args.device)
            labels = batch["labels"].to(args.device)
            # scores = batch["sr_score"].to(args.device)
            outputs = model(batch["speech_feature"].to(args.device), batch["text_feature"].to(args.device), batch["speaker_feature"].to(args.device))
            # outputs = model(batch["speech_feature"].to(args.device), batch["text_feature"].to(args.device))
            # ce_loss = loss_fn(outputs[:, 0:4], labels)
            # reg_loss = loss_fn(outputs[:, -1], scores)
            # loss = ce_loss + 0.05 * reg_loss
            loss = loss_fn(outputs, labels)
            if args.confusion_matrix_loss:
                if args.target_label == "sr_level3":
                    cost_matrix = torch.tensor(
                        [[0, 0.3, 1],
                        [0.3, 0, 0.7],
                        [2, 1, 0]]
                    ).to(args.device)
                elif args.target_label == "si_label":
                    cost_matrix = torch.tensor(
                        [[0, 0],
                         [1, 0]]
                    ).to(args.device)
                probs = torch.nn.functional.softmax(outputs, dim=-1)
                log_probs = torch.nn.functional.log_softmax(outputs, dim=-1)
                costs = cost_matrix[labels, :]
                weighted_losses = -torch.sum(costs * log_probs * probs, dim=-1)
                loss_aux = torch.mean(weighted_losses)
                loss += loss_aux * args.alpha_aux
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            optimizer.zero_grad()
            global_step += 1
            progress_bar.update(1)

            total_loss += loss.detach()
            running_loss += loss.detach()
            predictions.extend(torch.argmax(outputs, dim=-1).cpu())
            references.extend(labels.cpu())
            writer.add_scalar('train/running_loss', running_loss, global_step=global_step)
            running_loss = 0

            if global_step % args.evaluation_steps == 0:
                eval_metrics, _ = evaluation_loop(
                    model, dev_dataloader, metric, loss_fn, args.device
                )
                print(f"Valid metrics in step {global_step}: {eval_metrics}")
                writer.add_scalar('valid/loss', eval_metrics["loss"], global_step=global_step)
                writer.add_scalar('valid/accuracy', eval_metrics["accuracy"], global_step=global_step)
                writer.add_scalar('valid/f1', eval_metrics["f1"], global_step=global_step)
                writer.add_scalar('valid/precision', eval_metrics["precision"], global_step=global_step)
                writer.add_scalar('valid/recall', eval_metrics["recall"], global_step=global_step)

                if best_metric is None or eval_metrics[target_metric] >= best_metric:
                    best_metric = eval_metrics[target_metric]
                    torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))

        train_metrics = metric.compute(predictions, references)
        # writer.add_scalar('train/loss', total_loss / (global_step / epoch+1))
        writer.add_scalar('train/accuracy', train_metrics["accuracy"], global_step=epoch)
        writer.add_scalar('train/f1', train_metrics["f1"], global_step=epoch)
        writer.add_scalar('train/precision', train_metrics["precision"], global_step=epoch)
        writer.add_scalar('train/recall', train_metrics["recall"], global_step=epoch)

    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pth")))
    eval_metrics, pred_dic = evaluation_loop(
            model, test_dataloader, metric, loss_fn, args.device
        )
    np.save(os.path.join(args.output_dir, "prediction.npy"), pred_dic)
    print(f"Best checkpoint eval metrics: {eval_metrics}")
    with open(os.path.join(args.output_dir, "result.txt"), 'w') as f:
        f.write(f"Best checkpoint eval metrics: {eval_metrics}")
    # eval_metrics, pred_dic = evaluation_loop(
    #         model, train_dataloader, metric, loss_fn, args.device
    #     )
    # np.save(os.path.join(args.output_dir, "pred_train.npy"), pred_dic)
    # eval_metrics, pred_dic = evaluation_loop(
    #         model, dev_dataloader, metric, loss_fn, args.device
    #     )
    # np.save(os.path.join(args.output_dir, "pred_dev.npy"), pred_dic)

if __name__ == "__main__":
    main()