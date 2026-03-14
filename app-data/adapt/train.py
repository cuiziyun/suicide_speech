import os
import json
import argparse
import gc
import math

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from transformers import (
    SchedulerType,
    AutoFeatureExtractor,
    get_scheduler,
    set_seed,
    AutoTokenizer,
    AutoProcessor
)
from transformers.modeling_utils import load_sharded_checkpoint
from tqdm import tqdm
from peft import LoraConfig, PeftModel, get_peft_model, cast_mixed_precision_params

from metric import Metrics
from model import ConcatWrapper, IncontextWrapper
from dataset import SuicideDataset, collate_fn
from loss import FocalLoss

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--whisper_path", type=str, default="/mnt/nvme_share/cuizy/models/whisper-large-v3")
    parser.add_argument("--whisper_checkpoint_path", type=str, default="/ssd/cuizy/SA-detection/infer/models/class-2/whisper/pytorch_model.bin")
    parser.add_argument("--baichuan_path", type=str, default="/mnt/nvme_share/common/LLMs/baichuan2-7b-base")
    parser.add_argument("--baichuan_checkpoint_path", type=str, default="/ssd/cuizy/SA-detection/infer/models/class-2/baichuan")
    parser.add_argument("--classify_checkpoint_path", type=str, default="/ssd/cuizy/SA-detection/infer/models/class-2/classify/best_model.pth")
    parser.add_argument("--audio_dir", type=str, default="/ssd/cuizy/SA-detection/app-data/audio-clip/02")
    parser.add_argument("--trans_dir", type=str, default="/ssd/cuizy/SA-detection/app-data/transcription/02")
    parser.add_argument("--train_json", type=str, default="data/train_data.json")
    parser.add_argument("--dev_json", type=str, default="data/dev_data.json")
    parser.add_argument("--test_json", type=str, default="data/test_data.json")
    parser.add_argument("--output_dir", type=str, default="/ssd/cuizy/SA-detection/app-data/results/02-adapt/test")

    parser.add_argument("--num_class", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=8, help="Batch size (per device) for the training dataloader.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--eval_batch_size", type=int, default=8, help="Batch size (per device) for the evaluation dataloader.")
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-3, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=10, help="Total number of training epochs")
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
        default=0,
        help="Number of steps for the warmup in the lr scheduler.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="A seed for reproducible training."
    )
    parser.add_argument("--only_first_window", action="store_true", help="Whether to only use first (window_length) seconds")
    parser.add_argument("--window_length", type=int, default=30, help="Window length (in second)")
    parser.add_argument("--step_length", type=int, default=10, help="Step length (in second)")

    parser.add_argument("--loss_type", type=str, default="xent", choices=["xent", "focal"])
    parser.add_argument("--weighted_loss", action="store_true", help="Whether to add class weight for loss")
    parser.add_argument("--confusion_matrix_loss", action="store_true")
    parser.add_argument("--alpha_aux", default=1, type=float)

    parser.add_argument("--whisper_no_checkpoint", action="store_true", help="Don't load whisper checkpoint")
    parser.add_argument("--baichuan_no_checkpoint", action="store_true", help="Don't load baichuan checkpoint")
    parser.add_argument("--classify_no_checkpoint", action="store_true", help="Don't load classify checkpoint")
    parser.add_argument("--full_finetune", action="store_true", help="Full finetune instead of use lora")
    parser.add_argument("--fusion", type=str, default="concat", choices=["concat", "incontext"])

    parser.add_argument("--n_sample", type=int, default=0, help="Number of sample used for training")

    args = parser.parse_args()
    return args

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_num = torch.cuda.device_count()
    args = parse_args()
    if args.seed is not None:
        set_seed(args.seed)
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)
    writer = SummaryWriter(os.path.join(args.output_dir, "tensorboard"))
    with open(os.path.join(args.output_dir, 'model_config.json'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)
    os.system("cp {} {}".format("scripts/adapt/train.py", os.path.join(args.output_dir, "train.py")))
    os.system("cp {} {}".format("scripts/adapt/model.py", os.path.join(args.output_dir, "model.py")))
    os.system("cp {} {}".format("scripts/adapt/dataset.py", os.path.join(args.output_dir, "dataset.py")))

    processor = AutoProcessor.from_pretrained(args.whisper_path)
    tokenizer = AutoTokenizer.from_pretrained(args.baichuan_path, trust_remote_code=True, use_fast=False, local_files_only=True)
    train_dataset = SuicideDataset(args.train_json, processor=processor, tokenizer=tokenizer, args=args)
    dev_dataset = SuicideDataset(args.dev_json, processor=processor, tokenizer=tokenizer, args=args)
    test_dataset = SuicideDataset(args.test_json, processor=processor, tokenizer=tokenizer, args=args)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    if args.fusion == "concat":
        model = ConcatWrapper(
            args=args,
            whisper_path=args.whisper_path,
            whisper_checkpoint_path=args.whisper_checkpoint_path,
            baichuan_path=args.baichuan_path,
            baichuan_checkpoint_path=args.baichuan_checkpoint_path,
            classify_checkpoint_path=args.classify_checkpoint_path,
            num_class=args.num_class,
            device=device
        )
    elif args.fusion == "incontext":
        model = IncontextWrapper(
            args=args,
            whisper_path=args.whisper_path,
            whisper_checkpoint_path=args.whisper_checkpoint_path,
            baichuan_path=args.baichuan_path,
            baichuan_checkpoint_path=args.baichuan_checkpoint_path,
            num_class=args.num_class,
            device=device
        )
    if not args.full_finetune:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["W_pack", "o_proj", "q_proj", "v_proj", "k_proj", "out_proj"],
            modules_to_save=["classify_model"] if args.fusion == "concat" else ["speech_fc", "score"],
            use_dora=True
        )
        model = get_peft_model(model, lora_config)
        cast_mixed_precision_params(model, dtype=torch.bfloat16)
        model.print_trainable_parameters()

    if args.weighted_loss:
        loss_weight = torch.tensor([0.2, 0.8]).to(device)
    else:
        loss_weight = torch.tensor([0.5, 0.5]).to(device)
    if args.loss_type == "xent":
        loss_fn = torch.nn.CrossEntropyLoss(weight=loss_weight)
    elif args.loss_type == "focal":
        loss_fn = FocalLoss(alpha=loss_weight)
    metric = Metrics(num_classes=args.num_class)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    if args.n_sample == 0:
        n_step_per_epoch = len(train_dataloader)
    else:
        n_step_per_epoch = min(len(train_dataloader), round(args.n_sample / args.train_batch_size))
    # num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    num_update_steps_per_epoch = math.ceil(n_step_per_epoch / args.gradient_accumulation_steps)
    max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=max_train_steps,
    )

    global_step = 0
    best_metric = None

    for epoch in range(args.num_train_epochs):
        model.train()
        total_loss = 0
        running_loss = 0
        predictions = []
        references = []
        all_logits = []
        all_labels = []
        for step, batch in enumerate(train_dataloader):
            if step > n_step_per_epoch:
                break

            labels = batch["labels"].to(device)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                logits = model(
                    batch["speech_input_values"].to(device),
                    batch["text_input_ids"].to(device),
                    batch["text_attention_mask"].to(device),
                )
                loss = loss_fn(logits, labels)
                if args.confusion_matrix_loss:
                    cost_matrix = torch.tensor(
                        [[0, 0],
                        [1, 0]]
                    ).to(loss.device)
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                    costs = cost_matrix[labels, :]
                    weighted_losses = -torch.sum(costs * log_probs * probs, dim=-1)
                    loss_aux = torch.mean(weighted_losses)
                    loss += loss_aux * args.alpha_aux

            loss.backward()
            all_logits.extend(logits)
            all_labels.extend(labels)
            total_loss += loss.detach()
            running_loss += loss.detach()

            if global_step % args.gradient_accumulation_steps == 0:
                all_logits = torch.stack(all_logits)
                all_labels = torch.stack(all_labels)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                # progress_bar.update(1)

                predictions.extend(torch.argmax(all_logits, dim=-1).cpu())
                references.extend(all_labels.cpu())
                all_logits = []
                all_labels = []
                writer.add_scalar('train/running_loss', running_loss, global_step=global_step)
                running_loss = 0

        eval_metrics, _ = evaluation_loop(
            model, dev_dataloader, metric, loss_fn, device
        )
        print(f"Valid metrics in step {global_step}: {eval_metrics}")
        writer.add_scalar('valid/loss', eval_metrics["loss"], global_step=epoch)
        writer.add_scalar('valid/accuracy', eval_metrics["accuracy"], global_step=epoch)
        writer.add_scalar('valid/f1', eval_metrics["f1"], global_step=epoch)
        writer.add_scalar('valid/precision', eval_metrics["precision"], global_step=epoch)
        writer.add_scalar('valid/recall', eval_metrics["recall"], global_step=epoch)

        if (best_metric is None) or (eval_metrics["f1"] >= best_metric):
            best_metric = eval_metrics["f1"]
            if not args.full_finetune:
                (model if hasattr(model, "save_pretrained") else model.module).save_pretrained(
                    os.path.join(args.output_dir, "best_checkpoint")
                )
            else: 
                torch.save(model.whisper_feature_model.state_dict(), os.path.join(args.output_dir, "best_checkpoint", "whisper_model.pth"))
                model.baichuan_feature_model.save_pretrained(os.path.join(args.output_dir, "best_checkpoint", "baichuan"))
                torch.save(model.classify_model.state_dict(), os.path.join(args.output_dir, "best_checkpoint", "classify_model.pth"))


        train_metrics = metric.compute(predictions, references)
        # writer.add_scalar('train/loss', total_loss / (global_step / epoch+1))
        writer.add_scalar('train/accuracy', train_metrics["accuracy"], global_step=epoch)
        writer.add_scalar('train/f1', train_metrics["f1"], global_step=epoch)
        writer.add_scalar('train/precision', train_metrics["precision"], global_step=epoch)
        writer.add_scalar('train/recall', train_metrics["recall"], global_step=epoch)

    # (model if hasattr(model, "save_pretrained") else model.module).save_pretrained(
    #     os.path.join(args.output_dir, "last_checkpoint")
    # )

    # model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_checkpoint", "adapter_model.safetensors")))
    if not args.full_finetune:
        model = model.get_base_model()
        model = PeftModel.from_pretrained(model, os.path.join(args.output_dir, "best_checkpoint"))
    else:
        model.whisper_feature_model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_checkpoint", "whisper_model.pth")))
        load_sharded_checkpoint(model.baichuan_feature_model, os.path.join(args.output_dir, "best_checkpoint", "baichuan"))
        model.classify_model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_checkpoint", "classify_model.pth")))
        
    eval_metrics, pred_dic = evaluation_loop(
            model, test_dataloader, metric, loss_fn, device
        )
    print(f"Best checkpoint test metrics: {eval_metrics}")
    with open(os.path.join(args.output_dir, "result.txt"), 'w') as f:
        f.write(f"Best checkpoint test metrics: {eval_metrics}")
    np.save(os.path.join(args.output_dir, "prediction.npy"), pred_dic)


def evaluation_loop(model, dataloader, metric, loss_fn, device):
    model.eval()
    predictions = []
    references = []
    pred_dic = {}
    total_loss = 0
    eval_step = 0
    for n, batch in enumerate(dataloader):
        with torch.no_grad():
            labels = batch["labels"].to(device)
            id = batch["id"]
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                preds = model(
                    batch["speech_input_values"].to(device),
                    batch["text_input_ids"].to(device),
                    batch["text_attention_mask"].to(device),
                )
                total_loss += loss_fn(preds, labels)
            preds = preds.cpu()
            labels = labels.cpu()
            pred_dic[id[0]] = preds.float().numpy()
            predictions.extend(torch.argmax(preds, dim=-1))
            references.extend(labels)
            eval_step += 1
        del batch
        gc.collect()
    model.train()
    eval_metrics = metric.compute(predictions=predictions, references=references)
    eval_metrics.update({"loss": total_loss / eval_step})
    return eval_metrics, pred_dic

if __name__ == "__main__":
    main()