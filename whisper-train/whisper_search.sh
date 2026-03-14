# bin/bash


task_list="00 03 04 05 06 07 08 09 10"
lr_list="1e-5 3e-5"

label="si_label"

for task in $task_list
do
  for lr in $lr_list
  do
    output_dir="results/${label}/${task}/whisper_subout/whisper-ft_lr${lr}"
    if [ ! -d $output_dir ];then
      mkdir -p $output_dir

      CUDA_VISIBLE_DEVICES=3 \
      python whisper-train/whisper_accelerate_train.py \
        --model_path openai/whisper-large-v3 \
        --train_json scp/whisper/${task}/train_data_augment.json \
        --dev_json scp/whisper/${task}/val_data.json \
        --test_json scp/whisper/${task}/test_data.json \
        --output_dir ${output_dir} \
        --label $label \
        --class_num 2 \
        --with_tracking \
        --per_device_train_batch_size 4 \
        --per_device_eval_batch_size 1 \
        --gradient_accumulation_steps 4 \
        --downstream dnn \
        --lora_r 8 \
        --lora_alpha 64 \
        --lora_dropout 0.2 \
        --learning_rate $lr \
        --weight_decay 0.005 \
        --lr_scheduler_type linear \
        --num_warmup_steps 200 \
        --num_train_epochs 10 \
        --seed 224 \
        --checkpointing_steps 50 \
        --logging_steps 5 \
        --evaluation_steps 50 \
        --load_best_model \
        2>&1 | tee -a "${output_dir}/training_terminal_out.txt"
    fi

    rm ${output_dir}/best_checkpoint/optimizer.bin

  done
done
