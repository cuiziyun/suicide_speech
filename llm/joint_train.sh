#! /bin/bash
seed_list="0 1 2 3 4"
task_list="02"
label="label"
lr_list="1e-5 3e-5 1e-4"

for task in $task_list
do
    for lr in $lr_list
    do
        for seed in $seed_list
        do
            output_dir="results/${label}/${task}/incontext_joint/whisperft_subout+baichuan-lora_test/lr${lr}_10epoch/seed${seed}"
            mkdir -p $output_dir
            CUDA_VISIBLE_DEVICES=5 \
            python script/llm/qwen_joint_train.py \
                --mode lora \
                --lr $lr \
                --model_size baichuan-inc/Baichuan2-7B-Base \
                --speech_file results/label/02/whisper_subout/embedding.npy \
                --results_folder $output_dir \
                --train_json scp/combine/${task}/train_data.json \
                --dev_json scp/combine/${task}/val_data.json \
                --test_json scp/combine/${task}/test_data.json \
                --num_class 2 \
                --target_label $label \
                --seed $seed \
                --gt_epochs 10 \
                --eval_every 20 \
                --loss_type xent \
                2>&1 | tee -a "${output_dir}/training_log.txt"
        done
    done
done