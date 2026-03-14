#! /bin/bash
# task_list="00 02 03 04 07 08 09 10"
task_list="02"
label="si_label"

for task in $task_list
do
    output_dir="results/${label}/${task}/baichuan/baichuanft_10epoch"
    mkdir -p $output_dir
    CUDA_VISIBLE_DEVICES=0,4 \
    python qwen_train.py \
        --mode default \
        --lr 1e-6 \
        --model_size baichuan-inc/Baichuan2-7B-Base \
        --results_folder $output_dir \
        --train_json text-dataset/${task}/train_data.json \
        --dev_json text-dataset/${task}/dev_data.json \
        --test_json text-dataset/${task}/test_data.json \
        --num_class 2 \
        --target_label $label \
        --gt_epochs 10 \
        --loss_type xent \
        --seed 0 \
        2>&1 | tee -a "${output_dir}/training_terminal_out.txt"
done

