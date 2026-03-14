# bin/bash

seed_list="101 224 1024 3047 3407"
mode_list="s1 t s1+t"

task="02"
label="sr_label"

for mode in $mode_list
do
  output_dir_root="results/${label}/${task}/combine/concat/whisperft+baichuanft/lr1e-5/${mode}"
  for seed in $seed_list
  do
    output_dir="${output_dir_root}/seed-${seed}"
    if [ ! -d $output_dir ];then
      mkdir -p $output_dir
    fi
    
    CUDA_VISIBLE_DEVICES=1 \
    python script/combine-train/train.py \
      --speech_file results/${label}/${task}/whisper/whisper-ft/embedding.npy \
      --text_file results/${label}/${task}/baichuan/baichuan-ft/embedding.npy \
      --train_json scp/whisper/${task}/train_data.json \
      --dev_json scp/whisper/${task}/val_data.json \
      --test_json scp/whisper/${task}/test_data.json \
      --num_train_epochs 10 \
      --learning_rate 1.0e-5 \
      --output_dir ${output_dir} \
      --mode ${mode} \
      --seed ${seed} \
      --speech_input_dim 1280 \
      --text_input_dim 4096 \
      --hidden_dim 512 \
      --fusion concat \
      --target_label $label \
      --out_dim 2 \
      --loss_type xent \
      --target_metric accuracy \
      > ${output_dir}/train_log.log 2>&1

  done

done

#  --speech_file results-all/whisper-ed/02_augment-lora/embedding.npy \
# --text_file results/sr_label/${task}/baichuan-ft-lr3e-6/embedding.npy \
# --text_file results/${label}/${task}/baichuan/baichuan-ft-lr3e-6_10epoch_acc/seed2/embedding.npy \