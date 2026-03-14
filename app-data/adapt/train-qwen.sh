output_dir="app-data/results/whisper+qwen-lora-incon/adapt_eh-transclip_balance_ft"
mkdir -p $output_dir

if [ -e "${output_dir}/prediction.npy" ]; then
    continue
fi

CUDA_VISIBLE_DEVICES=1 \
python app-data/scripts/adapt/train.py \
    --whisper_path openai/whisper-large-v3 \
    --whisper_checkpoint_path app-data/pretrain_models/whisper+qwen_lora_concat/whisper \
    --baichuan_path Qwen/Qwen1.5-7B \
    --baichuan_checkpoint_path app-data/pretrain_models/whisper+qwen_lora_concat/qwen \
    --classify_checkpoint_path app-data/pretrain_models/whisper+qwen_lora_concat/classify/best_model.pth \
    --audio_dir app-data/audio-enh-xy-clip/02 \
    --trans_dir app-data/transcription-enh-xy-clip/02 \
    --train_json app-data/scp/train_data_balance.json \
    --dev_json app-data/scp/dev_data.json \
    --test_json app-data/scp/test_data.json \
    --output_dir $output_dir \
    --learning_rate 3e-5 \
    --num_train_epochs 10 \
    --window_length 30 \
    --step_length 10 \
    --train_batch_size 4 \
    --eval_batch_size 1 \
    --only_first_window \
    --loss_type xent \
    --num_warmup_steps 0 \
    --classify_no_checkpoint \
    --fusion concat \
    > ${output_dir}/train_log.log 2>&1