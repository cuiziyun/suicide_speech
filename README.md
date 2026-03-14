# Suicide Speech

## Usage

Environment is `Python 3.10.0`, with dependencies installed with:
```bash
pip install -r requirements.txt
```

## Components

The repository consists of the following components:

(1) Preprocess

Speech preprocess includes voice activity detection (VAD) and automatic speech recognition (ASR).

- `preprocess/transcribe_para.py`: performs VAD and ASR.
- `preprocess/clip_audio.py`: removes pauses between utterances.
- `preprocess/audio_augment.sh`: augment audio by changing speed.

(2) Whisper Finetune

The Whisper-based acoustic model can be fine-tuned using:
```bash
bash whisper-train/whisper_search.sh
```
After fine-tuning, speech features can be extracted with:
```bash
whisper-train/get_fea_ft.py
```
These features can be used for downstream classification tasks.

(3) LLM Finetune

Text-based models can be trained using:
```bash
llm/search.sh
```
Feature extraction is performed with:
```bash
llm/get_fea.py
```

(4) Concat Fusion

After extracting speech and text features, feature-level concatenation can be used for multimodal classification.
```bash
combine-train/search.sh
```

(5) In-Context Fusion

An alternative fusion strategy integrates Whisper features within the LLM training framework.
```bash
llm/joint_train.sh
```

(6) Adaptation for App Data

Adaptation procedures for application data are located in the app-data directory:
- `app-data/preprocess`: data filtering and preprocessing
- `app-data/adapt`: model training for domain adaptation

**Note**: All paths in the scripts should be configured according to the local directory structure before execution.