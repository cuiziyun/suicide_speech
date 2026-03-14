import whisper
import torch
import soundfile as sf
import numpy as np
import os
import zhconv

model = whisper.load_model(
    'large-v2', device='cuda:2', download_root='/mnt/nvme_share/cuizy/models/whisper'
)

wav_dir_root = "app-data/audio/"
output_dir_root = "app-data/transcription/"
task_list = []
for i in range(1, 11):
    task_list.append(str(i).zfill(2))

with torch.no_grad():
    for num in task_list:
        wav_dir = wav_dir_root + num + "/"
        output_dir = output_dir_root + num
        if not os.path.isdir(output_dir):
            os.makedirs(output_dir)
        for audio_file in os.listdir(wav_dir):
            ses_id = audio_file.split(".")[0]
            print(ses_id)
            if os.path.isfile(output_dir + "/" + ses_id + ".txt"):
                continue
            wav_file = os.path.join(wav_dir, audio_file)
            audio, sample_rate = sf.read(wav_file, always_2d=True)
            assert sample_rate == 16000
            audio = np.float32(audio[:, 0])
            if len(audio) >= 16000 * 60 * 5:
                continue
            try:
                transcription = model.transcribe(audio, language="Chinese")["text"]
                transcription = zhconv.convert(transcription, 'zh-hans')
                file = open(output_dir + "/" + ses_id + ".txt", "w")
                file.write(str(transcription))
                file.close()
            except:
                with open(output_dir_root + "fail_list.txt", 'a+') as f:
                    f.write(ses_id + '\n')