import os

import pandas as pd
import soundfile as sf
import numpy as np
import librosa

wav_dir_root='audio/'
output_dir_root = 'audio-cliped/'
seg_dir_root = 'segment-short/'

task_list = []
for i in range(11):
    task_list.append(str(i).zfill(2))
del task_list[1]

for task in task_list:
    wav_dir = wav_dir_root + task + '/'
    output_dir = output_dir_root + task + '/'
    seg_dir = seg_dir_root + task + '/'
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    for file in os.listdir(wav_dir):
        is_begin = True
        ses_id = file.split('.')[0]
        print(ses_id)
        if os.path.exists(output_dir+ses_id+".wav"):
            continue
        if not os.path.exists(seg_dir+ses_id+".csv"):
            continue

        wav_file = os.path.join(wav_dir,file)
        src_sig, sample_rate = sf.read(wav_file, always_2d=True) 
        if sample_rate != 16000:
            audio = librosa.resample(y=src_sig[:,0], orig_sr=sample_rate, target_sr=16000)
        else:
            audio = src_sig[:,0]
        if len(audio) >= 16000*60*5:
            continue

        df = pd.read_csv(seg_dir+ses_id+'.csv', delimiter=',', header=0)
        df.columns = ["num", "start", "end", "transcription"]
        df.end = df.end*16
        df.start = df.start*16
        if len(df.num) == 0:
            continue
        for i in range(len(df.num)):
            audio_seg = audio[int(df.start[i]):int(df.end[i])]
            if is_begin:
                audio_clip = audio_seg
                is_begin = False
            else:
                audio_clip = np.concatenate((audio_clip, audio_seg))

        sf.write(output_dir+ses_id+".wav", audio_clip, samplerate=16000)