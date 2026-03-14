import os
import numpy as np
import json
import soundfile as sf
import math

phq9_label_dic = np.load('label/phq9-label.npy', allow_pickle=True).item()
depression_label_dic = np.load('label/depression-label.npy', allow_pickle=True).item()
sr_label_dic = np.load('label/sr-label.npy', allow_pickle=True).item()
sr_score_dic = np.load('label/sr-score.npy', allow_pickle=True).item()
sr_level_dic = np.load('label/sr-level.npy', allow_pickle=True).item()
si_label_dic = np.load('label/si-label.npy', allow_pickle=True).item()
si_score_dic = np.load('label/si-score.npy', allow_pickle=True).item()

age_dic = np.load('label/age.npy', allow_pickle=True).item()
mental_dic = np.load('label/mental.npy', allow_pickle=True).item()
task_list = []
for i in range(11):
    task_list.append(str(i).zfill(2))
del task_list[1]
subset_path = 'scp'

window_length = 30
step_length = 10

label_name = "nssi-label_0v1v2"
label_dic = np.load(f"label/{label_name}.npy", allow_pickle=True).item()

train_list = []
val_list = []
test_list = []
with open(subset_path+'/val_list.txt', 'r') as f:
    for item in f.readlines():
        val_list.append(item.strip('\n'))
with open(subset_path+'/train_list.txt', 'r') as f:
    for item in f.readlines():
        train_list.append(item.strip('\n'))
with open(subset_path+'/test_list.txt', 'r') as f:
    for item in f.readlines():
        test_list.append(item.strip('\n'))

all_list = train_list + val_list + test_list

for task in task_list:
    train_list_save = []
    val_list_save = []
    test_list_save = []

    wav_list = ['audio/'+task,
                # 'audio-fast/'+task,
                # 'audio-slow/'+task,
                ]
    
    output_path = f'scp/whisper/{task}/{label_name}'
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    number = [0, 0, 0]
    
    for wav_dir in wav_list:
        for wav_file in os.listdir(wav_dir):
            temp = wav_file.split('-')
            id = '{}-{}-{}'.format(temp[0], temp[1], temp[2])
            file_name = wav_file.split('.')[0]
            if id not in all_list:
                continue
            if id not in label_dic:
                continue
            if id not in si_label_dic:
                continue

            label = label_dic[id]

            wav_path = os.path.join(wav_dir,wav_file)
            # print(wav_file)
            audio, sample_rate = sf.read(wav_path, always_2d=True)
            audio = audio[:, 0]
            audio_sec = len(audio) / 16000
            window_num = math.ceil((audio_sec - (window_length - step_length)) / step_length) - 1
            if audio_sec >= 240 or audio_sec <= 4:
                continue

            if id in train_list:
                number[0] += 1
            elif id in val_list:
                number[1] += 1
            elif id in test_list:
                number[2] += 1

            if window_num <= 1:
                key = wav_file.split('.')[0] + '=0'
                start = 0
                end = len(audio)
                temp_dic = {
                    'wav_path': wav_path,
                    'label': label,
                    'start':int(start),
                    'end':int(end),
                    'duration':int(end-start),
                    'task_id': int(task)
                }
                if id in train_list:
                    train_list_save.append(temp_dic)
                elif id in val_list:
                    val_list_save.append(temp_dic)
                elif id in test_list:
                    test_list_save.append(temp_dic)
                continue

            for j in range(window_num):
                key = wav_file.split('.')[0] + '=' + str(j)
                start = j*step_length*16000
                end = (j*step_length+window_length)*16000 
                temp_dic = {
                    'wav_path': wav_path,
                    'label': label,
                    'start':int(start),
                    'end':int(end),
                    'duration':int(end-start),
                    'task_id': int(task)
                }
                if id in train_list:
                    train_list_save.append(temp_dic)
                elif id in val_list:
                    val_list_save.append(temp_dic)
                elif id in test_list:
                    test_list_save.append(temp_dic)
                
            key = wav_file.split('.')[0] + '=' + str(window_num)
            start = window_num*step_length*16000
            end = len(audio)
            if end - start >= step_length*16000:
                temp_dic = {
                    'wav_path': wav_path,
                    'label': label,
                    'start':int(start),
                    'end':int(end),
                    'duration':int(end-start),
                    'task_id': int(task)
                }
                if id in train_list:
                    train_list_save.append(temp_dic)
                elif id in val_list:
                    val_list_save.append(temp_dic)
                elif id in test_list:
                    test_list_save.append(temp_dic)

    print(len(train_list_save), len(val_list_save), len(test_list_save))
    print(number)
    # print(len(train_list_save), len(val_list_save))
    train_dic_path = os.path.join(output_path, 'train_data.json')
    # train_dic_path = os.path.join(output_path, 'train_data_augment.json')
    val_dic_path = os.path.join(output_path, 'val_data.json')
    test_dic_path = os.path.join(output_path, 'test_data.json')
    with open(train_dic_path, 'w') as f:
        json.dump(train_list_save, f, indent=4)
    with open(test_dic_path, 'w') as f:
        json.dump(test_list_save, f, indent=4)
    with open(val_dic_path, 'w') as f:
        json.dump(val_list_save, f, indent=4)