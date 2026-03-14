import os
import json

trans_dir = "/ssd/cuizy/SA-detection/app-data/transcription_para"

stage1_file = os.path.join(trans_dir, "filtered_list_length.json")
stage2_file = os.path.join(trans_dir, "filtered_list_sublen.json")
stage1_list = []
for file in os.listdir(trans_dir):
    if not file.endswith('.json'):
        continue
    json_file = os.path.join(trans_dir, file)
    with open(json_file) as f:
        transcriptions = json.load(f)
    text = ""
    for utt in transcriptions:
        text += utt["text"]
    
    stage1_id = file.split('.')[0]
    if len(text) > 10:
        stage1_list.append(stage1_id)

with open(stage1_file, 'w') as f:
    json.dump(stage1_list, f, indent=4, ensure_ascii=False)
    # for sample in stage2_list:
    #     f.write(sample+'\n')