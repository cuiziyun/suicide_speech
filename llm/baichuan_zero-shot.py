import os
import json
import numpy as np
import torch
from transformers import Qwen2ForCausalLM, AutoTokenizer
import zhconv
from sklearn import metrics
import random

from prompt import FewShotPrompt

device = "cuda:1" if torch.cuda.is_available() else "cpu"


model_path = "Qwen/Qwen1.5-7B-Chat"
tokenizer = AutoTokenizer.from_pretrained(
    model_path, use_fast=False, trust_remote_code=True, local_files_only=True,
)
model = Qwen2ForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True,
)
model = model.to(device)

label_dic = np.load('label/si-label.npy', allow_pickle=True).item()

pred_result = []
true_result = []
count = 0

with open("scp/test_list.txt") as f:
    test_list = f.readlines()
test_list = [x.strip() for x in test_list]

with open("scp/train_list.txt") as f:
    train_list = f.readlines()
train_list = [x.strip() for x in train_list]

task_list = []
for i in range(11):
    task_list.append(str(i).zfill(2))
del task_list[6]
del task_list[5] 
del task_list[1]
# task_list = ["04"]

question_dic = {"00": "在一分钟内尽可能多地说出动物名。",
                "02": "你觉得自己是一个怎样的人？",
                "03": "跟我们分享一下你最开心或者最自豪的回忆吧。",
                "04": "你有情绪很糟糕的时候吗？对此你是如何进行调节的？",
                "07": "这里有一张惊讶的表情图片，请描述可能发生了什么。",
                "08": "这里有一张开心的表情图片，请描述可能发生了什么。",
                "09": "这里有一张平淡的表情图片，请描述可能发生了什么。",
                "10": "请说出你所能想到空纸盒有趣的和不寻常的用处。"}
prompt = FewShotPrompt()

for seeds in range(5):
    random.seed(seeds)

    for task in task_list:
        output_dir = f"results/si_label/{task}/few_shot"
        if not os.path.isdir(output_dir):
            os.makedirs(output_dir)
        result_list = []
        with torch.no_grad():
            label_0_list = []
            label_1_list = []
            text_files = os.listdir(f"transcription/{task}")
            random.shuffle(text_files)
            for text_file in text_files:
                temp = text_file.split('-')
                id = "{}-{}-{}".format(temp[0], temp[1], temp[2])
                if len(label_1_list) > 2 and len(label_0_list) > 2:
                    break
                if id in label_dic and id in train_list:
                    with open(os.path.join(f"transcription/{task}", text_file), "r", encoding="utf-8") as f:
                        text = f.readline()
                        text = text.strip()
                        text = zhconv.convert(text, 'zh-hans')
                    if len(text) <= 20:
                        continue
                    if label_dic[id] == 0 and len(label_0_list) <= 2:
                        label_0_list.append(text)
                    elif label_dic[id] == 1 and len(label_1_list) <= 2:
                        label_1_list.append(text)
            answer_label1_1 = label_1_list[0]
            answer_label1_2 = label_1_list[1]
            answer_label0_1 = label_0_list[0]
            answer_label0_2 = label_0_list[1]
            question = question_dic[task]

            for text_file in os.listdir(f"transcription/{task}"):
                # text_file = "transcription/02/0001-1-zyh-02.txt"
                temp = text_file.split('-')
                id = "{}-{}-{}".format(temp[0], temp[1], temp[2])
                if id not in label_dic or id not in test_list:
                    continue
                with open(os.path.join(f"transcription/{task}", text_file), "r", encoding="utf-8") as f:
                    text = f.readline()
                    text = text.strip()
                    text = zhconv.convert(text, 'zh-hans')
                message = [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user1.format(question, answer_label0_1)},
                    {"role": "assistant", "content": prompt.assistant1},
                    {"role": "user", "content": prompt.user2.format(answer_label1_1)},
                    {"role": "assistant", "content": prompt.assistant2},
                    {"role": "user", "content": prompt.user3.format(answer_label0_2)},
                    {"role": "assistant", "content": prompt.assistant3},
                    {"role": "user", "content": prompt.user4.format(answer_label1_2)},
                    {"role": "assistant", "content": prompt.assistant4},
                    {"role": "user", "content": prompt.user5.format(text)}
                ]
                text_input = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
                model_inputs = tokenizer([text_input], return_tensors='pt').to(device)
                generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=32, temperature=1)
                generated_ids = [
                    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
                ]
                response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
                pred = response.strip()
                result_dic = {
                    "id": id,
                    "text": text,
                    "pred": pred,
                    "label": label_dic[id]
                }
                result_list.append(result_dic)
                # if pred == "1" or pred == "0":
                #     pred_result.append(int(pred))
                #     true_result.append(label_dic[id])
                # else:
                #     print(text_file, response)
                #     # pred_result.append(0)
                #     count += 1
        with open(f"{output_dir}/qwen1_5_chat_{seeds}.json", 'w', encoding="utf-8") as f:
            json.dump(result_list, f, indent=4, ensure_ascii=False)
    
# print(count)
# print(metrics.classification_report(true_result, pred_result))