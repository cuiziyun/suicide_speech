import json
import os

import numpy as np
from sklearn import metrics

with open("metadata.json") as f:
    metadata_dic = json.load(f)

vote_list = [
    "results/adapt_eh-transclip_balance/relate",
    "results/whisper+qwen-lora-concat/adapt_eh-transclip_balance_zero_ft/relate",
    "results/whisper+qwen-lora-incon/adapt_eh-transclip_balance/relate",
]

y_true = []
y_pred = []
pred_dic = {}
for result_dir in vote_list:
    result_dic = np.load(os.path.join(result_dir, "prediction.npy"), allow_pickle=True).item()
    for key in result_dic:
        pred_logit = result_dic[key]
        pred_class = np.argmax(np.squeeze(pred_logit))
        id = key.replace('-02', '')
        if id not in pred_dic:
            pred_dic[id] = [pred_class]
        else:
            pred_dic[id].append(pred_class)

for id in pred_dic:
    y_pred.append(round(np.mean(pred_dic[id])))
    y_true.append(metadata_dic[id]["mini_label"])

acc = metrics.accuracy_score(y_true, y_pred)
f1 = metrics.f1_score(y_true, y_pred)
macro_f1 = metrics.f1_score(y_true, y_pred, average="macro")
recall = metrics.recall_score(y_true, y_pred)

print(f"Acc: {acc:.3f}, F1: {f1:.3f}, F1-macro: {macro_f1:.3f}, Recall: {recall:.3f}\n")
