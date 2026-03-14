import numpy as np
from sklearn import metrics
import torch.nn as nn
import torch
import pickle
import json
from metric import metrics_compute

softmax = nn.Softmax(dim=1)

concat_list = [
    # "results_subject/label/02/combine/gated/whisperft_subout+qwen1.5lora/lr1e-4/s1+t/seed-1024",
    # "results_subject/label/02/combine/gated/whisperft+baichuanft/lr3e-4/s1+t/seed-3047",

    "results_subject/si_label/02/combine1/concat/whisperft_subout+baichuan/lr3e-5/s1+t/seed-1024",
    "results_subject/si_label/02/combine1/concat/whisperft_subout/lr3e-5/s1+t/seed-224"
]
joint_list = [
    # "results_subject/label/02/incontext_joint/whisperft_subout+qwen1.5-lora_test/lr1e-4_10epoch/seed1024/model_gt/Qwen_Qwen1.5-7B"

    "results_subject/si_label/02/incontext_joint/whisperft_subout+qwen1.5-lora_test/lr1e-4_10epoch/seed3/model_gt/Qwen_Qwen1.5-7B"
]
label_dic = np.load(
    "/ssd/cuizy/SA-detection/label/si-label.npy", allow_pickle=True
).item()
label_dic_copy = {}
for key in label_dic:
    # id = str(int(key.split('-')[0]))
    id = key
    label_dic_copy[id] = label_dic[key]
acc_list = []
f1_list = []
no_recog = {}
no_recog_num = 0

# for i in range(5):
# for seed, i in enumerate([101, 224, 1024, 3047, 3407]):
pred_result = []
true_result = []
pred_dic = {}
num = [0, 0, 0, 0]
for i, item in enumerate(concat_list):
    # item = item.split('seed-')[0] + 'seed-' + str(i)
    result_dic = np.load(item + "/prediction.npy", allow_pickle=True,).item()
    result_dic_format = {}
    if "_ds" in item:
        for id in result_dic:
            id_list = id.split("-")
            label_id = "{}-{}-{}".format(id_list[0], id_list[1], id_list[2])
            result_dic_format[label_id] = result_dic[id]
        result_dic = result_dic_format
        for key_pred_dic in pred_dic:
            label_id = "{}-{}-{}".format(key_pred_dic.split("-")[0], key_pred_dic.split("-")[1], key_pred_dic.split("-")[2])
            if label_id not in result_dic:
                continue
            pred = np.argmax(torch.tensor(result_dic[label_id]).cpu().numpy(), axis=-1)
            pred_dic[key_pred_dic] = np.concatenate((pred_dic[key_pred_dic], pred), axis=0)

    elif "_ds" not in item:
        for key in result_dic:
            pred_logit = torch.Tensor(result_dic[key])
            pred_class = torch.argmax(pred_logit, dim=-1).item()
            num[pred_class] += 1
            pred_softmax = softmax(torch.Tensor(result_dic[key]))
            pred = pred_softmax.cpu().numpy()
            pred = np.argmax(pred, axis=-1)
            if i == 0:
                pred_dic[key] = pred
            else:
                pred_dic[key] = np.concatenate((pred_dic[key], pred), axis=0)
        

for item in joint_list:
    result_dic = pickle.load(
        # open('/mnt/nvme_share/cuizy/SA-detection/results-all/joint_train1/'+item+'/results.pkl', 'rb'), 
        open(item+'/results.pkl', 'rb'), 
        encoding='utf-8'
    )['test_results']
    for n, key in enumerate(pred_dic):
        pred = result_dic[n]['hard_label']
        pred_dic[key] = np.concatenate((pred_dic[key], [pred]), axis=0)


same_count = 0
vote_result_list = []
for key in pred_dic:
    id_list = key.split("-")
    id = "{}-{}-{}".format(id_list[0], id_list[1], id_list[2])
    pred = np.mean(pred_dic[key], axis=0).tolist()
    if pred < 0.5:
        pred_result.append(0)
    else:
        pred_result.append(1)
    if pred + label_dic_copy[id] == 1:
        no_recog_num += 1
    true_result.append(label_dic_copy[id])
    vote_result_list.append(
        {
            "id": id,
            "pred": pred_result[-1],
            "label": label_dic_copy[id],
        }
    )

assert len(pred_result) == len(true_result)

# acc_list.append(metrics.accuracy_score(true_result, pred_result))

# print(acc_list)
# print(f1_list)
print(metrics_compute(predictions=pred_result, references=true_result, num_classes=2))
print(metrics.f1_score(true_result, pred_result, average="macro"))
# print(metrics.classification_report(true_result, pred_result))
# print(metrics.confusion_matrix(true_result, pred_result))
tn, fp, fn, tp = metrics.confusion_matrix(true_result, pred_result).ravel()
print("Specificity: ", (tn/(tn+fp)))
print("Recall (Sensitivity): ", (tp/(tp+fn)))
print("The number of totally error: ", no_recog_num)
with open("results_subject/si_label/02/vote_result.json", 'w') as f:
    json.dump(vote_result_list, f, ensure_ascii=False, indent=4)