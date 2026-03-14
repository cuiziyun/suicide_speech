import pickle 
import json
import numpy as np
from scipy.stats import binomtest, ttest_rel, wilcoxon

pair_dic = {
    "speech_mini": {
        "pred_path_1": "results/label/02/combine/concat/whisperft_subout+qwen1.5lora/lr1e-5/s1+t",
        "pred_path_2": "results/label/02/combine/concat/whisperft_subout+qwen1.5lora/lr3e-5/s1",
    },
    "text_mini": {
        "pred_path_1": "results/label/02/combine/concat/whisperft_subout+qwen1.5lora/lr1e-5/s1+t",
        "pred_path_2": "results/label/02/combine/concat/whisperft_subout+qwen1.5lora/lr1e-3/t",
    },
    "speech_beck": {
        "pred_path_1": "results/si_label/02/combine/concat/whisperft_subout/lr3e-5/s1+t",
        "pred_path_2": "results/si_label/02/combine/concat/whisperft_subout/lr1e-3/s1"
    },
    "text_beck": {
        "pred_path_1": "results/si_label/02/combine/concat/whisperft_subout/lr3e-5/s1+t",
        "pred_path_2": "results/si_label/02/combine/concat/whisperft_subout/lr1e-3/t"
    },
}

seed_list = ["101", "224", "1024", "3047", "3407"]

for pair in pair_dic:
    print(pair)
    win_num = 0
    lose_num = 0
    equal_num = 0
    prob1_list = []
    prob2_list = []
    if "mini" in pair:
        label_dic = np.load("label/sr-label.npy", allow_pickle=True).item()
    elif "beck" in pair:
        label_dic = np.load("label/si-label.npy", allow_pickle=True).item()

    for seed in seed_list:

        pred_dic_1 = np.load(f"{pair_dic[pair]['pred_path_1']}/seed-{seed}/prediction.npy", allow_pickle=True).item()
        pred_dic_2 = np.load(f"{pair_dic[pair]['pred_path_2']}/seed-{seed}/prediction.npy", allow_pickle=True).item()

        pred_dic_2_format = {}
        for id in pred_dic_2:
            id_list = id.split("-")
            label_id = "{}-{}-{}".format(id_list[0], id_list[1], id_list[2])
            pred_dic_2_format[label_id] = pred_dic_2[id]

        for id in pred_dic_1:
            id_list = id.split("-")
            label_id = "{}-{}-{}".format(id_list[0], id_list[1], id_list[2])
            if label_id in pred_dic_2_format:
                correct_1 = (pred_dic_1[id].argmax(-1).item() == label_dic[label_id])
                correct_2 = (pred_dic_2_format[label_id].argmax(-1).item() == label_dic[label_id])
                if (correct_1 and not correct_2):
                    win_num += 1
                elif (not correct_1 and correct_2):
                    lose_num += 1
                else:
                    equal_num += 1

                label = label_dic[label_id]
                prob1 = pred_dic_1[id].softmax(-1).squeeze()[label].item()
                prob2 = pred_dic_2_format[label_id].softmax(-1).squeeze()[label].item()
                prob1_list.append(prob1)
                prob2_list.append(prob2)


    stat, p_value = wilcoxon(prob1_list, prob2_list, alternative='two-sided')
    print(f"Wilcoxon test statistic: {stat}")
    print(f"P-value: {p_value}")