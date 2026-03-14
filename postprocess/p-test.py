import pickle
import numpy as np
from scipy.stats import binomtest, ttest_rel, wilcoxon

seed_list = ["101", "224", "1024", "3047", "3407"]


pair_name = "mini_task"

if pair_name == "mini_task":
    pred_path_1 = "results/label/02/combine/concat/whisperft_subout+qwen1.5lora/lr1e-5/s1+t"
    pair_dic = {
        "00": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/00/combine/concat/whisper_subout_qwen/lr1e-4/s1+t",
        },
        "03": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/03/combine/concat/whisper_subout_qwen/lr1e-5/s1+t",
        },
        "04": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/04/combine/concat/whisperft_subout+qwen1.5lora/lr1e-3/s1+t",
        },
        "05": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/05/combine/concat/whisperft_subout/lr1e-4/s1",
        },
        "06": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/06/combine/concat/whisperft_subout/lr1e-3/s1",
        },
        "07": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/07/combine/concat/whisper_subout_qwen/lr1e-5/s1+t",
        },
        "08": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/08/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "09": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/09/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "10": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/label/10/combine/concat/whisper_subout_qwen/lr1e-3/s1+t",
        },
    }

elif pair_name == "mini_ssl":
    pair_dic = {
        "00": {
            "pred_path_2": "results/sr_label/00/combine/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/label/00/combine/concat/whisper_subout_qwen/lr1e-4/s1+t",
        },
        "02": {
            "pred_path_2": "results/sr_label/02/combine/concat/xlsr+bert/lr1e-5/s1+t",
            "pred_path_1": "results/label/02/combine/concat/whisperft_subout+qwen1.5lora/lr1e-5/s1+t",
        },
        "03": {
            "pred_path_2": "results/sr_label/03/combine/concat/xlsr+bert/lr1e-4/s1+t",
            "pred_path_1": "results/label/03/combine/concat/whisperft_subout/lr1e-5/s1+t",
        },
        "04": {
            "pred_path_2": "results/sr_label/00/combine/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/label/04/combine/concat/whisperft_subout+qwen1.5lora/lr1e-3/s1+t",
        },
        "05": {
            "pred_path_2": "results/sr_label/05/combine/concat/xlsr+bert/lr1e-5/s1",
            "pred_path_1": "results/label/05/combine/concat/whisperft_subout/lr1e-4/s1",
        },
        "07": {
            "pred_path_2": "results/sr_label/07/combine/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/label/07/combine/concat/whisper_subout_qwen/lr1e-5/s1+t",
        },
        "09": {
            "pred_path_2": "results/sr_label/09/combine/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/label/09/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "10": {
            "pred_path_2": "results/sr_label/10/combine/concat/xlsr+bert/lr1e-4/s1+t",
            "pred_path_1": "results/label/10/combine/concat/whisper_subout_qwen/lr1e-3/s1+t",
        },
    }

elif pair_name == "beck_task":
    pred_path_1 = "results/si_label/02/combine/concat/whisperft_subout/lr3e-5/s1+t"
    pair_dic = {
        "00": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/00/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "03": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/03/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "04": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/04/combine/concat/whisper_subout_qwen/lr1e-5/s1+t",
        },
        "05": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/05/combine/concat/whisperft_subout/lr1e-4/s1"
        },
        "06": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/06/combine/concat/whisperft_subout/lr3e-5/s1",
        },
        "07": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/07/combine/concat/whisperft_subout_qwen-lora/lr1e-3/s1+t",
        },
        "08": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/08/combine/concat/whisper_subout_qwen/lr1e-5/s1+t",
        },
        "09": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/09/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "10": {
            "pred_path_1": pred_path_1,
            "pred_path_2": "results/si_label/10/combine/concat/whisper_subout_qwen/lr1e-3/s1+t",
        },
    }

elif pair_name == "beck_ssl":
    pred_path_1 = "results/si_label/02/combine/concat/whisperft_subout/lr3e-5/s1+t"
    pair_dic = {
        "00": {
            "pred_path_2": "results/si_label/00/combine_ssl/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/si_label/00/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "02": {
            "pred_path_2": "results/si_label/02/combine_ssl/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/si_label/02/combine/concat/whisperft_subout/lr3e-5/s1+t",
        },
        "03": {
            "pred_path_2": "results/si_label/03/combine_ssl/concat/xlsr+bert/lr1e-5/s1+t",
            "pred_path_1": "results/si_label/03/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "04": {
            "pred_path_2": "results/si_label/04/combine_ssl/concat/xlsr+bert/lr1e-4/s1+t",
            "pred_path_1": "results/si_label/04/combine/concat/whisper_subout_qwen/lr1e-5/s1+t",
        },
        "05": {
            "pred_path_2": "results/si_label/05/combine_ssl/concat/xlsr+bert/lr1e-5/s1",
            "pred_path_1": "results/si_label/05/combine/concat/whisperft_subout/lr1e-4/s1"
        },
        "06": {
            "pred_path_2": "results/si_label/06/combine_ssl/concat/xlsr+bert/lr1e-3/s1",
            "pred_path_1": "results/si_label/06/combine/concat/whisperft_subout/lr3e-5/s1",
        },
        "07": {
            "pred_path_2": "results/si_label/07/combine_ssl/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/si_label/07/combine/concat/whisperft_subout_qwen-lora/lr1e-3/s1+t",
        },
        "08": {
            "pred_path_2": "results/si_label/08/combine/concat/xlsr+bert/lr1e-4/s1+t",
            "pred_path_1": "results/si_label/08/combine/concat/whisper_subout_qwen/lr1e-4/s1+t",
        },
        "09": {
            "pred_path_2": "results/si_label/09/combine/concat/xlsr+bert/lr1e-3/s1+t",
            "pred_path_1": "results/si_label/09/combine/concat/whisper_subout_qwen/lr3e-5/s1+t",
        },
        "10": {
            "pred_path_2": "results/si_label/10/combine_ssl/concat/xlsr+bert/lr1e-4/s1+t",
            "pred_path_1": "results/si_label/10/combine/concat/whisper_subout_qwen/lr1e-4/s1+t",
        },
    }

for pair in pair_dic:
    print(pair)
    win_num = 0
    lose_num = 0
    equal_num = 0
    prob1_list = []
    prob2_list = []

    for seed in seed_list:

        pred_dic_1 = np.load(f"{pair_dic[pair]['pred_path_1']}/seed-{seed}/prediction.npy", allow_pickle=True).item()
        pred_dic_2 = np.load(f"{pair_dic[pair]['pred_path_2']}/seed-{seed}/prediction.npy", allow_pickle=True).item()

        label_dic = np.load("/ssd/cuizy/SA-detection/label/sr-label.npy", allow_pickle=True).item()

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
