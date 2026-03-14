import json
import os
import numpy as np
from sklearn import metrics

task_list = []
for i in range(11):
    task_list.append(str(i).zfill(2))
del task_list[6]
del task_list[5] 
del task_list[1]

for task in task_list:
    acc_list = []
    f1_list = []
    output_dir = f"results/si_label/{task}/few_shot"
    for seed in range(5):
        json_file = os.path.join(output_dir, f"qwen1_5_chat_{seed}.json")
        pred_result = []
        true_result = []
        fail_num = 0
        with open(json_file) as f:
            response = json.load(f)
        for sample in response:
            pred = sample["pred"]
            if "YES" in pred:
                pred_result.append(1)
            elif "NO" in pred:
                pred_result.append(0)
            else:
                fail_num += 1
                continue
            true_result.append(sample["label"])
        acc_list.append(metrics.accuracy_score(true_result, pred_result))
        f1_list.append(metrics.f1_score(true_result, pred_result))
        print(metrics.classification_report(true_result, pred_result))
    print(task, np.mean(acc_list), np.std(acc_list), np.mean(f1_list), np.std(f1_list))
    with open(os.path.join(output_dir, "results.txt"), 'w') as f:
        f.write("Acc: "+str(acc_list)+'\n')
        f.write(str(np.mean(acc_list))+'\n')
        f.write(str(np.std(acc_list))+'\n')
        f.write("F1: "+str(f1_list)+'\n')
        f.write(str(np.mean(f1_list))+'\n')
        f.write(str(np.std(f1_list))+'\n')