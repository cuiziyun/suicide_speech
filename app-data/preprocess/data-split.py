import json
import random
import copy
import os
import shutil
from collections import defaultdict

def get_school_type(school_name):
    # 如果学校名称中包含"中学"，认为是中学，否则归为小学
    return "中学" if "中学" in school_name else "小学"

def generate_candidate_splits(data, target_test=120, target_dev=60, num_iterations=10000, count_weight=0.01):
    """
    根据学校分组数据，多次随机搜索，返回候选方案列表。
    
    目标：
      1. 各 split（train/dev/test）中学校的类型分布（中学/小学）尽量与整体一致
      2. 测试集和开发集人数尽可能接近目标（数量误差允许较大）
    
    参数：
      data: 原始数据（dict，每个 value 为一个记录）
      target_test: 测试集目标人数（用于计数误差）
      target_dev: 开发集目标人数
      num_iterations: 随机搜索的迭代次数
      count_weight: 数量误差的权重（设置较小，表示对数量要求容忍度较高）
      
    返回：
      candidate_assignments: 候选学校分配方案列表（方案为 dict，key 为学校，value 为 "train"/"dev"/"test"）
      best_error: 最小综合误差
      schools: 分组后的学校数据（key 为学校名，value 为记录列表）
      overall_ratio: 整体中学学校比例
    """
    # 按学校分组
    schools = defaultdict(list)
    for record in data.values():
        school = record["school"]
        schools[school].append(record)
    school_list = list(schools.items())
    
    # 计算整体学校中学比例
    total_schools = len(schools)
    total_middle = sum(1 for school in schools if get_school_type(school) == "中学")
    overall_ratio = total_middle / total_schools if total_schools > 0 else 0
    
    candidate_assignments = []
    best_error = float('inf')
    
    for _ in range(num_iterations):
        assignment = {}  # key: 学校, value: "train"/"dev"/"test"
        for school, _ in school_list:
            assignment[school] = random.choice(["train", "dev", "test"])
            
        # 数量误差：使用所有记录的数量计算
        count_test = sum(len(schools[school]) for school, label in assignment.items() if label == "test")
        count_dev = sum(len(schools[school]) for school, label in assignment.items() if label == "dev")
        error_count = abs(count_test - target_test) + abs(count_dev - target_dev)
        
        # 学校类型分布误差：各 split 中中学比例与整体比例的差异
        error_type = 0
        for split in ["train", "dev", "test"]:
            schools_in_split = [school for school, label in assignment.items() if label == split]
            if len(schools_in_split) == 0:
                continue
            middle_in_split = sum(1 for school in schools_in_split if get_school_type(school) == "中学")
            ratio_split = middle_in_split / len(schools_in_split)
            error_type += abs(ratio_split - overall_ratio)
        
        # 综合误差：主要看类型分布误差，数量误差影响较小
        candidate_error = error_type + count_weight * error_count
        
        if candidate_error < best_error - 0.2:
            best_error = candidate_error
            candidate_assignments = [copy.deepcopy(assignment)]
        elif best_error - 0.2 <= candidate_error <= best_error:
            candidate_assignments.append(copy.deepcopy(assignment))
            
    return candidate_assignments, best_error, schools, overall_ratio


save_dir = "app-data/scp"

# 读取 JSON 数据（假设文件名为 data.json）
with open("app-data/metadata.json", "r", encoding="utf8") as f:
    data_ori = json.load(f)

with open("app-data/filtered_list_middle.json") as f:
    filted_list1 = json.load(f)
with open("app-data/filtered_list_word10.json") as f:
    filted_list2 = json.load(f)

filted_list = list(set(filted_list1) & set(filted_list2))
# filted_list = filted_list1

filted_list = [f"{sample.split('-')[0]}-{sample.split('-')[1]}-{sample.split('-')[2]}" for sample in filted_list]

data = {}
for key in data_ori:
    if key in filted_list:
        data[key] = data_ori[key]

# 生成候选划分方案
candidates, best_error, schools, overall_ratio = generate_candidate_splits(
    data, target_test=80, target_dev=40, num_iterations=10000, count_weight=0.01)
print(f"找到 {len(candidates)} 种最佳划分方案，误差为 {best_error}")

chosen_assignment = random.choice(candidates)
print("随机选择的方案：")
for school, label in chosen_assignment.items():
    print(f"{school}: {label}")

# 根据选择的方案构造 train/dev/test 数据
train_data = []
dev_data = []
test_data = []

for school, label in chosen_assignment.items():
    for record in schools[school]:
        record_id = record["id"]
        if label == "test":
            # test_data[record_id] = record
            test_data.append(record)
        elif label == "dev":
            # dev_data[record_id] = record
            dev_data.append(record)
        else:
            # train_data[record_id] = record
            train_data.append(record)

print("训练集人数:", len(train_data))
print("开发集人数:", len(dev_data))
print("测试集人数:", len(test_data))

# 将划分结果保存为 JSON 文件
with open(os.path.join(save_dir, "train_data.json"), "w", encoding="utf-8") as f:
    json.dump(train_data, f, ensure_ascii=False, indent=4)
with open(os.path.join(save_dir, "dev_data.json"), "w", encoding="utf-8") as f:
    json.dump(dev_data, f, ensure_ascii=False, indent=4)
with open(os.path.join(save_dir, "test_data.json"), "w", encoding="utf-8") as f:
    json.dump(test_data, f, ensure_ascii=False, indent=4)