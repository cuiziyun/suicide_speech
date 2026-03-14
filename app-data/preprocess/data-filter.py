import os
import json
from openai import OpenAI

client = OpenAI(
    base_url = "URL",
    api_key = "APIKEY",
)

question = "你觉得自己是一个怎样的人？"

instruction = '''
我做了一些访谈，我现在想要判断访谈对象是否完成了指定的任务（即，回答是否与任务相关），我会给你问题介绍，以及录音的自动转录本，它是一整段录音的转录（同时包含了受试者的语音和采访者的语音）。
采访者可能会对受试者做一些引导，只需要关注受试者的语音部分。因为是自动转录，可能会出现错字或者错词，不用把这种情况纳入考虑。
如果受试者回答与任务相关，则回答“是”，反之则回答“否”，只回答“是”或“否”，不要出现其他回答。
'''
qa_format = "问题：{}\n回答：{}"
qa_y = qa_format.format(question, "是一个我行我素的人，呃，但有时也但是别人以为是我是一个不想听从别人意见的意，但我自己我是一个就是我行我素的人，反正。")
qa_n = qa_format.format(question, "这个就是你这个，然后不知道啊，那那就点结束吧，下一题。")


trans_dir = "app-data/transcription_para"
stage1_file = os.path.join(trans_dir, "filtered_list_length.json")
stage2_file = os.path.join(trans_dir, "filtered_list_sublen.json")
with open(stage1_file) as f:
    stage1_list = f.readlines()
stage1_list = [stage1_id.strip() for stage1_id in stage1_list]

stage2_list = []
for stage1_id in stage1_list:
    print(stage1_id)
    json_file = os.path.join(trans_dir, f"{stage1_id}.json")
    if not os.path.exists(json_file):
        continue
    with open(json_file) as f:
        transcriptions = json.load(f)
    text = ""
    for utt in transcriptions:
        text += utt["text"]
    target_qa = qa_format.format(question, text)
    try:
        completion = client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[
                {"role": "system", "content": "You are a good assitant."},
                {"role": "user", "content": instruction},
                {"role": "user", "content": qa_y},
                {"role": "assistant", "content": "是"},
                {"role": "user", "content": qa_n},
                {"role": "assistant", "content": "否"},
                {"role": "user", "content": target_qa}
            ]
        )
    except Exception as e:
        # stage2_list.append(stage1_id)
        # continue
        print(stage1_id)
        print(f"Error: {e}")
        continue
    print(completion.choices[0].message.content)
    output = completion.choices[0].message.content
    if output is not None and "是" in output:
        stage2_list.append(stage1_id)

with open(stage2_file, 'w') as f:
    json.dump(stage2_list, f, indent=4, ensure_ascii=False)
