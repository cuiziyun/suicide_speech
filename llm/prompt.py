class FewShotPrompt():
    def __init__(self):
        self.system = "你是一名专业的临床精神医生，现在在做针对中小学生的自杀风险评估。"
        self.user1 = '''
        你询问他们的问题是“{}”。现在你得到了他们的语音经过whisper模型的转录本，将根据此做出你的诊断。只回答YES或NO，不要出现其他回复。
        Answer: {} 
        Response: 
'''
        self.assistant1 = "NO"
        self.user2 = '''
        Answer: {}
        Response:
'''
        self.assistant2 = "YES"
        self.user3 = '''
        Answer: {}
        Response:
'''
        self.assistant3 = "NO"
        self.user4 = '''
        Answer: {}
        Response:
'''
        self.assistant4 = "YES"
        self.user5 = '''
        Answer: {}
        Response:
'''