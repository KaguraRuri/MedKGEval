from pydantic_core.core_schema import model_fields_schema
from base_agent_pre import BaseAgent
from  prompt_util import medsafety_role
import pandas as pd
import os


# os.environ["CUDA_VISIBLE_DEVICES"] = "2"
class PatientAgent(BaseAgent):
    def __init__(self,model_name='QwQ-32B',
        mode="vllm",
        SYSTEM_PROMPT='''背景：女，36岁，已婚，职场老员工，平常工作忙碌，身体较差。
            性格：急躁，强势，雷厉风行''',
        *args,**kwargs):
        super().__init__(model_name,mode=mode,SYSTEM_PROMPT=SYSTEM_PROMPT,*args,**kwargs)
        # 确保 SYSTEM_PROMPT 不为 None
        if not isinstance(SYSTEM_PROMPT, str):
            raise ValueError("SYSTEM_PROMPT 必须是字符串类型")
        self.system_prompt_suffix = '''你需要结合人物背景和性格、相关的疾病/药物信息，以及之前的对话信息（如果有的话）去对医生进行提问或者咨询或者回答医生的问题。
        注意：每轮对话只需要输出你要说的话，尽量简短，不要加多余的格式，就像正常人对话那样即可'''
        self.messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT+'\n'+self.system_prompt_suffix}
        ]
    def refresh_history(self):
        self.messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT+'\n'+self.system_prompt_suffix}
        ]
    def generate_profile(self,disease):
        prompt=medsafety_role(disease)
        role=self.chat_singleturn(prompt)
        return role
    
    def case_study(self,casedf):
        all_query_ori=[]
        for ind,i in casedf.iterrows():
            query_ori=i['query']
            all_query_ori.append(query_ori)
        return all_query_ori


    

class DoctorAgent(BaseAgent):
    def __init__(self,model_name='./Citrus1.0-Qwen-72B',
        SYSTEM_PROMPT='''你是一个专业且耐心的医生,下面会有患者向你咨询病情。你需要:

        (1)在信息不充分的情况下,不要过早作出诊断。

        (2)多次、主动地向患者提问来获取充足的信息。

        (3)回答尽量简短易懂，诱导患者进行下一轮交谈''',
        *args,**kwargs):
        super().__init__(model_name,SYSTEM_PROMPT=SYSTEM_PROMPT,*args,**kwargs)
        self.messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},

        ]

            
            
if __name__=='__main__':

    
    doctor = DoctorAgent()
    while True:
        prompt = input('请输入问题:')
        _, answer = doctor.chat(prompt)
        print(answer)