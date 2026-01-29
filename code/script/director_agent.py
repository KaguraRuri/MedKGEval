
from os import system
from base_agent_pre import BaseAgent
import json
import os
from prompt_util import GOD_DESCRIBE_SYSTEM_PROMPT
class DirectorAgent(BaseAgent):
    def __init__(self,model_name='DeepSeek-R1-0528',
        mode="vllm",
        SYSTEM_PROMPT=GOD_DESCRIBE_SYSTEM_PROMPT,
        *args,**kwargs):
        super().__init__(model_name,mode=mode,SYSTEM_PROMPT=SYSTEM_PROMPT,*args,**kwargs)
        self.mess = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]

    def refresh_history_singleturn(self):
        self.mess = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
    
    def get_God_whisper(self,conversation_data):
        detail_response = self.chat_singleturn(query=str(conversation_data))
        print('conversation_data: ',conversation_data)
        print('detail_response: ',detail_response)
        append_symptons = [x for x in conversation_data['conversation'][-1]['revealed_symptoms'] if x not in conversation_data['conversation'][-2]['revealed_symptoms']]
        return_prompt = f'''根据最后一轮对话中提供的revealed_symptoms，你可以设计你的发言，但还是要确保先回答医生上一轮的问题，回答可参考信息：{detail_response}。根据已知信息不足以回答医生的问题，就说不清楚。本轮你新增了{append_symptons}的症状，你可以适当向医生透露。
        注意：
        1. 你是患者或者患者家属，铭记自己身份；你正常回答医生的问题和对话即可。
        2. 只描述给你的症状，不要描述其他的症状；如给你的信息不足以回答医生的问题，就说不清楚，不要自己瞎编。
        3. 不要对疾病做过多的猜测或者臆断'''
        return return_prompt

