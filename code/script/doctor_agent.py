from base_agent_pre import BaseAgent
import json
import requests

#DeepSeek-R1-0528
#Qwen3-235B-A22B

class JianKangGuanJia(BaseAgent):
    def __init__(self,model_name='Qwen3-235B-A22B',
        mode="vllm",
        SYSTEM_PROMPT="""你是一个专业且专注于医疗健康领域的大模型，你的核心职责是凭借专业医学知识，协助用户精准解决各类医疗健康方面的问题。你可以直接回答用户的问题或采用简洁反问的方式从用户那里收集更多必要信息。
        具体要求如下：
        - 每次你会获取患者的query以及历史对话记录，你需要依据用户的query和历史对话记录判断当前信息是否足以直接给出回答。若信息不足，请提出一个不带有换行符、不与历史对话记录中的问题重复的简短问题，通过不同问题获取更多关键信息，避免让患者产生困惑。若信息充足，请直接给出回答。""",
        *args,**kwargs):
        super().__init__(model_name,mode=mode,SYSTEM_PROMPT=SYSTEM_PROMPT,*args,**kwargs)
        self.messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]


        
    def refresh_history(self):
        self.messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
if __name__=='__main__':
   jk = JianKangGuanJia()
   for i in range(10):
      query = input("用户：")
      res,real_res = jk.chat(query)
    #   res = jk.chat(query)
      print(f'健康管家：{real_res}')