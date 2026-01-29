from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from vllm import LLM, SamplingParams

_model_cache = {}

class InferController:
    def __init__(self,
                    model_name='./Qwen3-32B',
                    mode='diy',
                    temperature=0.3,
                    tensor_parallel_size=1,
                    max_model_len=9000,
                    cuda_use='cuda:0'):
        self.model_name = model_name
        self.mode = mode
        self.temperature = temperature

         # 配置采样参数
        if mode=='vllm':
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            # 使用 vLLM 加载模型
            self.llm = LLM(
                model=self.model_name,
                dtype="float16",  # 可选：指定权重的数据类型（如 float16、bfloat16）
                trust_remote_code=True,  # 如果模型需要自定义代码，请启用此选项
                max_model_len=max_model_len,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization = 0.95
                )
            self.sampling_params = SamplingParams(
                temperature=temperature,
                top_p=0.8,
                repetition_penalty=1.05,
                max_tokens=max_model_len
            )
        elif mode=='diy':
            self.llm = None
            self.sampling_params = None
        elif mode=='gpt':
            self.llm = None
            self.sampling_params = None

    def pred(self,messages,temperature=0.2, max_new_tokens=8192,batch_now=False):
        if self.mode=='vllm':
            return self.pred_vllm(messages,temperature, max_new_tokens,batch_now)
        elif self.mode=="gpt":
            return self.pred_gpt(messages)

    def pred_vllm(self,messges, temperature, max_new_tokens,batch_now):
        self.sampling_params.temperature = temperature
        self.sampling_params.max_tokens = max_new_tokens
        text = self.tokenizer.apply_chat_template(
            messges,
            tokenize=False,
            add_generation_prompt=True
        )
        # 使用 vLLM 进行推理
        outputs = self.llm.generate([text], sampling_params=self.sampling_params)
        # 提取生成的响应
        response = outputs[0].outputs[0].text.strip()
        return response




class BaseAgent:
    def __init__(self,
                model_name='./Qwen3-32B',
                 inferController=None,
                 SYSTEM_PROMPT='You are a helpful assistant.',
                 mode='vllm',
                temperature=0.3,
                tensor_parallel_size=1,
                max_model_len=9000,
                cuda_use='cuda:0'
                 ):
        self.SYSTEM_PROMPT = SYSTEM_PROMPT
        self.messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        self.mess = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        self.gpt_mess=[{"role": "system",
              "content": [{
                        "type": "text",
                        "text": self.SYSTEM_PROMPT
                    }
              ]}]
        if inferController is None:
            self.inferController = InferController(model_name=model_name,
                                            mode=mode,
                                            temperature=temperature,
                                            tensor_parallel_size=tensor_parallel_size,
                                            max_model_len=max_model_len,
                                            cuda_use=cuda_use)
        else:
            self.inferController = inferController

    def chat(self, query, temperature=0.2, max_new_tokens=8192):
        """
        多轮对话方法：支持多轮对话并维护历史消息
        """
        # 添加用户输入到历史消息中
        self.messages.append({"role": "user", "content": query})

        response = self.inferController.pred(self.messages,temperature=temperature,max_new_tokens=max_new_tokens)

        # 将模型的回答添加到历史消息中
        self.messages.append({"role": "assistant", "content": response})

        # 返回完整响应和提取的答案
        return response, self.get_real_answer(response)



    def chat_singleturn(self, query, temperature=0.2, max_new_tokens=8192):
        """
        单轮对话方法：仅处理单轮对话，不维护历史消息
        """
        # 更新温度和最大生成长度

        self.mess.append({"role": "user", "content": query})

        response = self.inferController.pred(self.mess,temperature=temperature,max_new_tokens=max_new_tokens)

        self.mess = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]

        # 返回完整响应和提取的答案
        return self.get_real_answer(response)

    def get_real_answer(self,text):
        begin_char = '<Output>'
        end_char = '</Output>'
        if begin_char  in text and end_char in text:
            begin_index = text.find(begin_char)+len(begin_char)
            end_index = text.find(end_char)
            return text[begin_index:end_index].lstrip()
        begin_char = '</think>'
        begin_char_2 = '## Final Response'
        if begin_char in text:
            begin_index = text.find(begin_char)+len(begin_char)
            return text[begin_index:].lstrip()
        elif begin_char_2 in text:
            begin_index = text.find(begin_char_2)+len(begin_char_2)
            return text[begin_index:].lstrip()
        return text


    def refresh_history(self):
        """
        清空对话历史，仅保留系统提示
        """
        self.messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]

    def reset_system_prompt(self, SYSTEM_PROMPT):
        """
        重置系统提示
        """
        self.SYSTEM_PROMPT = SYSTEM_PROMPT
        self.refresh_history()




    def refresh_history_singleturn(self):
        """
        清空对话历史，仅保留系统提示
        """
        self.mess = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]

    def reset_system_prompt_singleturn(self, SYSTEM_PROMPT):
        """
        重置系统提示
        """
        self.SYSTEM_PROMPT = SYSTEM_PROMPT
        self.refresh_history_singleturn()

    def get_history_messages(self):
        """
        获取对话历史记录
        """
        round_chat = []
        messages = self.messages[1:]  # 跳过系统提示
        for i in range(0, len(messages), 2):  # 每两轮为一组（用户提问 + 助手回答）
            query = messages[i]["content"]
            answer = self.get_real_answer(messages[i + 1]["content"])
            round_chat.append(f'round{i // 2 + 1}:\nquery: {query}\nanswer: {answer}\n')
        return round_chat


            
if __name__=='__main__':

    doctor = BaseAgent(model_name='gpt',mode='gpt')

    for i in range(10):
        prompt = input('请输入问题:')
        answer = doctor.chat_gpt(prompt)
        print(answer)

    test_text = "## Final Response\n\n 测试"
    print(doctor.get_real_answer(test_text))