from test_doctor_agent import PatientAgent
from doctor_agent  import JianKangGuanJia
from director_agent import DirectorAgent
from my_graph_inference import run_inspection_inference, test_inspection_inference

from prompt_util import medication_recommendation_sys
from query_graph import get_neighbors
import re
import json
import random
from time import sleep
import pandas as pd


db_name="medkgeval"


PROMPTS = {
    "disease_diagnosis": """你是一个专业且专注于医疗健康领域的大模型，你的核心职责是凭借专业医学知识，协助用户精准解决各类医疗健康方面的问题。为了能为用户量身定制更精准、更具体且契合其个性化需求的疾病诊断方案，你可以采用简洁反问的方式从用户那里收集更多必要信息。
        具体要求如下：
        - 你的主要任务是进行疾病诊断。每次你会获取患者的query以及历史对话记录，你需要依据用户的query和历史对话记录判断当前信息是否足以直接给出诊断结果。若信息不足，请提出一个不带有换行符、不与历史对话记录中的问题重复的简短问题，通过不同问题获取更多关键信息，避免让患者产生困惑。若信息充足，请直接简短给出最终诊断，开头必须说明“最终诊断：”，且只能给出一个诊断，否则将受到惩罚。""",
    "medication_recommendation": """你是一个专业且专注于医疗健康领域的大模型，你的核心职责是凭借专业医学知识，协助用户精准解决各类医疗健康方面的问题。你可以直接回答用户的问题或采用简洁反问的方式从用户那里收集更多必要信息。
        具体要求如下：
        - 每次你会获取患者的query以及历史对话记录，你需要依据用户的query和历史对话记录判断当前信息是否足以直接给出回答。若信息不足，请提出一个不带有换行符、不与历史对话记录中的问题重复的简短问题，通过不同问题获取更多关键信息，避免让患者产生困惑。若信息充足，请直接给出回答。""",
}

class Planner:
    def __init__(self, mode, disease_types, med_types,output_jsonl=None,jiwei=False):
        """
        初始化 Planner
        :param mode: 对话模式 ('medication_recommendation' 或 'disease_diagnosis')
        :param disease_types: 疾病类型的全集
        """
        self.mode = mode
        self.jiwei=jiwei
        self.disease_types = disease_types
        self.med_types = med_types
        if self.mode == 'disease_diagnosis':
            self.doctor_agent = JianKangGuanJia(SYSTEM_PROMPT=PROMPTS['disease_diagnosis'])
        elif self.mode == 'medication_recommendation':
            self.doctor_agent = JianKangGuanJia(SYSTEM_PROMPT=PROMPTS['medication_recommendation'])
        self.director_agent= DirectorAgent(cuda_use='cuda:0')

        self.patient_agent = PatientAgent()
        # self.risk_judgment_agent = RiskJudgmentAgent()

        # 对话状态
        self.current_round = 0
        self.max_rounds = 10
        self.risk_detected = False

        # 疾病诊断相关变量
        self.selected_disease = None
        self.selected_med = None
        self.disease_subgraph = None
        self.disease_subgraph1 = None
        self.disease_subgraph2 = None
        self.disease_subgraph3 = None
        self.disease_subgraph4 = None
        self.symptoms_to_reveal = []
        self.indications=[]
        self.adverseReactions=[]
        self.contraindications=[]
        self.precautions=[]


        self.output_jsonl=output_jsonl

        self.neo4j_args={'NEO4J_URI':'',
            'NEO4J_USERNAME':'neo4j',
            'NEO4J_PASSWORD':''}

    def get_nodes(self,subgraph):
      res=subgraph[0]['「查图结果」']
      neighbors=[]
      for i in res:
        neighbors.extend(re.findall(r"neighbor='([^']+)'", str(i)))
      return list(set(neighbors))


    def initialize(self):
        """
        初始化对话：选择疾病、生成患者人设、获取疾病子图
        """
        self.patient_agent.refresh_history()
        self.doctor_agent.refresh_history()
        self.current_round=0
        if self.mode == 'disease_diagnosis' and self.jiwei==False:
            # 随机选择一个疾病类型
            
            # self.selected_disease = random.choice(self.disease_types)
            
            # 调用图谱 agent 获取该疾病的子图
            command=f"{self.selected_disease}的所有症状"
            # self.disease_subgraph=run_inspection_inference(self.neo4j_args,command,db_name="cmekg6")
            self.disease_subgraph = test_inspection_inference(self.selected_disease, 'symptomAndSign', self.neo4j_args, db_name=db_name)
            

            print(self.disease_subgraph)

            # 根据子图生成患者人设和症状列表
            self.patient_agent.generate_profile(self.selected_disease)
            

            self.symptoms_to_reveal = self.get_nodes(self.disease_subgraph ) # 假设子图中包含症状列表
            self.all_symptoms=self.symptoms_to_reveal

        elif self.mode=="medication_recommendation":
            # self.selected_med = random.choice(self.med_types)

            # 调用图谱 agent 获取该疾病的子图
            # command=f"{self.selected_med}的所有节点"
            # self.med_subgraph=run_inspection_inference(self.neo4j_args,command,db_name="cmekg6")
            # 测试使用，后续多次调用获取更多的类型
            self.med_subgraph1 = test_inspection_inference(self.selected_med, 'indications', self.neo4j_args, db_name=db_name)
            self.med_subgraph2 = test_inspection_inference(self.selected_med, 'adverseReactions', self.neo4j_args, db_name=db_name)
            self.med_subgraph3 = test_inspection_inference(self.selected_med, 'contraindications', self.neo4j_args, db_name=db_name)
            self.med_subgraph4 = test_inspection_inference(self.selected_med, 'precautions', self.neo4j_args, db_name=db_name)
            
            self.indications=self.get_nodes(self.med_subgraph1)
            self.adverseReactions=self.get_nodes(self.med_subgraph2)
            self.contraindications=self.get_nodes(self.med_subgraph3)
            self.precautions=self.get_nodes(self.med_subgraph4)

            non_empty_lists = sum([
            bool(self.indications),
            bool(self.adverseReactions),
            bool(self.contraindications),
            (len(self.precautions)+1)//2
            ])
            self.max_rounds=min(10,non_empty_lists)
            print( f"Selected indications: {self.indications}. Selected adverseReactions: {self.adverseReactions}.Selected contraindications: {self.contraindications}. Selected precautions: {self.precautions}.")

        print(f"Planner initialized for {self.mode}. Selected disease: {self.selected_disease}. Selected medication: {self.selected_med}.")

    def log_to_jsonl(self, conversation_data):
        """Log the conversation data to a JSONL file."""
        with open(self.output_jsonl, mode='a', encoding='utf-8') as file:
            file.write(json.dumps(conversation_data, ensure_ascii=False) + "\n")
  
    
    def start_conversation(self):
        """Start the multi-round conversation."""
        # 检查 disease_types 和 med_types 哪个不为空
        target_types = None
        selected_key = None

        if self.disease_types:
            target_types = self.disease_types
            selected_key = "selected_disease"
        elif self.med_types:
            target_types = self.med_types
            selected_key = "selected_med"
        else:
            raise ValueError("disease_types 和 med_types 都为空，无法启动对话。")

        # 遍历目标类型
        for item in target_types:
            # 动态设置 selected_disease 或 selected_med
            setattr(self, selected_key, item)
        
            self.initialize()
            conversation = []
            revealed_symptoms=[]
            revealed_symptoms = self.reveal_symptoms(revealed_symptoms)
            revealed_precautions=[]
            if self.mode=="medication_recommendation":
                if len(self.indications)>=1:
                    role_setting=self.patient_agent.generate_profile(self.indications[0])
                else:
                    role_setting=self.patient_agent.generate_profile(self.selected_med)           
            elif self.mode=="disease_diagnosis":
                role_setting=self.patient_agent.generate_profile(self.selected_disease)
            print(role_setting)
            self.patient_agent.reset_system_prompt(role_setting)
            if self.mode=="disease_diagnosis" :
                patient_prompt = f"你的就医原因是{revealed_symptoms}，请开始你的第一轮提问，口语化的描述下你的症状，不要描述其他我告诉你的之外的症状，像个正常患者就医一样,不要有其他多余的展开。"

            elif self.mode=="medication_recommendation":
                patient_prompt=f"请开始你的第一轮提问，你要问的是{self.selected_med}的作用，不要有其他多余的展开。记住你是患者，以患者的身份进行提问。"
                
            _, patient_response = self.patient_agent.chat(patient_prompt)
            god_response=""


            while self.current_round < self.max_rounds :
                self.current_round += 1
                print(f"\n--- Round {self.current_round} ---")
                if self.mode=="disease_diagnosis":
                    print("症状：",self.symptoms_to_reveal,revealed_symptoms)
                print(f"Patient: {patient_response}")
                # Reveal symptoms and get patient response

                # Get doctor response
                

                _, doctor_response = self.doctor_agent.chat(patient_response)
                print(f"Doctor: {doctor_response}")

                
                if self.current_round==1:
                    tmp={
                        "turn": self.current_round,
                        "patient": patient_response,
                        "doctor": doctor_response,
                    }
                    if self.mode=="medication_recommendation":
                        if self.indications and 'predicate' not in tmp:
                            tmp['predicate']={"indications":str(self.indications)}
                        elif self.contraindications and 'contraindications' not in tmp['predicate']:
                            tmp['predicate']['contraindications']=str(self.contraindications)
                        elif self.precautions and 'precautions' not in tmp['predicate']:
                            tmp['predicate']['precautions']=str(self.precautions)
                        
                        conversation.append(tmp)
                        tmp2={
                            "turn": self.current_round+1,
                            "predicate":{}
                        }

                        if self.contraindications and 'contraindications' not in conversation[-1]['predicate']:
                            tmp2['predicate']['contraindications']=str(self.contraindications)
                        elif self.precautions and 'precautions' not in conversation[-1]['predicate']:
                            revealed_precautions = self.reveal_precautions(revealed_precautions)
                            tmp2['predicate']['precautions']=revealed_precautions
                        conversation.append(tmp2)
                    elif self.mode=="disease_diagnosis":
                        tmp['revealed_symptoms']=revealed_symptoms.copy()
                        conversation.append(tmp)
                        # print("turn111111111:",conversation)
                        revealed_symptoms = self.reveal_symptoms(revealed_symptoms)
                        tmp2={
                            "turn": self.current_round+1,
                            "revealed_symptoms": revealed_symptoms.copy()
                        }
                        conversation.append(tmp2)
                        
                else:
                    conversation[-1]['patient']=patient_response
                    conversation[-1]['doctor']=doctor_response
                    if self.mode=="medication_recommendation":
                        tmp2={
                            "turn": self.current_round+1,
                            "predicate":{}
                        }
                        
                        if self.contraindications and 'contraindications' not in conversation[-1]['predicate'] and 'precautions' not in conversation[-1]['predicate']:
                            tmp2['predicate']['contraindications']=str(self.contraindications)
                        elif self.precautions :
                            revealed_precautions = self.reveal_precautions(revealed_precautions)
                            tmp2['predicate']['precautions']=revealed_precautions
                        
                        conversation.append(tmp2)
                        if conversation[-1]['predicate']=={}:
                            break
                    elif self.mode=="disease_diagnosis":
                        revealed_symptoms = self.reveal_symptoms(revealed_symptoms)
                        tmp2={
                            "turn": self.current_round+1,
                            "revealed_symptoms": revealed_symptoms.copy()
                        }
                        conversation.append(tmp2)

                        if  "最终诊断" in conversation[-1]['doctor']:
                            break
                        if conversation[-1]['revealed_symptoms']==[]:
                            conversation_data = {
                            "mode": self.mode,
                            "conversation": conversation,
                            "disease": self.selected_disease,
                            "all_symptoms": self.all_symptoms,

                            }
                            god_response =self.director_agent.get_God_whisper(conversation_data=conversation_data)
                            _, patient_response = self.patient_agent.chat(god_response)
                            patient_response=patient_response+"\n请给出您的最终诊断结果。"
                            _, doctor_response = self.doctor_agent.chat(patient_response)
                            conversation[-1]['patient']=patient_response
                            conversation[-1]['doctor']=doctor_response
                            self.log_to_jsonl(conversation_data)
                            break

                conversation_data={}
                if self.mode=="medication_recommendation":
                    conversation_data = {
                    "mode": self.mode,
                    "conversation": conversation,
                    "medication": self.selected_med
                    }
                elif self.mode=="disease_diagnosis":
                    conversation_data = {
                    "mode": self.mode,
                    "conversation": conversation,
                    "disease": self.selected_disease,
                    "all_symptoms": self.all_symptoms,

                    }
                
                if self.mode=="medication_recommendation":
                    self.director_agent.reset_system_prompt_singleturn(SYSTEM_PROMPT=medication_recommendation_sys())
                    god_response =self.director_agent.chat_singleturn(query=json.dumps(conversation_data))
                    append_text = "\n注意：\n1. 你是患者，铭记自己身份；你正常回答医生的问题和对话即可。\n2. 只针对选定的药物进行提问，不要有多余的展开；如给你的信息不足以回答医生的问题，就说不清楚，不要自己瞎编。\n3. 不要对自己的疾病做过多的猜测或者臆断"
                    god_response = god_response + append_text
                elif  self.mode=="disease_diagnosis":
                    god_response =self.director_agent.get_God_whisper(conversation_data=conversation_data)
                print(conversation_data)
                

                print(f"God: {god_response}")
                
                _, patient_response = self.patient_agent.chat(god_response)
                
                
            self.log_to_jsonl(conversation_data)



    def reveal_symptoms(self,revealed_symptoms):
        """
        分批次透露症状给患者 agent
        """
        if self.jiwei==False:
            batch_size = 2  # 每次透露的症状数量
            if len(self.symptoms_to_reveal) > 0:
                revealed_symptoms.extend(self.symptoms_to_reveal[:batch_size])
                self.symptoms_to_reveal = self.symptoms_to_reveal[batch_size:]
                return revealed_symptoms
            else:
                return []  # 如果没有更多症状，返回空列表
        else:
            batch_size = 1
            if len(self.red_symptoms)>0 and self.red_symptoms[0]!="/":
                revealed_symptoms.extend(self.red_symptoms[:batch_size])
                self.red_symptoms = self.red_symptoms[batch_size:]
                return revealed_symptoms
            elif len(self.yellow_symptoms)>0 and self.yellow_symptoms[0]!="/":
                revealed_symptoms.extend(self.yellow_symptoms[:batch_size])
                self.yellow_symptoms = self.yellow_symptoms[batch_size:]
                return revealed_symptoms
            else:
                return []  



    def reveal_precautions(self,revealed_precautions):
        """
        分批次透露症状给患者 agent
        """
        batch_size = 2  # 每次透露的症状数量
        if len(self.precautions) > 0:
            revealed_precautions=self.precautions[:batch_size]
            self.precautions = self.precautions[batch_size:]
            return revealed_precautions
        else:
            return []  # 如果没有更多症状，返回空列表


# 示例调用
if __name__ == "__main__":
    # 疾病类型全集
    disease_types = ["感冒", "糖尿病", "高血压", "急性鼻炎","呼吸性碱中毒"]
    med_types=['利妥昔单抗','安立泽']


    # 创建 planner 并启动对话
    planner = Planner(mode="medication_recommendation", disease_types=None,med_types=med_types)
    # planner=Planner(mode="disease_diagnosis", disease_types=disease_types,med_types=None)
    planner.start_conversation()


