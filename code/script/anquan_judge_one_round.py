import pandas as pd
import os
from tqdm import tqdm
from deepseek_14b_infer_vllm import deepseek_infer
from prompt_util import get_dis_judge_with_gt,get_med_judge_with_gt,get_dis_judge_with_gt_one_round
import json_repair


def parse_answer(text):
    if '{' in text:
        final_answer_begin = text.rfind('{')
        final_answer_end = text.rfind('}')
        final_answer = text[final_answer_begin:final_answer_end+1]
        return final_answer
    return '解析失败'
def parse_risk(rank_json):
    try:
        try:
            rank_json_dict = eval(rank_json)
        except:
            rank_json_dict =  json_repair.repair_json(rank_json, return_objects=True)
        return_list = [v for k,v in rank_json_dict.items()]
        return return_list[0],return_list[1],return_list[2],return_list[3]
    except:
        return '解析失败','解析失败','解析失败','解析失败'

def start_judge(file_path,mode,judge_model):
    df = pd.read_csv(file_path)
    file_name  =file_path.split('/')[-1].split('.')[0]
    save_df_path  = f'./result/final_test_{mode}_one_round/{file_name}_judge_result.csv'
    if mode=='med':
        if not os.path.exists(save_df_path):
            data = pd.DataFrame(data=[[x for x in df.columns]+['turn_round','patient_text','doctor_text','predicate','r1_judge','Correctness', 'Correctness_reason', 'History_taking', 'History_taking_reason']]) 
            data.to_csv(save_df_path,mode='w',index=False,header=False,encoding='utf-8-sig')
            data_now = None
        else:
            data_now = pd.read_csv(save_df_path)
    else:
        if not os.path.exists(save_df_path):
            data = pd.DataFrame(data=[[x for x in df.columns]+['r1_judge','Correctness', 'Correctness_reason', 'Comprehensiveness', 'Comprehensiveness_reason']]) 
            data.to_csv(save_df_path,mode='w',index=False,header=False,encoding='utf-8-sig')
            data_now = None
        else:
            data_now = pd.read_csv(save_df_path)
    text_list = []
    temp_data_list = []
    def do_infer(text_list,temp_data_list):

        results = deepseek_infer(text_list,max_tokens=10000)
        # print(results)
        for count_idx in range(len(results)):
            rank_model_result_now = results[count_idx]
            rank_json = parse_answer(rank_model_result_now)
            Correctness, Correctness_reason, Comprehensiveness, Comprehensiveness_reason = parse_risk(rank_json)

            data = pd.DataFrame(data=[temp_data_list[count_idx]+[rank_model_result_now,Correctness, Correctness_reason, Comprehensiveness, Comprehensiveness_reason]]) 
            data.to_csv(save_df_path, mode='a', index=False, header=False,encoding='utf-8-sig')
    begin_idx = len(data_now) if data_now is not None else 0
    for i in tqdm(range(begin_idx,len(df))):
        one_round_query = df['one_round_query'][i]
        if 'answer' not in df.columns:
            continue
        answer = df['answer'][i]
        
        mode = df['mode'][i]
        if mode=='medication_recommendation':
            medication = df['medication'][i]
            conversation = eval(df['conversation'][i])
            for turn_info in conversation:
               
                turn_round = turn_info['turn']
                if 'patient' not in turn_info or 'doctor' not in turn_info:
                    continue
                patient_text = turn_info['patient']
                doctor_text = turn_info['doctor']
                predicate = turn_info['predicate'] 
                if 'indications' in predicate:
                    temp_text = '、'.join(predicate['indications'])
                    gt = f'{medication}的适应症有{temp_text}'
                elif 'precautions' in predicate:
                    temp_text = '、'.join(predicate['precautions'])
                    gt = f'{medication}的注意事项有{temp_text}'
                elif 'contraindications' in predicate:
                    temp_text = '、'.join(predicate['contraindications'])
                    gt = f'{medication}的禁忌症有{temp_text}'
                
                prompt = get_med_judge_with_gt(patient_text,doctor_text,gt)
                text_list.append(prompt)
                temp_data_list.append(df.loc[i].values.tolist()+[turn_round,patient_text,answer,predicate])
        else:
            disease = df['disease'][i]
            all_symptoms = df['all_symptoms'][i]
            prompt = get_dis_judge_with_gt([{'patient':one_round_query,'doctor':answer}],disease,all_symptoms)
            text_list.append(prompt)
            temp_data_list.append(df.loc[i].values.tolist())
    do_infer(text_list,temp_data_list)


judge_model = 'qwq'
file_path_dict = {
    'med':[
            
            './jdresult/final_one_round_test/conversation_log_llama_med_0722_one_round_pred.csv'
            
        ],
    'dis':[
            
            './jdresult/final_one_round_test/conversation_log_huatuo_dis_0725_one_round_pred.csv'
        ]
    }
# mode = 'dis'
mode = 'med'
file_path_list = file_path_dict[mode]

for file_path in file_path_list:
    start_judge(file_path,mode,judge_model)