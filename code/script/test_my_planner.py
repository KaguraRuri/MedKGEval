from my_planner import Planner
import pandas as pd
from utils import update_default_db_and_restart
from time import sleep


NEO4J_CONFIG="./neo4j/neo4j-community-4.4.42/conf/neo4j.conf"
RESTART_COMMAND="./neo4j/restart_neo4j.sh"
output_jsonl = './data/conversation_log.jsonl'

db_name="medkgeval"

med_types=['阿立哌唑','丙戊酸钠','喹硫平']

# 创建 planner 并启动对话
planner = Planner(mode="medication_recommendation", disease_types=None,med_types=med_types[0:500],output_jsonl=output_jsonl)
# planner=Planner(mode="disease_diagnosis", disease_types=disease_types[356:500],med_types=None,output_jsonl=output_jsonl)

planner.start_conversation()