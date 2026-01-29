# MedKGEval: A Knowledge Graph-Based Multi-Turn Evaluation Framework

This repository contains the code and datasets for the paper **"MedKGEval: A Knowledge Graph-Based Multi-Turn Evaluation Framework for Open-Ended Patient Interactions with Clinical LLMs"** (ICML 2026).

MedKGEval is a novel framework designed to evaluate Large Language Models (LLMs) in medicine by simulating dynamic, multi-turn doctor-patient interactions grounded in structured medical knowledge.

## 📂 Repository Structure

The repository is organized into two main directories:

```text
MedKGEval/
├── code/
│   └── script/           # Multi-agent interaction scripts
├── datasets/             # MedKG data (subgraphs for diagnosis and medication)
└── README.md

```

### 1. `datasets/`

This folder contains the **MedKG** knowledge graphs constructed for the evaluation.

* 
**Source:** Constructed by integrating open-source resources (CMeKG for Chinese, PrimeKG for English) with expert-annotated data.


* **Content:**
* 
**Disease Diagnosis:** Subgraphs centered on diseases, linked with symptoms and comorbid conditions.


* 
**Medication Consultation:** Subgraphs containing drug names, indications, contraindications, and precautions.





### 2. `code/`

This folder contains the implementation of the multi-agent pipeline.

#### `code/script/`

This sub-directory stores the core execution scripts to run the multi-agent simulation. The pipeline involves four key agents:

* 
**Director Agent:** Controls the flow and ensures clinical realism.


* 
**Patient Agent:** Simulates the patient based on the KG and Director's guidance.


* 
**Doctor Agent:** The LLM under evaluation.


* 
**Judge Agent:** Evaluates the interaction for correctness, comprehensiveness, and history-taking skills.



---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/YourUsername/MedKGEval.git
cd MedKGEval
pip install -r requirements.txt

```

### Running the Evaluation

You can run the multi-agent interaction script located in `code/script/`.

```bash
cd code/script
python test_my_planner.py

```

## 📊 Evaluation Metrics

The framework evaluates models based on turn-level metrics provided by the **Judge Agent**:

1. 
**Correctness:** Factual alignment with the knowledge graph.


2. 
**Comprehensiveness:** Coverage of key medical information.


3. 
**History-Taking:** The ability to systematically acquire critical information through structured inquiry.