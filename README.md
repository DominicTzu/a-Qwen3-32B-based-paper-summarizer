# Finetuning Qwen3-32B on ccdv/arxiv-summarization dataset based on LLaMA-Factory 
This is a complete pipeline of finetuning Qwen3-32B on ccdv/arxiv-summarization dataset based on LLaMA-Factory and deploying the resulting sft model with vllm.  
## first thing to do  
first set up virtual environment  
download LLaMA-Factory: git clone https://github.com/hiyouga/LLaMA-Factory  
cd to the LLaMA-Factory file  
load dependency: pip install -e .  
## test environment 
### test import
python - << 'EOF'   
import torch   
import transformers   
import datasets   
import peft   
print("ok") EOF  
### test gpu  
python - << 'EOF'   
import torch   
print(torch.cuda.is_available())   
print(torch.cuda.get_device_name(0))   
EOF  
## split arxiv dataset  
if we want to do DPO, we need a seperate training set. We can just use the ccdv/arxiv-summarization and seperate a subset.  
to help llamafactory recognize the keys we need to do key mapping.(llamafactory only recognize (prompt, response))  
details see split_data_map_name file  
## generating DPO reject samples  
My original goal is to finetune as well as do DPO. But it is too time-consuming.  
But the code should work. details see dpo_reject_generation file.  
to do dpo we can generate reject sample with sft model, and set the abstracts of the dataset as ground truth.  
or we can just use a smaller model like qwen3-13b. either way, it costs a lot of time.  
## set up config  
details see diy_config file  
both sft and dpo config   
## evaluation of base model and sft model  
details see eval_result file  
Base model PPL: 12.291384897622988  
SFT model PPL: 9.027405955891947  
## deploy with vllm  
see the end of eval_result file  