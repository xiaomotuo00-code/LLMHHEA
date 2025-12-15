import random
import LLM_Evo

def LLM_LLh(target,client):
    
    E1="基于算法原有结构提出一种改进版本，以提高其在优化问题中的性能（如收敛速度、跳出局部最优的能力等）。"
    E2="根据算法的主要参数配置（例如交叉概率、变异概率、温度衰减率等），分析该配置在优化任务中的可能问题，并更改或微调参数设置。"
    E3="分析并识别所给启发式算法中的主要组成部分，识别是否存在冗余、重复或低效的部分，并进行一定的简化。"
    
    randx = random.random()  
    if randx < 0.6:       
        strategy=E1      
    elif randx < 0.8:      
        strategy=E2        
    else:                 
        strategy=E3    
    
    target.LLH_idea,target.LLH_code=LLM_Evo.LLME(target.LLH_code,target.LLH_idea,strategy,client)

    return target
    