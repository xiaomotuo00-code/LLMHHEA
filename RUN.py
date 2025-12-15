import random
import time
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from openai import OpenAI
import LLH_database
import get_fitness
import data_preprocessing
import LLM_pop
import warnings
import json
warnings.filterwarnings('ignore') 

def print_population_info(population,gBest):
    # 输出所有个体的适应度值
    fitness_str = "  ".join([f"X{i+1}:{individual.fitness:.5f}" for i, individual in enumerate(population)])
    
    # 找出最佳个体
    best_individual = min(population, key=lambda x: x.fitness)
    gBest=best_individual.fitness
    best_str = f"best:{best_individual.LLH_type}-{best_individual.ANN_type} {best_individual.fitness:.5f}"
    
    # 输出所有个体的算法和神经网络组合
    combination_str = "  ".join([f"X{i+1}:{individual.LLH_type}-{individual.ANN_type}" for i, individual in enumerate(population)])
    
    # 组合输出
    print(f"{fitness_str}  {best_str}")
    print(f"{combination_str}")
    return gBest

def initialize_population(Tmax,data,population,pop_size, LLH_types, ANN_types):
    for i in range(pop_size):
        x = random.choice(LLH_types)
        y = random.choice(ANN_types)
        thought,code=LLH_database.switch_Algorithms(x)
        fitness=get_fitness.get_fit(Tmax, data,code,y)
        inl=Individual(LLH_type=x, LLH_idea=thought, LLH_code=code, ANN_type=y, fitness=fitness)
        population.append(inl)
    return population

def mutation_operation(target,meta_heuristic_types, neural_network_types,client,iteration,Tmax):
    mutant = Individual(
        LLH_type=target.LLH_type,
        LLH_idea=target.LLH_idea,
        LLH_code=target.LLH_code,
        ANN_type=target.ANN_type,
        fitness=target.fitness
    )
    
    t=iteration+1

    progress = t / Tmax
    decay_rate = 3  # 控制衰减速度
    exp_factor = 1 - np.exp(-decay_rate * progress)

    meta_weight = 0.5 - 0.4 * exp_factor    
    neural_weight = 0.5 - 0.4 * exp_factor  
    llm_weight = 0.0 + 0.8 * exp_factor     
    mutation_type = random.choices(
        ["meta", "neural", "llm"],
        weights=[meta_weight, neural_weight, llm_weight],
        k=1
    )[0]

    if mutation_type == "meta":

        available_types = [type for type in meta_heuristic_types if type != mutant.LLH_type]
        mutant.LLH_type = random.choice(available_types)
        mutant.LLH_idea,mutant.LLH_code=LLH_database.switch_Algorithms(mutant.LLH_type)

    elif mutation_type == "neural":

        available_nn_types = [type for type in neural_network_types if type != mutant.ANN_type]
        mutant.ANN_type = random.choice(available_nn_types)

    else:

        mutant=LLM_pop.LLM_LLh(mutant,client)

    return mutant, mutation_type

def crossover_operation(target, mutant, allowed_type):
    trial = mutant

    if allowed_type == 'LLH':
        cross_type = 'LLH'
    elif allowed_type == 'ANN':
        cross_type = 'ANN'
    else:
        cross_type = random.choice(['LLH', 'ANN'])

    if cross_type == 'LLH':
        trial.LLH_type = target.LLH_type
        trial.LLH_idea = target.LLH_idea
        trial.LLH_code = target.LLH_code
    else: 
        trial.ANN_type = target.ANN_type

    return trial

def selection_operation(Tmax, data, target, trial, gBest):
    # 评估试验解
    try:
        trial.fitness = get_fitness.get_fit(Tmax,data,trial.LLH_code,trial.ANN_type)
    except:
        trial.fitness = 1000
        with open('get_algorithms.py', 'w', encoding='utf-8') as f:
            f.write('')


    trial_valid = trial.fitness <= gBest
    target_valid = target.fitness <= gBest

    if trial_valid and target_valid:
        if trial.fitness < target.fitness:
            return trial
        elif trial.fitness > target.fitness:
            return target
        else:  # 明确处理相等的情况
            # 可以选择：
            # 1. 随机选择一个
            return random.choice([trial, target])
            # 2. 保持原有解3. 偏好新解
    elif trial_valid:
        return trial
    elif target_valid:
        return target
    else:
        # 如果都大于gBest，基于适应度值计算选择概率
        total_fitness = trial.fitness + target.fitness
        trial_prob = target.fitness / total_fitness  # 适应度值越大，被选中的概率越小
        if random.random() < trial_prob:
            return trial
        else:
            return target

start_time = time.time()
N_pop=4 #外层种群规模
T_pop=20 #外层迭代次数
Tmax=1000
client = OpenAI(api_key="", base_url="")#API_key和base_url
Pm=#变异概率
Pc=#交叉概率
gBest=#初始gBest
data = data_preprocessing.data_pre()
LLH_types = ["PSO","GA","ACO","KOA","ABC"]
ANN_types = ["ELM", "BP", "RBF", "ANFIS","RNN"]

@dataclass

class Individual:
    LLH_type: str                # 算法类型（如"遗传算法"）
    LLH_idea: str                # 算法思想描述
    LLH_code: str                # 代码文本（字符串形式）
    ANN_type: str                # 神经网络类型（如"CNN"）
    fitness: Optional[float] = None    # 适应度值

population: List[Individual]=[]
history = []  # 用于保存每一代的种群信息
population=initialize_population(Tmax,data,population,N_pop,LLH_types,ANN_types)
print("种群初始化：")
gBest=print_population_info(population,gBest)

# 记录初始化个体
init_generation_info = []
for ind in population:
    info = {
        'LLH_type': ind.LLH_type,
        'LLH_idea': ind.LLH_idea,
        'LLH_code': ind.LLH_code,
        'ANN_type': ind.ANN_type,
        'fitness': ind.fitness,
        'mutation_type': None,
        'crossover': False
    }
    init_generation_info.append(info)
history.append(init_generation_info)

for iteration in range(T_pop):
    mutation_types = []
    crossovers = []
    for i in range(N_pop):
        # 变异
        if random.random() < Pm:
            mutant, mutation_type = mutation_operation(population[i], LLH_types, ANN_types, client, iteration, T_pop)
        else:
            mutant = Individual(
                LLH_type=population[i].LLH_type,
                LLH_idea=population[i].LLH_idea,
                LLH_code=population[i].LLH_code,
                ANN_type=population[i].ANN_type,
                fitness=population[i].fitness
            )
            mutation_type = None
        mutation_types.append(mutation_type)  # 记录变异类型

        # 交叉
        if random.random() < Pc:
            crossover_flag = True
            available_indices = [j for j in range(N_pop) if j != i]
            randk = random.choice(available_indices)
            # 根据变异类型限制交叉类型
            if mutation_type in ['meta', 'llm']:
                allowed_type = 'ANN'
            elif mutation_type == 'neural':
                allowed_type = 'LLH'
            else:
                allowed_type = None
            trial = crossover_operation(population[randk], mutant, allowed_type)
        else:
            crossover_flag = False
            trial = mutant
        crossovers.append(crossover_flag)  # 记录交叉标志

        # 选择
        population[i] = selection_operation(Tmax,data,population[i], trial,gBest)
    print("迭代次数："+str(iteration+1))
    gBest=print_population_info(population,gBest)

    # 保存本代所有个体的信息
    generation_info = []
    for idx, ind in enumerate(population):
        info = {
            'LLH_type': ind.LLH_type,
            'LLH_idea': ind.LLH_idea,
            'LLH_code': ind.LLH_code,
            'ANN_type': ind.ANN_type,
            'fitness': ind.fitness,
            'mutation_type': mutation_types[idx],
            'crossover': crossovers[idx]
        }
        generation_info.append(info)
    history.append(generation_info)
            

print("\n最终最优解详细信息：")
print("-" * 50)
best_individual = min(population, key=lambda x: x.fitness)
print(f"算法类型 (LLH_type): {best_individual.LLH_type}")
print(f"神经网络类型 (ANN_type): {best_individual.ANN_type}")
print(f"适应度值 (fitness): {best_individual.fitness:.5f}")
print(f"算法思想 (LLH_idea): {best_individual.LLH_idea}")
print(f"算法代码 (LLH_code):")
print("-" * 20)
print(best_individual.LLH_code)
print("-" * 50)

# 由于有些内容可能不是纯字符串（比如float、None），需要处理
def convert_for_json(obj):
    if isinstance(obj, float):
        return float(obj)
    if obj is None:
        return None
    return str(obj)

# 转换 history 结构为可json序列化
history_json = []
for generation in history:
    gen_json = []
    for ind in generation:
        gen_json.append({
            'LLH_type': ind['LLH_type'],
            'LLH_idea': ind['LLH_idea'],
            'LLH_code': ind['LLH_code'],
            'ANN_type': ind['ANN_type'],
            'fitness': ind['fitness'] if ind['fitness'] is not None else None,
            'mutation_type': ind.get('mutation_type', None),
            'crossover': ind.get('crossover', False)
        })
    history_json.append(gen_json)

# 保存为json文件
with open('', 'w', encoding='utf-8') as f:
    json.dump(history_json, f, ensure_ascii=False, indent=2)

end_time = time.time()
run_time = end_time - start_time
print(f"\n程序运行时间: {run_time:.2f} 秒")