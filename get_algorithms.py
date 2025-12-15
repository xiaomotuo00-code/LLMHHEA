import numpy as np
from collections import namedtuple
import matplotlib.pyplot as plt
import get_ANNs
import get_bounds

def Run_Algorithm(Tmax, data_pre):
    # 定义蜜蜂结构体
    Bee = namedtuple('Bee', ['position', 'cost'])
    data_package = data_pre
    var_max, var_min, n_var = get_bounds.get_uld()   
    max_it = Tmax
    n_pop = n_var * 10
    n_onlooker = n_pop
    L = int(0.6 * n_var * n_pop)
    
    # 轮盘赌选择
    def roulette_wheel_selection(P):
        cum_sum = np.cumsum(P)
        return np.where(np.random.rand() <= cum_sum)[0][0]
    
    # 锦标赛选择
    def tournament_selection(costs, k=3):
        indices = np.random.choice(len(costs), k, replace=False)
        return indices[np.argmin(costs[indices])]

    # 初始化种群
    pop = [Bee(position=np.random.uniform(var_min, var_max, n_var), 
           cost=np.inf) for _ in range(n_pop)]
    best_sol = Bee(position=None, cost=np.inf)
    
    # 计算初始成本
    pop = [bee._replace(cost=get_ANNs.Run_ANN(bee.position, data_package, 0)) for bee in pop]
    best_sol = min(pop, key=lambda x: x.cost)
    
    # 放弃计数器
    C = np.zeros(n_pop)
    best_costs = np.zeros(max_it)
    
    # ABC主循环
    for it in range(max_it):
        # 自适应加速系数 (指数衰减)
        a = 1.5 * np.exp(-4 * it / max_it)
        
        # 雇佣蜂阶段 - 加入精英引导
        for i in range(n_pop):
            k = np.random.choice([idx for idx in range(n_pop) if idx != i])
            phi1 = a * np.random.uniform(-1, 1, n_var)
            phi2 = 0.3 * np.random.uniform(0, 1, n_var)
            
            # 动态邻域扰动因子 (基于停滞程度)
            beta = 0.5 + 0.5 * (C[i] / L)
            
            # 混合位置更新策略
            new_pos = np.clip(
                pop[i].position + 
                beta * phi1 * (pop[i].position - pop[k].position) +
                (1 - beta) * phi2 * (best_sol.position - pop[i].position),
                var_min, var_max
            )
            
            new_cost = get_ANNs.Run_ANN(new_pos, data_package, it)
            
            if new_cost <= pop[i].cost:
                pop[i] = Bee(position=new_pos, cost=new_cost)
                C[i] = 0  # 重置停滞计数器
            else:
                C[i] += 1

        # 观察蜂阶段 - 混合选择策略
        costs = np.array([bee.cost for bee in pop])
        F = np.exp(-costs / np.max(costs))  # 标准化处理
        
        # 轮盘赌与锦标赛混合选择
        for _ in range(n_onlooker):
            if np.random.rand() < 0.7:  # 70%概率使用轮盘赌
                P = F / np.sum(F)
                i = roulette_wheel_selection(P)
            else:  # 30%概率使用锦标赛
                i = tournament_selection(costs)
                
            k = np.random.choice([idx for idx in range(n_pop) if idx != i])
            phi = a * np.random.uniform(-1, 1, n_var)
            
            # 精英引导扰动
            new_pos = np.clip(
                pop[i].position + 
                0.6 * phi * (pop[i].position - pop[k].position) +
                0.4 * phi * (best_sol.position - pop[i].position),
                var_min, var_max
            )
            
            new_cost = get_ANNs.Run_ANN(new_pos, data_package, it)
            
            if new_cost <= pop[i].cost:
                pop[i] = Bee(position=new_pos, cost=new_cost)
                C[i] = 0
            else:
                C[i] += 1

        # 侦察蜂阶段 - 动态调整搜索范围
        for i in range(n_pop):
            if C[i] >= L:
                # 根据停滞程度扩大搜索范围
                expansion = 1.0 + 0.5 * (C[i] / L)
                low_bnd = np.maximum(var_min, best_sol.position - expansion * (best_sol.position - var_min))
                up_bnd = np.minimum(var_max, best_sol.position + expansion * (var_max - best_sol.position))
                
                new_pos = np.random.uniform(low_bnd, up_bnd, n_var)
                pop[i] = Bee(position=new_pos, cost=get_ANNs.Run_ANN(new_pos, data_package, it))
                C[i] = 0

        # 更新全局最优
        current_best = min(pop, key=lambda x: x.cost)
        if current_best.cost < best_sol.cost:
            best_sol = current_best
        
        best_costs[it] = best_sol.cost
    
    metrics_arr, Y_train_pred, Y_test_pred = get_ANNs.Run_ANN(best_sol.position, data_package, 8888)
    return metrics_arr[3]