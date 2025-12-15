import numpy as np
import get_algorithms
import ANN_database
import importlib
import get_ANNs
import get_bounds



def get_fit(Tmax,data_P,LLH_code,ANN_type):
    all_fitness = []
    with open('get_algorithms.py', 'w', encoding='utf-8') as f:
            f.write(LLH_code)
    ANN_database.Select_ANNs(ANN_type)
    importlib.reload(get_algorithms)
    importlib.reload(get_ANNs)
    importlib.reload(get_bounds)

    for i in range(20):

        best_score = get_algorithms.Run_Algorithm(Tmax, data_P)
        all_fitness.append(best_score)



    all_fitness = np.array(all_fitness)
    avg_fitness = np.mean(all_fitness)
    return avg_fitness