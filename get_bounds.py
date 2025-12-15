
import numpy as np


def get_uld():

    num_inputs = 4  
    num_rules = 2   
    

    gauss_params_count = num_inputs * 2
    

    sigmoid_params_count = num_inputs * 2
    

    sugeno_params_count = num_rules * (num_inputs + 1)
    

    dim = gauss_params_count + sigmoid_params_count + sugeno_params_count

    lb = np.zeros(dim)
    ub = np.zeros(dim)
    

    param_idx = 0
    

    for i in range(num_inputs):
        lb[param_idx] = -3.0    
        ub[param_idx] = 3.0     
        param_idx += 1
        
        lb[param_idx] = 0.1     
        ub[param_idx] = 2.0     
        param_idx += 1
    

    for i in range(num_inputs):
        lb[param_idx] = 0.1    
        ub[param_idx] = 5.0     
        param_idx += 1
        
        lb[param_idx] = -3.0    
        ub[param_idx] = 3.0     
        param_idx += 1
    

    for i in range(num_rules):
        for j in range(num_inputs + 1):
            lb[param_idx] = -3.0    
            ub[param_idx] = 3.0     
            param_idx += 1
    
    return ub, lb, dim
