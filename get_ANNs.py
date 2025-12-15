
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def Run_ANN(params, data_package,t):
    # 从数据包中提取预处理数据
    X_train = data_package['X_train']
    Y_train = data_package['Y_train']
    X_test = data_package['X_test']
    Y_test = data_package['Y_test']
    Y_mu = data_package['Y_mu']  
    Y_std = data_package['Y_std']
    train_size = data_package['train_size']
    Y = data_package['Y']

    # ANFIS配置参数
    num_inputs = 4
    num_rules = 2

    # 解析参数
    param_idx = 0

    # 高斯隶属函数参数（4个输入，每个有2个参数）
    gauss_params = np.zeros((num_inputs, 2))
    for i in range(num_inputs):
        gauss_params[i, 0] = params[param_idx]     # 均值
        gauss_params[i, 1] = params[param_idx+1]   # 标准差
        param_idx += 2

    # S形隶属函数参数（4个输入，每个有2个参数）
    sigmoid_params = np.zeros((num_inputs, 2))
    for i in range(num_inputs):
        sigmoid_params[i, 0] = params[param_idx]     # 斜率
        sigmoid_params[i, 1] = params[param_idx+1]   # 中心
        param_idx += 2

    # Sugeno输出参数（2条规则，每条有5个参数：4个输入 + 1个常数）
    sugeno_params = np.reshape(params[param_idx:], (num_rules, num_inputs + 1))

    try:
        # 向量化ANFIS推理函数
        def anfis_inference_vectorized(X, gauss_params, sigmoid_params, sugeno_params, n_inputs, n_rules):
            batch_size = X.shape[0]
            
            # 初始化隶属度矩阵
            mu_gauss = np.zeros((batch_size, n_inputs))
            mu_sigmoid = np.zeros((batch_size, n_inputs))
            
            # 计算所有样本的隶属度（向量化）
            for j in range(n_inputs):
                # 高斯隶属函数参数
                mu = gauss_params[j, 0]
                sigma = max(gauss_params[j, 1], 0.01)  # 确保sigma为正
                
                # 向量化计算高斯隶属度
                # 使用np.clip()限制指数范围，防止溢出
                mu_gauss[:, j] = np.exp(-0.5 * np.clip(((X[:, j] - mu) / sigma)**2, -88, 88))
                
                # S形隶属函数参数
                a = np.clip(sigmoid_params[j, 0], 0.1, 10.0)  # 限制斜率范围
                c = sigmoid_params[j, 1]
                
                # 向量化计算S形隶属度，并确保数值稳定性
                z = np.clip(-a * (X[:, j] - c), -88, 88)  # 防止溢出/下溢
                mu_sigmoid[:, j] = 1 / (1 + np.exp(z))
            
            # 计算规则激活度（向量化）
            # 规则1：所有输入使用高斯隶属函数
            w1 = np.prod(mu_gauss, axis=1)
            
            # 规则2：所有输入使用S形隶属函数
            w2 = np.prod(mu_sigmoid, axis=1)
            
            # 规则权重归一化，确保数值稳定性
            w_sum = w1 + w2
            # 将零替换为小正数
            w_sum = np.maximum(w_sum, 1e-10)
            
            w1_norm = w1 / w_sum
            w2_norm = w2 / w_sum
            
            # 计算每条规则的输出（Sugeno线性输出）
            y1 = np.dot(X, sugeno_params[0, :n_inputs]) + sugeno_params[0, n_inputs]
            y2 = np.dot(X, sugeno_params[1, :n_inputs]) + sugeno_params[1, n_inputs]
            
            # 加权平均得到最终输出
            y_pred = w1_norm * y1 + w2_norm * y2
            
            # 检查NaN值并处理
            if np.isnan(y_pred).any():
                # 用备用值替换NaN（例如，非NaN预测的平均值）
                non_nan_mean = np.nanmean(y_pred)
                if np.isnan(non_nan_mean):  # 如果所有值都是NaN
                    y_pred = np.zeros_like(y_pred)  # 默认为零
                else:
                    y_pred = np.nan_to_num(y_pred, nan=non_nan_mean)
            
            return y_pred
        
        # 训练集预测（向量化）
        Y_train_pred = anfis_inference_vectorized(X_train, gauss_params, sigmoid_params, sugeno_params, num_inputs, num_rules)
        
        # 测试集预测（向量化）
        Y_test_pred = anfis_inference_vectorized(X_test, gauss_params, sigmoid_params, sugeno_params, num_inputs, num_rules)
        
        # 反归一化预测结果
        Y_train_pred_denorm = Y_train_pred * Y_std + Y_mu
        Y_train_pred_denorm= Y_train_pred_denorm.reshape(-1, 1)
        #Y_train_actual_denorm = Y_train * Y_std + Y_mu
        Y_test_pred_denorm = Y_test_pred * Y_std + Y_mu
        Y_test_pred_denorm = Y_test_pred_denorm.reshape(-1, 1)
        #Y_test_actual_denorm = Y_test * Y_std + Y_mu
        Y_train_actual_denorm = Y[:train_size]
        Y_test_actual_denorm = Y[train_size:]
        
        # ===== 定义评估指标计算函数 =====
        def calculate_rmse(y_true, y_pred):
            return np.sqrt(mean_squared_error(y_true, y_pred))
        
        def calculate_mae(y_true, y_pred):
                    return mean_absolute_error(y_true, y_pred)
        
        def calculate_mape(y_true, y_pred, epsilon=1e-10):
            absolute_percentage = np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))
            return np.mean(absolute_percentage) * 100


        if t==8888:
        
            # ===== 计算所有六个指标 =====
            train_RMSE = calculate_rmse(Y_train_actual_denorm, Y_train_pred_denorm)
            train_MAE = calculate_mae(Y_train_actual_denorm, Y_train_pred_denorm)
            train_MAPE = calculate_mape(Y_train_actual_denorm, Y_train_pred_denorm)
            
            test_RMSE = calculate_rmse(Y_test_actual_denorm, Y_test_pred_denorm)
            test_MAE = calculate_mae(Y_test_actual_denorm, Y_test_pred_denorm)
            test_MAPE = calculate_mape(Y_test_actual_denorm, Y_test_pred_denorm)
            
            # 创建指标数组
            metrics_arr = np.array([
                train_RMSE, train_MAE, train_MAPE,
                test_RMSE, test_MAE, test_MAPE
            ])
            
            return metrics_arr,Y_train_pred_denorm ,Y_test_pred_denorm
        else:
            train_RMSE = calculate_rmse(Y_train_actual_denorm, Y_train_pred_denorm)
            return train_RMSE
        
    except Exception as e:
        # 创建NaN数组表示失败
        metrics_arr = np.array([np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])
        Y_train_pred_denorm = np.full(len(Y_train), np.nan)
        Y_test_pred_denorm = np.full(len(Y_test), np.nan)
        
        return metrics_arr, Y_train_pred_denorm, Y_test_pred_denorm
