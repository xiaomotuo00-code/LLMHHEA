import numpy as np
import pandas as pd


def data_pre():

    dataFile = ''#数据文件
    data = pd.read_csv(dataFile)
    dates = data['Date']
    depth = data['Depth'].values
    

    X = []
    Y = []
    for i in range(len(depth) - 4): 
        X.append(depth[i:i+4])       
        Y.append(depth[i+4])         
    
    X = np.array(X)
    Y = np.array(Y).reshape(-1, 1)
    

    X_mu = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_norm = (X - X_mu) / X_std
    Y_mu = np.mean(Y)
    Y_std = np.std(Y)
    Y_norm = (Y - Y_mu) / Y_std
    

    train_size = int(X.shape[0] * 0.7)#训练集比例
    X_train = X_norm[:train_size, :]
    Y_train = Y_norm[:train_size, :]
    X_test = X_norm[train_size:, :]
    Y_test = Y_norm[train_size:, :]
    

    data_package = {
        'X_train': X_train,
        'Y_train': Y_train,
        'X_test': X_test,
        'Y_test': Y_test,
        'X_norm': X_norm,
        'Y_norm': Y_norm,
        'X_mu': X_mu,
        'X_std': X_std,
        'Y_mu': Y_mu,
        'Y_std': Y_std,
        'train_size': train_size,
        'Y': Y
    }
    return data_package