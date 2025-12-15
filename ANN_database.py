def Select_ANNs(ANN):
    if ANN=="ELM":
        get_ulb=f""" """#ELM的边界
        ANN_code=f""" """#ELM的代码
    elif ANN =="BP":
        get_ulb=f""" """
        ANN_code=f""" """      
    elif ANN=="RBF":
        get_ulb=f""" """
        ANN_code=f""" """ 
    elif ANN=="ANFIS":
        get_ulb=f""" """
        ANN_code=f""" """
    elif ANN=="RNN":
        get_ulb=f""" """
        ANN_code=f""" """
    else:
        return "默认处理"
    

    with open('get_ANNs.py', 'w', encoding='utf-8') as f:
        f.write(ANN_code)
    with open('get_bounds.py', 'w', encoding='utf-8') as f:
        f.write(get_ulb)
# 文件不存在会自动创建，存在则覆盖
#Select_ANNs("ELM")