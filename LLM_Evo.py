from openai import OpenAI


def LLME(code,thought,strategy,client):


    prompt = f"""我在用元启发式算法优化神经网络参数，为了获得更好的优化效果，需要对所给元启发式算法进行改进。

    算法思想：{thought}
    算法代码：{code} 

    {strategy}
    用一段话描述改进后的算法思想并用python代码实现。所给启发式算法的函数命名、输入输出、以及所出现的函数调用不能发生改变，在此基础之上实现对算法的改进。
    注意：最终输出为改进后的算法思想和生成的python代码，代码可给出一定的注释，不必输出额外的解释。输出形式如下：改进后的算法思想：... 改进后的Python代码：...
    """
    #print(prompt)
    response = client.chat.completions.create(
        model="deepseek-reasoner",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": prompt},
    ],
        max_tokens=10000,
        temperature=0.7,
        stream=False
    )
    output=response.choices[0].message.content
    #print(output)
    idea_start = output.find("改进后的算法思想：") + len("改进后的算法思想：")
    code_start = output.find("改进后的Python代码：") 

    algorithm_idea = output[idea_start:code_start].strip()
    code_start = output.find("改进后的Python代码：") +len("改进后的Python代码：")
    algorithm_code = output[code_start:].strip()
    if algorithm_code.startswith("```python"): 
             algorithm_code = algorithm_code[len("```python"):].strip()
    if algorithm_code.endswith("```"):
            algorithm_code = algorithm_code[:-len("```")].strip()

    return algorithm_idea,algorithm_code
