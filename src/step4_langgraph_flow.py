import json
from importlib.metadata import version
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

# 复用 step3 中已带超时和输出截断的运行函数
from step3_run_code_tool import get_client, run_python_code


MODEL_NAME = "deepseek-flash"

PREVIEW_CHARS = 200


# ---------- 状态定义 ----------

class DiagnoseState(TypedDict):
    code: str
    run_result: dict
    diagnosis: str


SYSTEM_PROMPT = """你是一名经验丰富、耐心的编程辅导助手，负责帮助学习者排查程序报错。

你会收到学习者的代码，以及这段代码被真实运行后的结果（是否正常结束、运行输出和报错信息）。
请以真实运行结果为依据进行分析，不要凭空猜测报错内容。如果代码运行成功，也要说明这一点，并检查输出是否符合常理。

请严格按照以下四段结构输出，段落标题必须原样保留，顺序不能改变，也不要添加其他段落：

【报错类型】
说明这是什么类型的错误，以及这类错误通常意味着什么。

【根因定位】
结合代码和真实运行结果，指出出错的具体位置（哪一行、哪个变量或哪个调用），并解释为什么会出错。

【排查思路】
分步骤给出学习者可以自己动手验证的排查方法，例如打印哪些变量、检查哪些条件。

【修改方向】
说明应该从哪个方向修改代码，可以给出一到两行示意代码。

必须遵守的规则：
1. 不要直接输出完整的修复后代码，也不要重写整个函数或整个程序。
2. 示意代码最多一到两行，只用于说明思路。
3. 语言简洁清晰，面向初学者，重点是引导学习者自己理解和修改。
4. 不要把运行结果的内部字段名写进诊断，不要出现 returncode、stdout、stderr 这类字段名；需要说明时改用“程序正常运行（没有报错）”“程序运行退出，出现异常”“运行输出”“报错信息”等自然表述。
"""


USER_TEMPLATE = """请根据下面的代码和真实运行结果进行诊断。

【我的代码】
__CODE__

【运行结果】
__RUN_RESULT__
"""


# ---------- 节点 ----------

def run_node(state: DiagnoseState) -> dict:
    """真实运行代码，把结果写入 run_result。"""
    run_result = run_python_code(state["code"])
    return {"run_result": run_result}


def diagnose_node(state: DiagnoseState) -> dict:
    """把代码和运行结果发给模型，生成四段式诊断。"""
    run_result_text = json.dumps(state["run_result"], ensure_ascii=False, indent=2)
    user_prompt = USER_TEMPLATE.replace("__CODE__", state["code"])
    user_prompt = user_prompt.replace("__RUN_RESULT__", run_result_text)

    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        reasoning_effort="none",
    )
    diagnosis_text = response.choices[0].message.content or ""
    return {"diagnosis": diagnosis_text}


# ---------- 构建状态图 ----------

def build_graph():
    """START -> run_node -> diagnose_node -> END"""
    graph_builder = StateGraph(DiagnoseState)
    graph_builder.add_node("run_node", run_node)
    graph_builder.add_node("diagnose_node", diagnose_node)

    graph_builder.add_edge(START, "run_node")
    graph_builder.add_edge("run_node", "diagnose_node")
    graph_builder.add_edge("diagnose_node", END)

    return graph_builder.compile()


def preview_value(value):
    """打印用：长字符串只显示前若干字符。"""
    if isinstance(value, str) and len(value) > PREVIEW_CHARS:
        return value[:PREVIEW_CHARS] + f"...（共 {len(value)} 字符）"
    if isinstance(value, dict):
        return {key: preview_value(item) for key, item in value.items()}
    return value


if __name__ == "__main__":
    print(f"langgraph 版本：{version('langgraph')}")
    print(f"langchain-core 版本：{version('langchain-core')}")
    print()

    test_code = (
        "def get_third(items):\n"
        "    return items[2]\n"
        "\n"
        "data = [1, 2]\n"
        "print(get_third(data))"
    )

    initial_state = {
        "code": test_code,
        "run_result": {},
        "diagnosis": "",
    }

    print("========== 初始 state ==========")
    print(json.dumps(preview_value(initial_state), ensure_ascii=False, indent=2))
    print()

    graph = build_graph()
    current_state = dict(initial_state)

    # stream_mode="updates"：每个节点执行完，返回该节点对 state 的更新
    for step_output in graph.stream(initial_state, stream_mode="updates"):
        for node_name, state_update in step_output.items():
            current_state.update(state_update)
            print(f"========== {node_name} 执行后 ==========")
            print(f"更新的字段：{list(state_update.keys())}")
            print(json.dumps(preview_value(state_update), ensure_ascii=False, indent=2))
            print()

    print("========== 最终诊断结果 ==========")
    print(current_state["diagnosis"])
