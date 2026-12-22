import builtins
import json
import re
from importlib.metadata import version
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

# 复用 step3 的运行函数（超时、截断、清理临时路径）和 step4 的打印工具
from step3_run_code_tool import get_client, run_python_code
from step4_langgraph_flow import preview_value


MODEL_NAME = "deepseek-flash"


# ---------- 分类结果 ----------

CATEGORY_EXCEPTION = "exception"      # returncode != 0
CATEGORY_LOGIC_ERROR = "logic_error"  # returncode == 0，但输出与预期不符
CATEGORY_CORRECT = "correct"          # returncode == 0，输出与预期一致
CATEGORY_UNVERIFIED = "unverified"    # returncode == 0，没有提供预期输出

# 第一步：取候选名。异常行顶格书写，名字后面紧跟 ": " 或直接行尾，
# 例如 "IndexError: list index out of range"、"StopIteration"
# traceback 里的代码行有缩进；"Traceback (most recent call last):" 名字后面是空格，都不会被匹配
EXCEPTION_CANDIDATE_PATTERN = re.compile(r"^([A-Za-z_][\w.]*)(?::\s|$)")
# 第二步的第三类：不是内置异常、也没有模块前缀时，只认这些后缀（例如 __main__ 里定义的 MyError）
EXCEPTION_NAME_SUFFIXES = ("Error", "Exception", "Interrupt", "Exit")


# ---------- 状态定义 ----------

class DiagnoseState(TypedDict):
    code: str
    expected_output: str  # 可为空字符串，空表示没有提供预期输出
    run_result: dict
    category: str
    error_type: str
    diagnosis: str


# ---------- 提示词 ----------

FOUR_SECTION_FORMAT = """请严格按照以下四段结构输出，段落标题必须原样保留，顺序不能改变，也不要添加其他段落：

【报错类型】
说明这是什么类型的错误，以及这类错误通常意味着什么。

【根因定位】
结合代码和真实运行结果，指出出错的具体位置（哪一行、哪个变量或哪个调用），并解释为什么会出错。

【排查思路】
分步骤给出学习者可以自己动手验证的排查方法，例如打印哪些变量、检查哪些条件。
每一步只观察当前代码的状态，不要让学习者先套用修复后的写法再看问题是否消失。

【修改方向】
说明应该从哪个方向修改代码，可以给出一到两行示意代码。
"""

COMMON_RULES = """
必须遵守的规则：
1. 事实以运行结果为准：提到的行号、变量的值和类型、元素个数，都必须能在【我的代码】和运行结果里核对上；不确定的就不写具体值。【我的代码】每行开头的“数字|”是行号，提到行号时以它为准，不要自己数；示意代码里不要带这个前缀。
2. 排查只观察，不修复：【排查思路】的每一步只用来观察当前代码的状态（例如打印变量的值、类型、长度，或另写一小段独立实验），每一步的验证目的不同。不能先改成修复后的写法再看问题是否消失，哪怕说是为了验证；修复方案只写在【修改方向】里。
3. 插入的观察代码必须能直接运行：每个插入点写成“在第 X 行前面插入，缩进和第 X 行相同”，并且第 X 行在出问题的那次运行中一定会执行到；插入代码用到的名字，必须在第 X 行所在的同一个函数（或模块顶层）里、第 X 行之前已经赋值，不在函数外面读取或修改函数内部的局部变量；插入的代码不能引发新的报错或改变原程序的流程，打印的内容要能直接看出要验证的值。插进原程序的观察和另写的独立实验分成不同步骤。
4. 只修根因，只给一种方向：【修改方向】只针对本次问题的根因给出一种修改思路，不附加处理其他情况的防御性写法（例如判断除数是否为 0），用文字描述也不行。
5. 引导而不代写：语言简洁，面向初学者；示意代码每个代码块最多 2 行，不能给出整个函数或整段改好的程序，需要更多行才能说清的内容改用文字描述。
6. 面向初学者，不要把运行结果的内部字段名写进诊断：不要出现 returncode、stdout、stderr（包括“returncode 为 0”“returncode=1”这类写法）。需要说明时，改用“程序正常运行（没有报错）”“程序运行退出，出现异常”“运行输出”“报错信息”等自然表述。
"""

EXCEPTION_SYSTEM_PROMPT = """你是一名经验丰富、耐心的编程辅导助手，负责帮助学习者排查程序报错。

你会收到学习者的代码、这段代码被真实运行后的结果（是否正常结束、运行输出、报错信息），以及程序识别出的异常类型。
请以真实运行结果为依据进行分析，不要凭空猜测报错内容。
- 如果是 SyntaxError 或 IndentationError：说明代码在解析阶段就失败了，一行都没有执行。
- 如果是 TimeoutError：说明代码运行超时被强制终止，重点检查循环的退出条件。

""" + FOUR_SECTION_FORMAT + COMMON_RULES

LOGIC_SYSTEM_PROMPT = """你是一名经验丰富、耐心的编程辅导助手，负责帮助学习者排查逻辑错误。

学习者的代码运行时没有报错，但实际输出和学习者给出的预期输出不一致。
请对比实际输出和预期输出，推断是哪一步计算或判断出了问题。【报错类型】一段请写明这是“逻辑错误”：程序能运行，但结果不对。

""" + FOUR_SECTION_FORMAT + COMMON_RULES

SUCCESS_SYSTEM_PROMPT = """你是一名经验丰富、耐心的编程辅导助手。

学习者的代码运行时没有报错。你会收到代码、实际输出和验证状态。

请严格按照以下三段结构输出，段落标题必须原样保留，顺序不能改变，也不要添加其他段落：

【运行结果】
简要说明代码运行成功，以及实际输出是什么。

【验证情况】
- 验证状态为“已验证”时：说明实际输出与预期输出一致，逻辑在这组输入下是正确的。
- 验证状态为“未验证”时：明确说明目前只能确认代码没有报错，无法判断逻辑是否正确，因为学习者没有提供预期输出。

【下一步建议】
- 已验证：可以建议再换几组输入（例如边界情况）测试。
- 未验证：提示学习者补充预期输出（expected_output），并举例说明预期输出应该怎么写。
""" + COMMON_RULES

EXCEPTION_USER_TEMPLATE = """请根据下面的代码和真实运行结果进行诊断。

【识别出的异常类型】
__ERROR_TYPE__

【运行结果】
__RUN_RESULT__

【我的代码】
__CODE__
"""

LOGIC_USER_TEMPLATE = """我的代码运行没有报错，但输出和预期不一致，请帮我诊断。

【实际输出】
__ACTUAL_OUTPUT__

【预期输出】
__EXPECTED_OUTPUT__

【我的代码】
__CODE__
"""

SUCCESS_USER_TEMPLATE = """我的代码运行成功了，请说明运行情况。

【验证状态】
__VERIFY_STATUS__

【实际输出】
__ACTUAL_OUTPUT__

【我的代码】
__CODE__
"""


# ---------- 工具函数 ----------

def is_exception_name(name: str) -> bool:
    """第二步：候选名只在三种情况下算异常名。"""
    # 1. 内置异常（含 StopIteration、各种 Warning 等不以 Error 结尾的）
    builtin_object = getattr(builtins, name, None)
    if isinstance(builtin_object, type) and issubclass(builtin_object, BaseException):
        return True
    # 2. 带模块前缀，例如 mypkg.errors.BadInput；最后一段要求大写开头（类名），
    #    避免把 stderr 里单独一行的 config.yaml 这类文本当成异常
    parts = name.split(".")
    if len(parts) >= 2 and all(part.isidentifier() for part in parts) and parts[-1][:1].isupper():
        return True
    # 3. 原来的后缀集合
    return name.endswith(EXCEPTION_NAME_SUFFIXES)


def extract_exception_name(stderr_text: str) -> str:
    """从下往上找第一行顶格的异常行，返回异常名，例如 IndexError。"""
    # 不先 strip：保留 "KeyError: " 这类消息为空白时冒号后的空格，让 (?::\s|$) 能匹配
    for line in reversed(stderr_text.splitlines()):
        match = EXCEPTION_CANDIDATE_PATTERN.match(line)
        if match and is_exception_name(match.group(1)):
            # 带模块前缀时只保留类名，例如 __main__.MyError → MyError
            return match.group(1).split(".")[-1]
    return "未知异常（非零退出，stderr 中没有找到异常名）"


def normalize_output(text: str) -> str:
    """统一换行符并去掉首尾空白，用于比较输出。"""
    return text.replace("\r\n", "\n").strip()


def call_model(system_prompt: str, user_prompt: str) -> str:
    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        reasoning_effort="none",
    )
    return response.choices[0].message.content or ""


# ---------- 节点 ----------

def run_node(state: DiagnoseState) -> dict:
    """真实运行代码，把结果写入 run_result。"""
    return {"run_result": run_python_code(state["code"])}


def classify_node(state: DiagnoseState) -> dict:
    """三层判断：先看 returncode，再看有没有预期输出，最后比较输出。"""
    run_result = state["run_result"]

    if run_result["returncode"] != 0:
        return {
            "category": CATEGORY_EXCEPTION,
            "error_type": extract_exception_name(run_result["stderr"]),
        }

    expected_output = normalize_output(state.get("expected_output") or "")
    if not expected_output:
        return {"category": CATEGORY_UNVERIFIED, "error_type": ""}

    actual_output = normalize_output(run_result["stdout"])
    if actual_output != expected_output:
        return {"category": CATEGORY_LOGIC_ERROR, "error_type": "逻辑错误（输出与预期不符）"}

    return {"category": CATEGORY_CORRECT, "error_type": ""}


def add_line_numbers(code: str) -> str:
    """给代码每行加上行号前缀，让模型直接引用行号，不用自己数。"""
    code_lines = code.split("\n")
    return "\n".join(f"{line_number:>2}| {line}" for line_number, line in enumerate(code_lines, start=1))


def exception_diagnose_node(state: DiagnoseState) -> dict:
    run_result_text = json.dumps(state["run_result"], ensure_ascii=False, indent=2)
    # 先替换其他占位符，最后替换代码，避免用户代码里的文字被误替换
    user_prompt = EXCEPTION_USER_TEMPLATE.replace("__ERROR_TYPE__", state["error_type"])
    user_prompt = user_prompt.replace("__RUN_RESULT__", run_result_text)
    user_prompt = user_prompt.replace("__CODE__", add_line_numbers(state["code"]))
    return {"diagnosis": call_model(EXCEPTION_SYSTEM_PROMPT, user_prompt)}


def logic_diagnose_node(state: DiagnoseState) -> dict:
    user_prompt = LOGIC_USER_TEMPLATE.replace("__ACTUAL_OUTPUT__", state["run_result"]["stdout"].strip())
    user_prompt = user_prompt.replace("__EXPECTED_OUTPUT__", state["expected_output"].strip())
    user_prompt = user_prompt.replace("__CODE__", add_line_numbers(state["code"]))
    return {"diagnosis": call_model(LOGIC_SYSTEM_PROMPT, user_prompt)}


def success_node(state: DiagnoseState) -> dict:
    if state["category"] == CATEGORY_CORRECT:
        verify_status = "已验证：实际输出与预期输出一致"
    else:
        verify_status = "未验证：学习者没有提供预期输出"

    user_prompt = SUCCESS_USER_TEMPLATE.replace("__VERIFY_STATUS__", verify_status)
    user_prompt = user_prompt.replace("__ACTUAL_OUTPUT__", state["run_result"]["stdout"].strip() or "(无输出)")
    user_prompt = user_prompt.replace("__CODE__", add_line_numbers(state["code"]))
    return {"diagnosis": call_model(SUCCESS_SYSTEM_PROMPT, user_prompt)}


# ---------- 构建状态图 ----------

def route_by_category(state: DiagnoseState) -> str:
    return state["category"]


def build_graph():
    """START -> run_node -> classify_node -> 三个分支之一 -> END"""
    graph_builder = StateGraph(DiagnoseState)
    graph_builder.add_node("run_node", run_node)
    graph_builder.add_node("classify_node", classify_node)
    graph_builder.add_node("exception_diagnose_node", exception_diagnose_node)
    graph_builder.add_node("logic_diagnose_node", logic_diagnose_node)
    graph_builder.add_node("success_node", success_node)

    graph_builder.add_edge(START, "run_node")
    graph_builder.add_edge("run_node", "classify_node")
    graph_builder.add_conditional_edges(
        "classify_node",
        route_by_category,
        {
            CATEGORY_EXCEPTION: "exception_diagnose_node",
            CATEGORY_LOGIC_ERROR: "logic_diagnose_node",
            CATEGORY_CORRECT: "success_node",
            CATEGORY_UNVERIFIED: "success_node",
        },
    )
    graph_builder.add_edge("exception_diagnose_node", END)
    graph_builder.add_edge("logic_diagnose_node", END)
    graph_builder.add_edge("success_node", END)

    return graph_builder.compile()


# ---------- 批量测试 ----------

FOUR_SECTION_TITLES = ["【报错类型】", "【根因定位】", "【排查思路】", "【修改方向】"]
SUCCESS_SECTION_TITLES = ["【运行结果】", "【验证情况】", "【下一步建议】"]

CORRECT_AVERAGE_CODE = (
    "def get_average(numbers):\n"
    "    total = 0\n"
    "    for num in numbers:\n"
    "        total += num\n"
    "    return total / len(numbers)\n"
    "\n"
    "scores = [80, 90, 100]\n"
    "print(get_average(scores))"
)

TEST_CASES = [
    {
        "name": "索引错误（IndexError）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_output": "",
        "code": (
            "def get_third(items):\n"
            "    return items[2]\n"
            "\n"
            "data = [1, 2]\n"
            "print(get_third(data))"
        ),
    },
    {
        "name": "语法错误（函数定义少了冒号）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_output": "",
        "code": (
            "def check_score(score)\n"
            "    if score >= 60:\n"
            "        return \"及格\"\n"
            "    return \"不及格\"\n"
            "\n"
            "print(check_score(75))"
        ),
    },
    {
        "name": "类型错误（字符串和整数相加）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_output": "",
        "code": (
            "count = \"1\"\n"
            "total = count + 1\n"
            "print(total)"
        ),
    },
    {
        "name": "除零错误（空列表求平均）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_output": "",
        "code": (
            "def get_average(numbers):\n"
            "    return sum(numbers) / len(numbers)\n"
            "\n"
            "print(get_average([]))"
        ),
    },
    {
        "name": "逻辑错误（除以了 len() - 1）",
        "expected_category": CATEGORY_LOGIC_ERROR,
        "expected_output": "90.0",
        "code": (
            "def get_average(numbers):\n"
            "    total = 0\n"
            "    for num in numbers:\n"
            "        total += num\n"
            "    return total / (len(numbers) - 1)\n"
            "\n"
            "scores = [80, 90, 100]\n"
            "print(get_average(scores))"
        ),
    },
    {
        "name": "运行正确（输出与预期一致）",
        "expected_category": CATEGORY_CORRECT,
        "expected_output": "90.0",
        "code": CORRECT_AVERAGE_CODE,
    },
    {
        "name": "运行成功但没有预期输出",
        "expected_category": CATEGORY_UNVERIFIED,
        "expected_output": "",
        "code": CORRECT_AVERAGE_CODE,
    },
    {
        "name": "死循环（超时 + 海量输出）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_output": "",
        "code": (
            "while True:\n"
            "    print(1)"
        ),
    },
]


def run_case(graph, test_case: dict) -> dict:
    """跑一个用例，打印每个节点对 state 的更新，返回最终 state。"""
    initial_state = {
        "code": test_case["code"],
        "expected_output": test_case["expected_output"],
        "run_result": {},
        "category": "",
        "error_type": "",
        "diagnosis": "",
    }
    current_state = dict(initial_state)

    for step_output in graph.stream(initial_state, stream_mode="updates"):
        for node_name, state_update in step_output.items():
            current_state.update(state_update)
            print(f"---------- {node_name} 执行后 ----------")
            print(f"更新的字段：{list(state_update.keys())}")
            print(json.dumps(preview_value(state_update), ensure_ascii=False, indent=2))
            print()

    return current_state


def check_sections(category: str, diagnosis: str) -> str:
    """异常和逻辑错误检查四段标题，运行成功检查三段标题。"""
    if category in (CATEGORY_CORRECT, CATEGORY_UNVERIFIED):
        required_titles = SUCCESS_SECTION_TITLES
    else:
        required_titles = FOUR_SECTION_TITLES

    missing_titles = [title for title in required_titles if title not in diagnosis]
    if not missing_titles:
        return "完整"
    return "缺少 " + "、".join(missing_titles)


if __name__ == "__main__":
    print(f"langgraph 版本：{version('langgraph')}")
    print()

    graph = build_graph()
    summary_rows = []

    for case_index, test_case in enumerate(TEST_CASES, start=1):
        print("#" * 50)
        print(f"用例 {case_index}：{test_case['name']}")
        print("#" * 50)
        print(test_case["code"])
        print(f"预期输出：{test_case['expected_output'] or '(未提供)'}")
        print()

        try:
            final_state = run_case(graph, test_case)
        except Exception as error:
            print(f"调用失败：{error}")
            print()
            summary_rows.append(f"用例 {case_index}｜{test_case['name']}｜调用失败：{error}")
            continue

        print("========== 最终诊断结果 ==========")
        print(final_state["diagnosis"])
        print()

        category = final_state["category"]
        category_check = "符合" if category == test_case["expected_category"] else f"不符（预期 {test_case['expected_category']}）"
        summary_rows.append(
            f"用例 {case_index}｜{test_case['name']}"
            f"｜returncode={final_state['run_result'].get('returncode', '-')}"
            f"｜分类={category}（{category_check}）"
            f"｜异常名={final_state['error_type'] or '-'}"
            f"｜结构：{check_sections(category, final_state['diagnosis'])}"
        )

    print("=" * 50)
    print("汇总")
    print("=" * 50)
    for row in summary_rows:
        print(row)
