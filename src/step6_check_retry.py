import json
import re
import sys
from importlib.metadata import version
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

# 复用 step4 的打印工具，以及 step5 的分类常量、提示词、运行节点、分类节点和测试用例
from step4_langgraph_flow import preview_value
from step5_branch_flow import (
    CATEGORY_CORRECT,
    CATEGORY_EXCEPTION,
    CATEGORY_LOGIC_ERROR,
    CATEGORY_UNVERIFIED,
    EXCEPTION_SYSTEM_PROMPT,
    EXCEPTION_USER_TEMPLATE,
    FOUR_SECTION_TITLES,
    LOGIC_SYSTEM_PROMPT,
    LOGIC_USER_TEMPLATE,
    SUCCESS_SECTION_TITLES,
    SUCCESS_SYSTEM_PROMPT,
    SUCCESS_USER_TEMPLATE,
    TEST_CASES,
    call_model,
    classify_node,
    run_node,
)


# ---------- 检查与重试配置 ----------

MAX_RETRIES = 2                # 首次诊断之外最多重试 2 次，即最多调用模型 3 次
MAX_LINES_PER_CODE_BLOCK = 2   # 每个代码块最多 2 行非空代码（"一两行示意"）

# 匹配 ``` 围起来的代码块，捕获代码内容
CODE_BLOCK_PATTERN = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)

# 含中文的行视为正文说明，不算代码
CJK_PATTERN = re.compile(r"[一-鿿]")

# 看起来像 Python 代码的一行：常见语句开头、赋值语句或函数调用
CODE_LINE_PATTERN = re.compile(
    r"^(def |class |return\b|if .*:$|elif .*:$|else:$|for .*:$|while .*:$"
    r"|try:$|except\b.*:$|finally:$|with .*:$|import |from \S+ import |raise\b)"
    r"|^[A-Za-z_][\w.\[\]]*\s*[+\-*/]?=\s*\S"
    r"|^[A-Za-z_][\w.]*\(.*\)$"
)

ROUTE_PASSED = "passed"
ROUTE_GIVE_UP = "give_up"

# 诊断节点通过这个变量调用模型；自测时会临时换成假模型
model_caller = call_model


# ---------- 状态定义 ----------

class DiagnoseState(TypedDict):
    code: str
    expected_output: str
    run_result: dict
    category: str
    error_type: str
    diagnosis: str
    attempt_count: int          # 已调用模型诊断的次数
    check_passed: bool
    check_problems: list[str]   # 上一次检查发现的问题，重试时反馈给模型


# ---------- 检查规则 ----------

def get_required_titles(category: str) -> list[str]:
    if category in (CATEGORY_CORRECT, CATEGORY_UNVERIFIED):
        return SUCCESS_SECTION_TITLES
    return FOUR_SECTION_TITLES


def is_code_line(line: str) -> bool:
    text = line.strip().strip("`").strip()
    if not text or CJK_PATTERN.search(text):
        return False
    return bool(CODE_LINE_PATTERN.match(text))


def find_unfenced_code_runs(diagnosis: str) -> list[int]:
    """去掉代码块后，找出正文里连续代码行超过限制的段，返回每段的行数。"""
    prose_text = CODE_BLOCK_PATTERN.sub("\n", diagnosis)
    long_runs = []
    current_run = 0
    for line in prose_text.splitlines():
        if not line.strip():
            continue  # 空行不打断连续代码
        if is_code_line(line):
            current_run += 1
            continue
        if current_run > MAX_LINES_PER_CODE_BLOCK:
            long_runs.append(current_run)
        current_run = 0
    if current_run > MAX_LINES_PER_CODE_BLOCK:
        long_runs.append(current_run)
    return long_runs


def check_diagnosis(category: str, diagnosis: str) -> list[str]:
    """返回问题列表；空列表表示检查通过。"""
    if not diagnosis.strip():
        return ["输出为空"]

    problems = []
    required_titles = get_required_titles(category)

    missing_titles = [title for title in required_titles if title not in diagnosis]
    if missing_titles:
        problems.append("缺少段落标题：" + "、".join(missing_titles))
    else:
        title_positions = [diagnosis.index(title) for title in required_titles]
        if title_positions != sorted(title_positions):
            problems.append("段落顺序不对，应为：" + " → ".join(required_titles))

    for block_index, block_text in enumerate(CODE_BLOCK_PATTERN.findall(diagnosis), start=1):
        code_lines = [line for line in block_text.splitlines() if line.strip()]
        if len(code_lines) > MAX_LINES_PER_CODE_BLOCK:
            problems.append(
                f"第 {block_index} 个代码块有 {len(code_lines)} 行代码，"
                f"超过 {MAX_LINES_PER_CODE_BLOCK} 行限制，不能给出完整代码"
            )

    for run_length in find_unfenced_code_runs(diagnosis):
        problems.append(
            f"正文中有连续 {run_length} 行没放进代码块的代码，"
            f"超过 {MAX_LINES_PER_CODE_BLOCK} 行限制，不能给出完整代码"
        )

    return problems


def add_retry_feedback(user_prompt: str, state: DiagnoseState) -> str:
    """重试时把上一次的检查问题追加到提示词末尾；首次诊断原样返回。"""
    if not state["check_problems"]:
        return user_prompt
    problem_lines = "\n".join(f"- {problem}" for problem in state["check_problems"])
    return (
        user_prompt
        + "\n【上一次输出没有通过格式检查】\n"
        + problem_lines
        + "\n请修正以上问题，按要求的结构重新完整输出。\n"
    )


# ---------- 诊断节点（在 step5 基础上加入重试反馈和计数） ----------

def exception_diagnose_node(state: DiagnoseState) -> dict:
    run_result_text = json.dumps(state["run_result"], ensure_ascii=False, indent=2)
    user_prompt = EXCEPTION_USER_TEMPLATE.replace("__ERROR_TYPE__", state["error_type"])
    user_prompt = user_prompt.replace("__RUN_RESULT__", run_result_text)
    user_prompt = user_prompt.replace("__CODE__", state["code"])
    user_prompt = add_retry_feedback(user_prompt, state)
    return {
        "diagnosis": model_caller(EXCEPTION_SYSTEM_PROMPT, user_prompt),
        "attempt_count": state["attempt_count"] + 1,
    }


def logic_diagnose_node(state: DiagnoseState) -> dict:
    user_prompt = LOGIC_USER_TEMPLATE.replace("__ACTUAL_OUTPUT__", state["run_result"]["stdout"].strip())
    user_prompt = user_prompt.replace("__EXPECTED_OUTPUT__", state["expected_output"].strip())
    user_prompt = user_prompt.replace("__CODE__", state["code"])
    user_prompt = add_retry_feedback(user_prompt, state)
    return {
        "diagnosis": model_caller(LOGIC_SYSTEM_PROMPT, user_prompt),
        "attempt_count": state["attempt_count"] + 1,
    }


def success_node(state: DiagnoseState) -> dict:
    if state["category"] == CATEGORY_CORRECT:
        verify_status = "已验证：实际输出与预期输出一致"
    else:
        verify_status = "未验证：学习者没有提供预期输出"

    user_prompt = SUCCESS_USER_TEMPLATE.replace("__VERIFY_STATUS__", verify_status)
    user_prompt = user_prompt.replace("__ACTUAL_OUTPUT__", state["run_result"]["stdout"].strip() or "(无输出)")
    user_prompt = user_prompt.replace("__CODE__", state["code"])
    user_prompt = add_retry_feedback(user_prompt, state)
    return {
        "diagnosis": model_caller(SUCCESS_SYSTEM_PROMPT, user_prompt),
        "attempt_count": state["attempt_count"] + 1,
    }


# ---------- 检查节点与放弃节点 ----------

def check_node(state: DiagnoseState) -> dict:
    problems = check_diagnosis(state["category"], state["diagnosis"])
    return {"check_passed": not problems, "check_problems": problems}


def give_up_node(state: DiagnoseState) -> dict:
    """重试用完仍未通过：保留最后一次输出，并在开头加上提示。"""
    problem_text = "；".join(state["check_problems"])
    note = f"【提示】自动检查在 {state['attempt_count']} 次尝试后仍未通过：{problem_text}。以下内容仅供参考。"
    return {"diagnosis": note + "\n\n" + state["diagnosis"]}


# ---------- 构建状态图 ----------

def route_by_category(state: DiagnoseState) -> str:
    return state["category"]


def route_after_check(state: DiagnoseState) -> str:
    if state["check_passed"]:
        return ROUTE_PASSED
    if state["attempt_count"] > MAX_RETRIES:
        return ROUTE_GIVE_UP
    return state["category"]  # 回到对应的诊断节点重试


def build_graph():
    """START -> run -> classify -> 诊断分支 -> check -> (通过: END | 未通过: 回到诊断分支 | 重试用完: give_up -> END)"""
    diagnose_targets = {
        CATEGORY_EXCEPTION: "exception_diagnose_node",
        CATEGORY_LOGIC_ERROR: "logic_diagnose_node",
        CATEGORY_CORRECT: "success_node",
        CATEGORY_UNVERIFIED: "success_node",
    }

    graph_builder = StateGraph(DiagnoseState)
    graph_builder.add_node("run_node", run_node)
    graph_builder.add_node("classify_node", classify_node)
    graph_builder.add_node("exception_diagnose_node", exception_diagnose_node)
    graph_builder.add_node("logic_diagnose_node", logic_diagnose_node)
    graph_builder.add_node("success_node", success_node)
    graph_builder.add_node("check_node", check_node)
    graph_builder.add_node("give_up_node", give_up_node)

    graph_builder.add_edge(START, "run_node")
    graph_builder.add_edge("run_node", "classify_node")
    graph_builder.add_conditional_edges("classify_node", route_by_category, diagnose_targets)

    graph_builder.add_edge("exception_diagnose_node", "check_node")
    graph_builder.add_edge("logic_diagnose_node", "check_node")
    graph_builder.add_edge("success_node", "check_node")

    check_targets = dict(diagnose_targets)
    check_targets[ROUTE_PASSED] = END
    check_targets[ROUTE_GIVE_UP] = "give_up_node"
    graph_builder.add_conditional_edges("check_node", route_after_check, check_targets)

    graph_builder.add_edge("give_up_node", END)

    return graph_builder.compile()


# ---------- 运行单个用例 ----------

def run_case(graph, test_case: dict, verbose: bool = True) -> dict:
    initial_state = {
        "code": test_case["code"],
        "expected_output": test_case["expected_output"],
        "run_result": {},
        "category": "",
        "error_type": "",
        "diagnosis": "",
        "attempt_count": 0,
        "check_passed": False,
        "check_problems": [],
    }
    current_state = dict(initial_state)

    for step_output in graph.stream(initial_state, stream_mode="updates"):
        for node_name, state_update in step_output.items():
            current_state.update(state_update)
            if verbose:
                print(f"---------- {node_name} 执行后 ----------")
                print(f"更新的字段：{list(state_update.keys())}")
                print(json.dumps(preview_value(state_update), ensure_ascii=False, indent=2))
                print()

    return current_state


# ---------- 离线自测（不调用 API） ----------

GOOD_FOUR_SECTION_SAMPLE = (
    "【报错类型】\nIndexError，索引越界。\n\n"
    "【根因定位】\nitems 只有 2 个元素，却访问了 items[2]。\n\n"
    "【排查思路】\n先打印 len(items)。\n\n"
    "【修改方向】\n访问前先检查长度：\n```python\nif len(items) >= 3:\n```\n"
)

FULL_CODE_SAMPLE = (
    "【报错类型】\nIndexError。\n\n【根因定位】\n越界。\n\n【排查思路】\n打印长度。\n\n"
    "【修改方向】\n```python\ndef get_third(items):\n    if len(items) < 3:\n        return None\n    return items[2]\n```\n"
)

MISSING_TITLE_SAMPLE = "【报错类型】\nIndexError。\n\n【根因定位】\n越界。\n\n【修改方向】\n检查长度。\n"

WRONG_ORDER_SAMPLE = "【根因定位】\n越界。\n\n【报错类型】\nIndexError。\n\n【排查思路】\n打印长度。\n\n【修改方向】\n检查长度。\n"


UNFENCED_CODE_SAMPLE = (
    "【报错类型】\nIndexError。\n\n【根因定位】\n越界。\n\n【排查思路】\n打印长度。\n\n"
    "【修改方向】\n改成下面这样：\ndef get_third(items):\n    if len(items) < 3:\n        return None\n    return items[2]\n"
)


def make_fake_model(responses: list[str]):
    """按顺序返回预设输出；用完后一直返回最后一条。"""
    remaining = list(responses)

    def fake_model(system_prompt: str, user_prompt: str) -> str:
        if len(remaining) > 1:
            return remaining.pop(0)
        return remaining[0]

    return fake_model


def run_self_tests():
    global model_caller

    print("========== 检查规则自测 ==========")
    rule_cases = [
        ("合格输出", GOOD_FOUR_SECTION_SAMPLE, 0),
        ("给出完整代码", FULL_CODE_SAMPLE, 1),
        ("缺少段落", MISSING_TITLE_SAMPLE, 1),
        ("段落顺序错误", WRONG_ORDER_SAMPLE, 1),
        ("正文里写完整代码", UNFENCED_CODE_SAMPLE, 1),
        ("空输出", "", 1),
    ]
    for case_name, sample_text, expected_problem_count in rule_cases:
        problems = check_diagnosis(CATEGORY_EXCEPTION, sample_text)
        assert len(problems) == expected_problem_count, f"{case_name}：{problems}"
        print(f"{case_name}：通过 {problems or ''}")
    print()

    print("========== 重试流程自测（假模型） ==========")
    graph = build_graph()
    index_error_case = TEST_CASES[0]
    original_model_caller = model_caller
    try:
        model_caller = make_fake_model([FULL_CODE_SAMPLE, GOOD_FOUR_SECTION_SAMPLE])
        final_state = run_case(graph, index_error_case, verbose=False)
        assert final_state["check_passed"] is True, final_state["check_problems"]
        assert final_state["attempt_count"] == 2, final_state["attempt_count"]
        print("第 1 次不合格、第 2 次合格：通过（尝试 2 次）")

        model_caller = make_fake_model([FULL_CODE_SAMPLE])
        final_state = run_case(graph, index_error_case, verbose=False)
        assert final_state["check_passed"] is False
        assert final_state["attempt_count"] == MAX_RETRIES + 1, final_state["attempt_count"]
        assert final_state["diagnosis"].startswith("【提示】")
        print(f"一直不合格：通过（尝试 {final_state['attempt_count']} 次后进入 give_up_node）")
    finally:
        model_caller = original_model_caller
    print()


# ---------- 主程序 ----------

if __name__ == "__main__":
    print(f"langgraph 版本：{version('langgraph')}")
    print()

    run_self_tests()
    if "--self-test" in sys.argv:
        sys.exit(0)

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
        check_text = "通过" if final_state["check_passed"] else "未通过：" + "；".join(final_state["check_problems"])
        summary_rows.append(
            f"用例 {case_index}｜{test_case['name']}"
            f"｜分类={category}（{category_check}）"
            f"｜错误类型={final_state['error_type'] or '-'}"
            f"｜尝试次数={final_state['attempt_count']}"
            f"｜检查：{check_text}"
        )

    print("=" * 50)
    print("汇总")
    print("=" * 50)
    for row in summary_rows:
        print(row)
