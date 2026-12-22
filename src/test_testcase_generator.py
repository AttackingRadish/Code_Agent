"""测试用例生成模块的最小测试。

1. 离线（不调 API）：用假模型输出检查 JSON 解析、重试一次、两次都失败返回空列表、
   correct 类别跳过；再检查流程图里 testcase_node 只在异常 / 逻辑错误分支执行。
2. 在线（需要 DEEPSEEK_API_KEY）：第 1 题（IndexError，step5 用例 1）和
   第 8 题（可变默认参数，step7 挑战 8）走完整流程，打印生成的用例并检查格式。

用法（在 src 目录下）：
    ../venv/bin/python test_testcase_generator.py            # 离线 + 在线
    ../venv/bin/python test_testcase_generator.py --offline  # 只跑离线
    ../venv/bin/python test_testcase_generator.py --rag      # 在线部分带 RAG
"""

import argparse
import json
import os
import sys

import step5_branch_flow as s5
import step7_complex_challenges as s7
import testcase_generator as tg
from step9_testcase_flow import (
    build_testcase_graph,
    diagnose_for_ui,
    extract_error_line,
    make_initial_state,
)

VALID_REPLY = json.dumps(
    [
        {"input": "get_third([1, 2])", "expected": "会看到 IndexError，提示列表索引超出范围", "purpose": "确认只有 2 个元素时取第三个元素会报错"},
        {"input": "get_third([1, 2, 3])", "expected": "输出 3", "purpose": "确认列表长度足够时能正常取到第三个元素"},
    ],
    ensure_ascii=False,
)
BAD_REPLY = json.dumps(
    [
        {"input": "get_third([1, 2])", "expected": "当前代码会抛出 IndexError", "purpose": "复现本次问题的根因"},
        {"input": "get_third([1, 2, 3])", "expected": "改好后会输出 3", "purpose": "验证诊断"},
    ],
    ensure_ascii=False,
)
SINGLE_REPLY = json.dumps([{"input": "get_third([])", "expected": "抛出 IndexError", "purpose": "空列表"}], ensure_ascii=False)
FAKE_RUN_RESULT = {"returncode": 1, "stdout": "", "stderr": "IndexError: list index out of range"}


def must_not_call(messages):
    raise AssertionError("不应调用模型")


def check_testcases(testcases) -> list[str]:
    """格式检查：2–3 个用例，每个都有非空字符串的 input / expected / purpose。"""
    problems = []
    if not isinstance(testcases, list):
        return ["testcases 不是列表"]
    if not tg.MIN_CASES <= len(testcases) <= tg.MAX_CASES:
        problems.append(f"用例个数 {len(testcases)}，应为 {tg.MIN_CASES}–{tg.MAX_CASES}")
    for index, testcase in enumerate(testcases, start=1):
        for field in tg.REQUIRED_FIELDS:
            value = testcase.get(field) if isinstance(testcase, dict) else None
            if not isinstance(value, str) or not value.strip():
                problems.append(f"第 {index} 个用例的 {field} 为空或不是字符串")
    return problems


def run_offline_checks() -> bool:
    print("=" * 50)
    print("离线检查（假模型，不调 API）")
    print("=" * 50)
    scenarios = [
        ("一次就合法（带 ```json 代码块）", ["```json\n" + VALID_REPLY + "\n```"], 2, 1),
        ("第一次不是 JSON，重试后合法", ["这不是 JSON", VALID_REPLY], 2, 2),
        ("两次都不合法，返回空列表", ["不是 JSON", '[{"input": "x"}]'], 0, 2),
        ("两次都只有 1 个用例，返回空列表", [SINGLE_REPLY, SINGLE_REPLY], 0, 2),
        ("措辞像内部评测，第一次拒绝并重试后通过", [BAD_REPLY, VALID_REPLY], 2, 2),
    ]
    all_ok = True
    original_model = tg.call_testcase_model
    original_diagnose = s5.call_model
    try:
        for name, replies, expected_count, expected_calls in scenarios:
            queue = list(replies)
            calls = []

            def fake_model(messages, queue=queue, calls=calls):
                calls.append(len(messages))
                return queue.pop(0)

            tg.call_testcase_model = fake_model
            result = tg.generate_testcases("x = 1", s5.CATEGORY_EXCEPTION, "IndexError", FAKE_RUN_RESULT)
            ok = len(result) == expected_count and len(calls) == expected_calls
            all_ok = all_ok and ok
            reason = f"，原因：{tg.last_failure_reason}" if tg.last_failure_reason else ""
            print(f"[{'通过' if ok else '失败'}] {name}：{len(result)} 个用例，调用 {len(calls)} 次{reason}")

        tg.call_testcase_model = must_not_call
        result = tg.generate_testcases("x = 1", s5.CATEGORY_CORRECT, "", {"returncode": 0, "stdout": "1", "stderr": ""})
        ok = result == []
        all_ok = all_ok and ok
        print(f"[{'通过' if ok else '失败'}] correct 类别跳过，不调模型")

        # 流程图：真实运行代码，诊断和用例生成用假模型
        s5.call_model = lambda system_prompt, user_prompt: "【报错类型】\n【根因定位】\n【排查思路】\n【修改方向】"
        tg.call_testcase_model = lambda messages: VALID_REPLY
        graph = build_testcase_graph(False)
        for name, code, expected_output, expect_testcase_node in [
            ("IndexError 分支", s5.TEST_CASES[0]["code"], "", True),
            ("correct 分支", s5.CORRECT_AVERAGE_CODE, "90.0", False),
            ("unverified 分支", s5.CORRECT_AVERAGE_CODE, "", False),
        ]:
            visited = []
            final_state = make_initial_state(code, expected_output)
            for step_output in graph.stream(make_initial_state(code, expected_output), stream_mode="updates"):
                for node_name, update in step_output.items():
                    visited.append(node_name)
                    final_state.update(update)
            ran_testcase_node = "testcase_node" in visited
            ok = ran_testcase_node == expect_testcase_node and (len(final_state["testcases"]) == 2) == expect_testcase_node
            all_ok = all_ok and ok
            print(f"[{'通过' if ok else '失败'}] 流程图 {name}：{' -> '.join(visited)}，testcases {len(final_state['testcases'])} 个")

        for stderr, expected_line in [
            ('  File "user_code.py", line 2, in <module>\nIndexError: bad\n', 2),
            (
                '  File "user_code.py", line 3, in outer\n'
                '  File "user_code.py", line 8, in inner\nValueError: bad\n',
                8,
            ),
            ("TimeoutError: 代码运行超时\n", None),
        ]:
            parsed_line = extract_error_line(stderr)
            ok = parsed_line == expected_line
            all_ok = all_ok and ok
            print(f"[{'通过' if ok else '失败'}] traceback 行号：{parsed_line}")

        diagnosis = diagnose_for_ui(s5.TEST_CASES[0]["code"], "", use_rag=False)
        ok = diagnosis.get("error_line") == 2
        all_ok = all_ok and ok
        print(f"[{'通过' if ok else '失败'}] diagnose_for_ui 回传 error_line：{diagnosis.get('error_line')}")
    finally:
        tg.call_testcase_model = original_model
        s5.call_model = original_diagnose
    print()
    return all_ok


def find_step7_case(code: str) -> dict:
    for value in vars(s7).values():
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and item.get("code") == code:
                    return item
    raise SystemExit("在 step7_complex_challenges.py 里没找到可变默认参数这道题的定义")


def load_live_cases() -> list[tuple[str, str, str]]:
    index_case = s5.TEST_CASES[0]
    mutable_case = find_step7_case(s7.MUTABLE_DEFAULT_CODE)
    mutable_expected = mutable_case.get("expected_output") or ""
    if not mutable_expected.strip():
        raise SystemExit("可变默认参数这道题没有 expected_output，无法判为逻辑错误")
    return [
        ("第 1 题：IndexError", index_case["code"], index_case["expected_output"]),
        ("第 8 题：可变默认参数", mutable_case["code"], mutable_expected),
    ]


def run_live_checks(use_rag: bool) -> bool:
    print("=" * 50)
    print(f"在线检查（{'带 RAG' if use_rag else '不带 RAG'}）")
    print("=" * 50)
    all_ok = True
    for name, code, expected_output in load_live_cases():
        print("#" * 50)
        print(name)
        print("#" * 50)
        result = diagnose_for_ui(code, expected_output, use_rag=use_rag)
        print(f"category={result['category']}｜error_type={result['error_type']}｜retrieved_ids={result['retrieved_ids']}")
        print(f"诊断长度：{len(result['diagnosis'])} 字")
        for index, testcase in enumerate(result["testcases"], start=1):
            print(f"用例 {index}")
            print(f"  input   ：{testcase['input']}")
            print(f"  expected：{testcase['expected']}")
            print(f"  purpose ：{testcase['purpose']}")
        problems = check_testcases(result["testcases"])
        if not result["testcases"] and tg.last_failure_reason:
            problems.append(f"生成失败：{tg.last_failure_reason}")
        all_ok = all_ok and not problems
        print(f"格式检查：{'通过' if not problems else '；'.join(problems)}")
        print()
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="只跑离线检查")
    parser.add_argument("--rag", action="store_true", help="在线部分带 RAG")
    args = parser.parse_args()

    offline_ok = run_offline_checks()
    live_ok = True
    if not args.offline:
        if os.environ.get("DEEPSEEK_API_KEY"):
            live_ok = run_live_checks(args.rag)
        else:
            print("DEEPSEEK_API_KEY 未设置，跳过在线检查")
    print(f"离线：{'全部通过' if offline_ok else '有失败'}；在线：{'通过' if live_ok else '有失败'}")
    sys.exit(0 if offline_ok and live_ok else 1)
