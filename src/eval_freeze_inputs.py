"""三组对照实验的输入冻结：12 道原题各运行一次，把报错信息逐字存下来。

A / B / C 三组都读这一份冻结值，不再现场运行代码，保证三组拿到的 stderr、超时文本、实际输出逐字一致。
用法：
    cd src && ../venv/bin/python eval_freeze_inputs.py           # 生成 data/eval_frozen_inputs.json
    cd src && ../venv/bin/python eval_freeze_inputs.py --force   # 覆盖已有的冻结文件
"""
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

from step5_branch_flow import CATEGORY_EXCEPTION, classify_node, run_node
from step7_complex_challenges import COMPLEX_TEST_CASES
from rag_retrieval_test import GOLD_ERROR_TYPES

FROZEN_PATH = Path(__file__).parent.parent / "data" / "eval_frozen_inputs.json"
TIMEOUT_ERROR_TYPE = "TimeoutError"


def extract_timeout_message(stderr_text: str) -> str:
    """step3 把超时提示追加在 stderr 末尾，取以 TimeoutError: 开头的那一行。"""
    for line in reversed(stderr_text.splitlines()):
        if line.startswith(f"{TIMEOUT_ERROR_TYPE}:"):
            return line
    return ""


def freeze_one(case_index: int) -> dict:
    test_case = COMPLEX_TEST_CASES[case_index - 1]
    state = {"code": test_case["code"], "expected_output": test_case["expected_output"]}
    state.update(run_node(state))
    state.update(classify_node(state))
    run_result = state["run_result"]

    is_timeout = state["category"] == CATEGORY_EXCEPTION and state["error_type"] == TIMEOUT_ERROR_TYPE
    if state["category"] != CATEGORY_EXCEPTION:
        kind = "logic"
    elif is_timeout:
        kind = "timeout"
    else:
        kind = "exception"

    return {
        "case_index": case_index,
        "name": test_case["name"],
        "kind": kind,  # exception / timeout / logic，决定 A 组 user 模板接哪个结尾
        "code": test_case["code"],
        "expected_output": test_case["expected_output"],
        "expected_category": test_case["expected_category"],
        "expected_error_type": test_case["expected_error_type"],
        "gold_error_types": GOLD_ERROR_TYPES[case_index],
        # B / C 组直接把这份 run_result 放进 state，跳过 run_node
        "run_result": run_result,
        "category": state["category"],
        "error_type": state["error_type"],
        # A 组用的三个文本字段，和 B / C 组 prompt 里拿到的逐字一致
        "stderr": run_result["stderr"],
        "timeout_message": extract_timeout_message(run_result["stderr"]) if is_timeout else "",
        "actual_output": run_result["stdout"].strip(),  # 与 logic_diagnose_node 的 .strip() 一致
    }


if __name__ == "__main__":
    if FROZEN_PATH.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{FROZEN_PATH} 已存在。冻结值不应随意覆盖，确实要重新生成请加 --force")

    cases = [freeze_one(case_index) for case_index in range(1, len(COMPLEX_TEST_CASES) + 1)]

    all_matched = True
    for item in cases:
        category_ok = item["category"] == item["expected_category"]
        error_ok = not item["expected_error_type"] or item["error_type"] == item["expected_error_type"]
        all_matched = all_matched and category_ok and error_ok
        status = "OK  " if category_ok and error_ok else "FAIL"
        detail = item["timeout_message"] or (item["stderr"].strip().splitlines() or [""])[-1] or repr(item["actual_output"])
        print(f"{status} {item['case_index']:>2}｜{item['kind']:<9}｜{item['category']}/{item['error_type'] or '-'}｜{detail[:80]}")

    if not all_matched:
        raise SystemExit("存在分类或异常名不符合预期的题，没有写入冻结文件")

    FROZEN_PATH.write_text(
        json.dumps(
            {
                "frozen_at": datetime.now().isoformat(timespec="seconds"),
                "python_version": platform.python_version(),
                "cases": cases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n已冻结 {len(cases)} 道题：{FROZEN_PATH}")
