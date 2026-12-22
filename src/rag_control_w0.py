"""对照 / 对比实验：同一份语料，切换逻辑题 query 模式和关键词权重 w，跑 12 道原题 + 第一批留出题。

不调用大模型，也不改 rag_retrieve.py 里的常量（只在运行时覆盖模块变量）。
w=0 + legacy 是第 3 步的对照基准，不用它调任何参数。
用法：cd src && ../venv/bin/python rag_control_w0.py --modes legacy --weights 0
"""
import argparse

import rag_retrieve
from rag_holdout_cases import HOLDOUT_CASES
from rag_retrieval_test import GOLD_ERROR_TYPES
from rag_retrieve import CorpusRetriever, build_retrieval_plan
from step5_branch_flow import classify_node, run_node
from step7_complex_challenges import COMPLEX_TEST_CASES

QUERY_PREVIEW_LIMIT = 400


def original_cases() -> list[dict]:
    """12 道原题，GOLD_ERROR_TYPES 的键是从 1 开始的题号。"""
    offset = 1 if min(GOLD_ERROR_TYPES) == 1 else 0
    cases = []
    for case_index in sorted(GOLD_ERROR_TYPES):
        test_case = COMPLEX_TEST_CASES[case_index - offset]
        cases.append({
            "case_id": f"{case_index:>2}",
            "group": "原题",
            "gold_types": GOLD_ERROR_TYPES[case_index],
            "code": test_case["code"],
            "expected_output": test_case.get("expected_output", ""),
        })
    return cases


def holdout_cases() -> list[dict]:
    return [{
        "case_id": case["case_id"],
        "group": "留出",
        "gold_types": case["gold_types"],
        "code": case["code"],
        "expected_output": case["expected_output"],
    } for case in HOLDOUT_CASES]


def prepare_states(cases: list[dict]) -> list[dict]:
    """代码只运行一次，各模式共用运行结果。"""
    states = []
    for case in cases:
        state = {"code": case["code"], "expected_output": case["expected_output"]}
        state.update(run_node(state))
        state.update(classify_node(state))
        states.append(state)
    return states


def evaluate(retriever: CorpusRetriever, case: dict, state: dict) -> dict:
    plan = build_retrieval_plan(state)
    row = {**case, "category": "-", "top1_ok": False, "top1": "-", "gold": None, "wrong": None,
           "wrong_id": "-", "fallback": False, "final_gold": None, "final_wrong": None, "query": ""}
    if not plan:
        row["category"] = "未检索"
        return row

    result = retriever.retrieve(plan)
    gold_types = case["gold_types"]
    hits = result["hits"]
    row["category"] = plan["corpus_category"]
    row["fallback"] = result["used_fallback"]
    row["query"] = plan["query"]
    if hits:
        row["top1"] = hits[0]["entry"]["id"]
        row["top1_ok"] = hits[0]["entry"]["error_type"] in gold_types

    ranked = result["ranked_all"]
    # 逻辑题：干扰项在逻辑语料里比；异常 / 超时题：过滤后全是正确类型，干扰项从全库看（和留出题脚本口径一致）
    if plan["corpus_category"] == "logic":
        pool = [item for item in ranked if item["entry"][plan["filter_field"]] == plan["filter_value"]]
    else:
        pool = ranked
    gold_items = [item for item in pool if item["entry"]["error_type"] in gold_types]
    wrong_items = [item for item in pool if item["entry"]["error_type"] not in gold_types]
    if gold_items:
        row["gold"] = gold_items[0]["score"]  # ranked 已按向量分降序
    if wrong_items:
        row["wrong"] = wrong_items[0]["score"]
        row["wrong_id"] = wrong_items[0]["entry"]["id"]
    return row


def fmt(value) -> str:
    return "-" if value is None else f"{value:.4f}"


def report(rows: list[dict], tag: str) -> None:
    print("=" * 60)
    print(f"[{tag}] 逻辑 query 模式 = {rag_retrieve.LOGIC_QUERY_MODE}｜w = {rag_retrieve.KEYWORD_MATCH_WEIGHT}")
    print("组｜题｜检索类别｜应命中｜top1 正确｜top1｜正确条目向量分｜最强干扰｜干扰向量分｜向量差距")
    for row in rows:
        margin = row["gold"] - row["wrong"] if row["gold"] is not None and row["wrong"] is not None else None
        print(
            f"{row['group']}｜{row['case_id']}｜{row['category']}｜{'/'.join(row['gold_types'])}"
            f"｜{'✓' if row['top1_ok'] else '✗'}｜{row['top1']}{'（退回全库）' if row['fallback'] else ''}"
            f"｜{fmt(row['gold'])}｜{row['wrong_id']}｜{fmt(row['wrong'])}｜{fmt(margin)}"
        )
    for group in ("原题", "留出"):
        for category in ("logic", "exception", "timeout"):
            subset = [row for row in rows if row["group"] == group and row["category"] == category and row["gold"] is not None]
            if subset:
                ok = sum(row["top1_ok"] for row in subset)
                margins = [row["gold"] - row["wrong"] for row in subset if row["wrong"] is not None]
                mean_margin = sum(margins) / len(margins) if margins else 0.0
                print(f"SUMMARY {tag}｜{group} {category}：覆盖 {len(subset)} 道，top1 正确 {ok} 道，平均向量差距 {mean_margin:+.4f}")
    print("---- 逻辑题 query 示例 ----")
    for row in rows:
        if row["category"] == "logic" and row["case_id"] in (" 8", "H-L3"):
            print(f"[{row['case_id']}]\n{row['query'][:QUERY_PREVIEW_LIMIT]}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="legacy", help="逗号分隔，例如 legacy,diff_keylines")
    parser.add_argument("--weights", default="0", help="逗号分隔，例如 0,0.1")
    args = parser.parse_args()

    cases = original_cases() + holdout_cases()
    states = prepare_states(cases)
    retriever = CorpusRetriever()
    for mode in [part.strip() for part in args.modes.split(",") if part.strip()]:
        for weight in [float(part) for part in args.weights.split(",") if part.strip()]:
            rag_retrieve.LOGIC_QUERY_MODE = mode
            rag_retrieve.KEYWORD_MATCH_WEIGHT = weight
            rows = [evaluate(retriever, case, state) for case, state in zip(cases, states)]
            report(rows, f"{mode}/w={weight}")
