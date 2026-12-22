import argparse

# 留出题检索测试：只跑不改。复用 step5 的运行 / 分类节点和 rag_retrieve 的检索逻辑，不调用大模型。
from step5_branch_flow import classify_node, run_node
from rag_holdout_cases import HOLDOUT_CASES
from rag_retrieval_test import format_hit, format_score
from rag_retrieve import (
    FALLBACK_SCORE_THRESHOLD,
    KEYWORD_MATCH_WEIGHT,
    CorpusRetriever,
    build_retrieval_plan,
    count_keyword_hits,
)

QUERY_PREVIEW_LIMIT = 300


def rank_candidates(plan: dict, ranked_all: list[dict]) -> list[dict]:
    """和 CorpusRetriever.retrieve 同样的过滤与重排，但返回全部候选（不截 top-k），用来看正确条目排第几。"""
    candidates = [item for item in ranked_all if item["entry"][plan["filter_field"]] == plan["filter_value"]]
    if plan["corpus_category"] != "logic":
        return candidates
    rescored = []
    for item in candidates:
        keyword_hits = count_keyword_hits(item["entry"].get("code_patterns", []), plan["code"])
        rescored.append({
            **item,
            "keyword_hits": keyword_hits,
            "final_score": item["score"] + KEYWORD_MATCH_WEIGHT * keyword_hits,
        })
    rescored.sort(key=lambda item: item["final_score"], reverse=True)
    return rescored


def sort_score(item: dict) -> float:
    return item.get("final_score", item["score"])


def describe_item(item: dict) -> str:
    text = f"{item['entry']['id']} {sort_score(item):.4f}"
    if "keyword_hits" in item:
        text += f"（kw {item['keyword_hits']}）"
    return text


def run_one_case(retriever: CorpusRetriever, test_case: dict, corpus_types: set) -> dict:
    gold_types = test_case["gold_types"]
    state = {"code": test_case["code"], "expected_output": test_case["expected_output"]}
    state.update(run_node(state))
    state.update(classify_node(state))

    print("#" * 60)
    print(f"{test_case['case_id']}：{test_case['name']}")
    print(f"写法变体：{test_case['variant']}")
    print(f"流程分类：{state['category']}｜异常名：{state['error_type'] or '-'}")
    print(f"应命中类型：{' / '.join(gold_types)}")

    base = {
        "case_id": test_case["case_id"],
        "gold_types": gold_types,
        "expected_category": test_case["expected_category"],
        "covered": any(gold_type in corpus_types for gold_type in gold_types),
    }

    plan = build_retrieval_plan(state)
    if not plan:
        print("分类为运行成功，不检索（预期应该要检索，题目本身可能写错了）")
        print()
        return {**base, "actual_category": "未检索", "status": "未检索"}

    filter_text = f"{plan['filter_field']} == {plan['filter_value']}"
    print(f"语料类别：{plan['corpus_category']}｜过滤：{filter_text}｜k={plan['top_k']}")
    print("query：")
    print(plan["query"][:QUERY_PREVIEW_LIMIT])
    print()

    result = retriever.retrieve(plan)
    print(f"top-{plan['top_k']}" + ("（过滤后没有语料，已退回全库）" if result["used_fallback"] else "") + "：")
    for item in result["hits"]:
        print("  " + format_hit(item, gold_types))
    if not result["hits"]:
        print("  （没有条目，退回全库后无条目过阈值）")

    candidates = rank_candidates(plan, result["ranked_all"])
    print("过滤后全部候选（按实际排序分）：")
    for item in candidates:
        print("  " + format_hit(item, gold_types))
    print()

    gold_rank = next((position + 1 for position, item in enumerate(candidates) if item["entry"]["error_type"] in gold_types), None)
    gold_items = [item for item in candidates if item["entry"]["error_type"] in gold_types]
    # 逻辑题的干扰项在逻辑语料里比；异常 / 超时题按过滤条件，同类条目全是正确类型，干扰项从全库看向量分
    if plan["corpus_category"] == "logic":
        wrong_items = [item for item in candidates if item["entry"]["error_type"] not in gold_types]
    else:
        wrong_items = [item for item in result["ranked_all"] if item["entry"]["error_type"] not in gold_types]
    best_gold = max(gold_items, key=sort_score) if gold_items else None
    best_wrong = max(wrong_items, key=sort_score) if wrong_items else None
    hits = result["hits"]

    return {
        **base,
        "status": "已检索",
        "actual_category": plan["corpus_category"],
        "used_fallback": result["used_fallback"],
        "top1_ok": bool(hits) and hits[0]["entry"]["error_type"] in gold_types,
        "is_hit": any(item["entry"]["error_type"] in gold_types for item in hits),
        "gold_rank": gold_rank,
        "top1": describe_item(hits[0]) if hits else "-",
        "best_wrong": describe_item(best_wrong) if best_wrong else "-",
        "margin": sort_score(best_gold) - sort_score(best_wrong) if best_gold and best_wrong else None,
        "hit_ids": [item["entry"]["id"] for item in hits],
    }


def print_summary(case_results: list[dict]) -> None:
    print("=" * 60)
    print("留出题汇总")
    print("=" * 60)
    print("编号｜应命中类型｜检索类别 预期→实际｜语料有无该类型｜top1 正确｜top-k 命中｜正确条目名次｜top1｜最强干扰｜差距（正确最高 − 干扰最高）｜top-k id")
    for case_result in case_results:
        category_text = f"{case_result['expected_category']}→{case_result['actual_category']}"
        if case_result["actual_category"] != case_result["expected_category"]:
            category_text += "（不符）"
        if case_result["status"] != "已检索":
            print(f"{case_result['case_id']}｜{'/'.join(case_result['gold_types'])}｜{category_text}｜未检索")
            continue
        fallback_note = "（退回全库）" if case_result["used_fallback"] else ""
        print(
            f"{case_result['case_id']}"
            f"｜{'/'.join(case_result['gold_types'])}"
            f"｜{category_text}"
            f"｜{'有' if case_result['covered'] else '无'}"
            f"｜{'✓' if case_result['top1_ok'] else '✗'}"
            f"｜{'命中' if case_result['is_hit'] else '未命中'}"
            f"｜{case_result['gold_rank'] or '-'}"
            f"｜{case_result['top1']}"
            f"｜{case_result['best_wrong']}"
            f"｜{format_score(case_result['margin'])}"
            f"｜{', '.join(case_result['hit_ids'])}{fallback_note}"
        )

    covered = [item for item in case_results if item["status"] == "已检索" and item["covered"]]
    for category in ("logic", "exception", "timeout"):
        group = [item for item in covered if item["expected_category"] == category]
        if group:
            top1_count = sum(1 for item in group if item["top1_ok"])
            hit_count = sum(1 for item in group if item["is_hit"])
            print(f"{category}：语料覆盖 {len(group)} 道，top1 正确 {top1_count} 道，top-k 命中 {hit_count} 道")
    mismatched = [item["case_id"] for item in case_results if item["actual_category"] != item["expected_category"]]
    print(f"分类与预期不符：{', '.join(mismatched) if mismatched else '无'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="留出题检索测试（只跑不改，不调用大模型）")
    parser.add_argument("--ids", default="", help="只跑部分题，例如 --ids H-L1,H-E6；默认跑全部")
    args = parser.parse_args()

    selected_ids = {part.strip() for part in args.ids.split(",") if part.strip()}
    selected_cases = [case for case in HOLDOUT_CASES if not selected_ids or case["case_id"] in selected_ids]

    retriever = CorpusRetriever()
    corpus_types = {entry["error_type"] for entry in retriever.entries}
    print(f"语料条数：{len(retriever.entries)}｜退回全库阈值：{FALLBACK_SCORE_THRESHOLD}｜关键词权重 w：{KEYWORD_MATCH_WEIGHT}")
    print(f"留出题：{len(selected_cases)} 道")
    print()

    case_results = [run_one_case(retriever, test_case, corpus_types) for test_case in selected_cases]
    print_summary(case_results)
