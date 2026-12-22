import argparse

# 只复用 step5 的运行节点和分类节点，不经过 LangGraph，也不调用大模型
from step5_branch_flow import classify_node, run_node
from step7_complex_challenges import COMPLEX_TEST_CASES
from rag_retrieve import FALLBACK_SCORE_THRESHOLD, KEYWORD_MATCH_WEIGHT, CorpusRetriever, build_retrieval_plan


# 每道题“应该命中”的语料 error_type（按根因标注）。列表里任意一个出现在 top-k 就算命中。
# 第 4 题报的是 ZeroDivisionError，但根因是生成器被耗尽，两种都算。
GOLD_ERROR_TYPES = {
    1: ["KeyError"],
    2: ["RecursionError"],
    3: ["UnboundLocalError"],
    4: ["GeneratorExhausted", "ZeroDivisionError"],
    5: ["AttributeError"],
    6: ["ValueError"],
    7: ["Timeout"],
    8: ["MutableDefaultArg"],
    9: ["LateBindingClosure"],
    10: ["ModifyWhileIterating"],
    11: ["SharedRowListMul"],
    12: ["FloatCompare"],
}

# 输出里的 ≥阈 / <阈 标记按 FALLBACK_SCORE_THRESHOLD 打，只是标记；真正的阈值逻辑在 rag_retrieve.retrieve 里
QUERY_PREVIEW_LIMIT = 300


def parse_case_indexes(text: str) -> list[int]:
    if not text:
        return list(range(1, len(COMPLEX_TEST_CASES) + 1))
    case_indexes = [int(part) for part in text.split(",") if part.strip()]
    for case_index in case_indexes:
        if not 1 <= case_index <= len(COMPLEX_TEST_CASES):
            raise SystemExit(f"--cases 里的编号需要在 1 到 {len(COMPLEX_TEST_CASES)} 之间")
    return case_indexes


def format_hit(item: dict, gold_types: list[str]) -> str:
    entry = item["entry"]
    gold_mark = "✓" if entry["error_type"] in gold_types else " "
    threshold_mark = "≥阈" if item["score"] >= FALLBACK_SCORE_THRESHOLD else "<阈"
    line = f"{gold_mark} {item['score']:.4f} {threshold_mark}  {entry['id']}（{entry['category']} / {entry['error_type']}）"
    if "final_score" in item:
        line += f"  合成分 {item['final_score']:.4f}（关键词命中 {item['keyword_hits']}）"
    return line


def run_one_case(retriever: CorpusRetriever, case_index: int, corpus_types: set) -> dict:
    test_case = COMPLEX_TEST_CASES[case_index - 1]
    gold_types = GOLD_ERROR_TYPES[case_index]

    state = {"code": test_case["code"], "expected_output": test_case["expected_output"]}
    state.update(run_node(state))
    state.update(classify_node(state))

    print("#" * 60)
    print(f"第 {case_index} 题：{test_case['name']}")
    print(f"流程分类：{state['category']}｜异常名：{state['error_type'] or '-'}")
    print(f"应命中类型：{' / '.join(gold_types)}")

    plan = build_retrieval_plan(state)
    if not plan:
        print("分类为运行成功，不检索")
        print()
        return {"case_index": case_index, "status": "未检索"}

    covered = any(gold_type in corpus_types for gold_type in gold_types)
    filter_text = f"{plan['filter_field']} == {plan['filter_value']}" if plan["filter_field"] else "不过滤"
    print(f"语料类别：{plan['corpus_category']}｜过滤：{filter_text}｜k={plan['top_k']}")
    print("query：")
    print(plan["query"][:QUERY_PREVIEW_LIMIT])
    print()

    result = retriever.retrieve(plan)
    print(f"top-{plan['top_k']}" + ("（过滤后没有语料，已退回全库）" if result["used_fallback"] else "") + "：")
    for item in result["hits"]:
        print("  " + format_hit(item, gold_types))
    print("全库排序（不过滤，用来定阈值）：")
    for item in result["ranked_all"]:
        print("  " + format_hit(item, gold_types))
    print()

    hit_ids = [item["entry"]["id"] for item in result["hits"]]
    is_hit = any(item["entry"]["error_type"] in gold_types for item in result["hits"])
    gold_scores = [item["score"] for item in result["ranked_all"] if item["entry"]["error_type"] in gold_types]
    wrong_scores = [item["score"] for item in result["ranked_all"] if item["entry"]["error_type"] not in gold_types]

    return {
        "case_index": case_index,
        "status": "已检索",
        "covered": covered,
        "is_hit": is_hit,
        "hit_ids": hit_ids,
        "top1_score": result["hits"][0]["score"] if result["hits"] else None,
        "best_gold_score": max(gold_scores) if gold_scores else None,
        "best_wrong_score": max(wrong_scores) if wrong_scores else None,
        "used_fallback": result["used_fallback"],
    }


def format_score(score) -> str:
    return "-" if score is None else f"{score:.4f}"


def print_summary(case_results: list[dict]) -> None:
    print("=" * 60)
    print("汇总")
    print("=" * 60)
    print("题号｜语料有无该类型｜top-k 命中｜top1 分数｜正确条目最高分｜错误条目最高分｜top-k id")
    for case_result in case_results:
        if case_result["status"] != "已检索":
            print(f"{case_result['case_index']:>2}｜{case_result['status']}")
            continue
        fallback_note = "（退回全库）" if case_result["used_fallback"] else ""
        print(
            f"{case_result['case_index']:>2}"
            f"｜{'有' if case_result['covered'] else '无'}"
            f"｜{'命中' if case_result['is_hit'] else '未命中'}"
            f"｜{format_score(case_result['top1_score'])}"
            f"｜{format_score(case_result['best_gold_score'])}"
            f"｜{format_score(case_result['best_wrong_score'])}"
            f"｜{', '.join(case_result['hit_ids'])}{fallback_note}"
        )

    covered_results = [item for item in case_results if item["status"] == "已检索" and item["covered"]]
    hit_count = sum(1 for item in covered_results if item["is_hit"])
    print()
    print(f"语料覆盖到的题：{len(covered_results)} 道，其中 top-k 命中 {hit_count} 道")
    print("语料没有覆盖的题，top-k 里出现的都是干扰结果，它们的分数就是阈值要挡住的分数")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="对复杂挑战题跑检索，打印 top-k 命中和相似度分数（不调用大模型）")
    parser.add_argument("--cases", default="", help="只跑部分题，例如 --cases 1,8,12；默认跑全部")
    args = parser.parse_args()

    retriever = CorpusRetriever()
    corpus_types = {entry["error_type"] for entry in retriever.entries}
    print(f"语料条数：{len(retriever.entries)}｜退回全库阈值：{FALLBACK_SCORE_THRESHOLD}｜关键词权重 w：{KEYWORD_MATCH_WEIGHT}")
    print()

    case_results = [run_one_case(retriever, case_index, corpus_types) for case_index in parse_case_indexes(args.cases)]
    print_summary(case_results)
