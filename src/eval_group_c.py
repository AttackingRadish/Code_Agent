"""C 组：现有流程 + RAG，不改 step5。

复用 step5 的 system prompt、user 模板、加行号函数和 call_model，拼出的 user prompt 与 B 组逐字相同，
只在末尾追加一段【参考资料】：检索 top-k 条目的 title、causes、troubleshoot、fix_direction、snippet。
参考资料正文（不含段首说明）控制在 REFERENCE_CHAR_LIMIT 字以内：按检索顺序逐条加入，
加入后会超长的那一条整条去掉（不截断条目），后面更短的条目仍会尝试加入。
"""
import json
import threading

from rag_retrieve import CorpusRetriever, build_retrieval_plan
from step5_branch_flow import (
    CATEGORY_EXCEPTION,
    EXCEPTION_SYSTEM_PROMPT,
    EXCEPTION_USER_TEMPLATE,
    LOGIC_SYSTEM_PROMPT,
    LOGIC_USER_TEMPLATE,
    add_line_numbers,
    call_model,
)

REFERENCE_CHAR_LIMIT = 900
REFERENCE_HEAD = (
    "\n【参考资料】\n"
    "下面是按本题报错检索到的常见错误条目，仅供参考；与【我的代码】和运行结果不符的内容请忽略，诊断仍以运行结果为准。\n\n"
)

_retriever = None
_init_lock = threading.Lock()
_search_lock = threading.Lock()  # 嵌入模型 encode 不保证线程安全，检索串行执行


def get_retriever() -> CorpusRetriever:
    global _retriever
    with _init_lock:
        if _retriever is None:
            _retriever = CorpusRetriever()
    return _retriever


def format_entry(number: int, entry: dict) -> str:
    lines = [
        f"{number}. {entry['title']}",
        "常见原因：" + "；".join(entry.get("causes", [])),
        "排查方法：" + "；".join(entry.get("troubleshoot", [])),
        "修改方向：" + "；".join(entry.get("fix_direction", [])),
    ]
    if entry.get("snippet"):
        lines.append("示例代码：\n" + entry["snippet"])
    return "\n".join(lines)


def build_reference(hits: list[dict]) -> tuple[str, list[str], list[str], int]:
    """返回（参考资料段落, 注入的条目 id, 因超长去掉的条目 id, 正文字数）。"""
    blocks, injected, dropped = [], [], []
    used = 0
    for item in hits:
        entry = item["entry"]
        block = format_entry(len(blocks) + 1, entry)
        cost = len(block) + (2 if blocks else 0)  # 条目之间的空行
        if used + cost > REFERENCE_CHAR_LIMIT:
            dropped.append(entry["id"])
            continue
        blocks.append(block)
        injected.append(entry["id"])
        used += cost
    text = REFERENCE_HEAD + "\n\n".join(blocks) + "\n" if blocks else ""
    return text, injected, dropped, used


def build_base_prompt(state: dict) -> tuple[str, str]:
    """与 step5 的 exception_diagnose_node / logic_diagnose_node 拼法完全一致。"""
    if state["category"] == CATEGORY_EXCEPTION:
        run_result_text = json.dumps(state["run_result"], ensure_ascii=False, indent=2)
        user_prompt = EXCEPTION_USER_TEMPLATE.replace("__ERROR_TYPE__", state["error_type"])
        user_prompt = user_prompt.replace("__RUN_RESULT__", run_result_text)
        user_prompt = user_prompt.replace("__CODE__", add_line_numbers(state["code"]))
        return EXCEPTION_SYSTEM_PROMPT, user_prompt
    user_prompt = LOGIC_USER_TEMPLATE.replace("__ACTUAL_OUTPUT__", state["run_result"]["stdout"].strip())
    user_prompt = user_prompt.replace("__EXPECTED_OUTPUT__", state["expected_output"].strip())
    user_prompt = user_prompt.replace("__CODE__", add_line_numbers(state["code"]))
    return LOGIC_SYSTEM_PROMPT, user_prompt


def build_rag_prompt(state: dict) -> tuple[str, str, dict]:
    system_prompt, user_prompt = build_base_prompt(state)
    plan = build_retrieval_plan(state)
    if plan:
        retriever = get_retriever()
        with _search_lock:
            result = retriever.retrieve(plan)
    else:
        result = {"hits": [], "used_fallback": False}
    hits = result["hits"]
    reference, injected, dropped, chars = build_reference(hits)
    retrieval = {
        "query": plan.get("query", ""),
        "used_fallback": result["used_fallback"],
        "top1_id": hits[0]["entry"]["id"] if hits else None,
        "top1_error_type": hits[0]["entry"].get("error_type") if hits else None,
        "topk_ids": [item["entry"]["id"] for item in hits],
        "topk_error_types": [item["entry"].get("error_type") for item in hits],
        "topk_scores": [round(item.get("final_score", item["score"]), 4) for item in hits],
        "injected_ids": injected,
        "dropped_ids": dropped,
        "reference_chars": chars,
    }
    return system_prompt, user_prompt + reference, retrieval


def diagnose_with_rag(state: dict) -> dict:
    system_prompt, user_prompt, retrieval = build_rag_prompt(state)
    return {"diagnosis": call_model(system_prompt, user_prompt), "retrieval": retrieval}
