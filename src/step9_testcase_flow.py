"""在 step5 的流程后面接上测试用例生成：诊断节点之后进入 testcase_node。

不改 step5 的任何节点和 COMMON_RULES：这里复用 step5 的节点函数，另建一张图。

    START -> run_node -> classify_node -> exception_diagnose_node / logic_diagnose_node -> testcase_node -> END
                                       -> success_node（correct / unverified）-> END（不生成用例）
"""

import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from langgraph.graph import END, START, StateGraph

import step5_branch_flow as s5
from testcase_generator import SUPPORTED_CATEGORIES, generate_testcases

logger = logging.getLogger(__name__)

USER_CODE_LINE_PATTERN = re.compile(r'File "(?:[^"]*[/\\])?user_code\.py", line (\d+)')
RAG_CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "rag_corpus.json"


class TestcaseState(s5.DiagnoseState, total=False):
    testcases: list      # 生成的测试用例，每个是 {input, expected, purpose}
    retrieved_ids: list  # 启用 RAG 时注入的语料条目 ID


def testcase_node(state: TestcaseState) -> dict:
    """只对异常和逻辑错误生成用例；只生成，不运行。"""
    if state["category"] not in SUPPORTED_CATEGORIES:
        return {"testcases": []}
    testcases = generate_testcases(
        code=state["code"],
        category=state["category"],
        error_type=state["error_type"],
        run_result=state["run_result"],
        expected_output=state.get("expected_output") or None,
    )
    return {"testcases": testcases}


def make_rag_diagnose_node(plain_node):
    """和三组实验的 C 组一致：在 B 组 prompt 后追加参考资料块。检索失败时退回不带 RAG 的诊断。"""
    def rag_diagnose_node(state: TestcaseState) -> dict:
        try:
            from eval_group_c import build_rag_prompt
            system_prompt, user_prompt, retrieval = build_rag_prompt(state)
        except Exception as error:
            logger.warning("RAG 检索失败，退回不带 RAG 的诊断：%s", error)
            return {**plain_node(state), "retrieved_ids": []}
        return {
            "diagnosis": s5.call_model(system_prompt, user_prompt),
            "retrieved_ids": list(retrieval.get("injected_ids", [])),
        }

    return rag_diagnose_node


@lru_cache(maxsize=2)
def build_testcase_graph(use_rag: bool = False):
    exception_node = s5.exception_diagnose_node
    logic_node = s5.logic_diagnose_node
    if use_rag:
        exception_node = make_rag_diagnose_node(exception_node)
        logic_node = make_rag_diagnose_node(logic_node)

    graph_builder = StateGraph(TestcaseState)
    graph_builder.add_node("run_node", s5.run_node)
    graph_builder.add_node("classify_node", s5.classify_node)
    graph_builder.add_node("exception_diagnose_node", exception_node)
    graph_builder.add_node("logic_diagnose_node", logic_node)
    graph_builder.add_node("success_node", s5.success_node)
    graph_builder.add_node("testcase_node", testcase_node)

    graph_builder.add_edge(START, "run_node")
    graph_builder.add_edge("run_node", "classify_node")
    graph_builder.add_conditional_edges(
        "classify_node",
        s5.route_by_category,
        {
            s5.CATEGORY_EXCEPTION: "exception_diagnose_node",
            s5.CATEGORY_LOGIC_ERROR: "logic_diagnose_node",
            s5.CATEGORY_CORRECT: "success_node",
            s5.CATEGORY_UNVERIFIED: "success_node",
        },
    )
    graph_builder.add_edge("exception_diagnose_node", "testcase_node")
    graph_builder.add_edge("logic_diagnose_node", "testcase_node")
    graph_builder.add_edge("testcase_node", END)
    graph_builder.add_edge("success_node", END)

    return graph_builder.compile()


def make_initial_state(code: str, expected_output: str = "") -> dict:
    return {
        "code": code,
        "expected_output": expected_output or "",
        "run_result": {},
        "category": "",
        "error_type": "",
        "diagnosis": "",
        "testcases": [],
        "retrieved_ids": [],
    }


def extract_error_line(stderr_text: str) -> int | None:
    """从 Python traceback 中取最后一条指向用户代码的行号；无法判断时返回 None。"""
    line_numbers = USER_CODE_LINE_PATTERN.findall(stderr_text or "")
    if not line_numbers:
        return None
    try:
        return int(line_numbers[-1])
    except ValueError:
        return None


@lru_cache(maxsize=1)
def _load_rag_corpus_index() -> dict[str, dict]:
    """按 id 索引参考语料；读取失败时返回空索引，前端只展示 retrieved_ids。"""
    try:
        with RAG_CORPUS_PATH.open(encoding="utf-8") as corpus_file:
            corpus = json.load(corpus_file)
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("读取 RAG 语料失败：%s", error)
        return {}

    if isinstance(corpus, dict):
        corpus = corpus.get("items") or corpus.get("entries") or []
    if not isinstance(corpus, list):
        return {}
    return {
        item["id"]: item
        for item in corpus
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }


def build_retrieved_items(retrieved_ids: list) -> list[dict]:
    """把内部语料 id 转成可读的参考知识；查不到的条目只保留 id。"""
    corpus_index = _load_rag_corpus_index()
    items = []
    for item_id in retrieved_ids or []:
        if item_id is None:
            continue
        item_id = str(item_id)
        entry = corpus_index.get(item_id)
        if entry is None:
            items.append({"id": item_id})
            continue
        items.append(
            {
                "id": item_id,
                "error_type": str(entry.get("error_type") or ""),
                "title": str(entry.get("title") or ""),
            }
        )
    return items


def diagnose_for_ui(code: str, expected_output: str = "", use_rag: bool = True) -> dict:
    """前端入口：跑完整流程，返回诊断字段、error_line 与可读的参考知识。"""
    final_state = build_testcase_graph(use_rag).invoke(make_initial_state(code, expected_output))
    run_result = final_state.get("run_result") or {}
    retrieved_ids = final_state.get("retrieved_ids") or []
    return {
        "diagnosis": final_state.get("diagnosis", ""),
        "category": final_state.get("category", ""),
        "error_type": final_state.get("error_type", ""),
        "error_line": extract_error_line(run_result.get("stderr", "")),
        "retrieved_ids": retrieved_ids,
        "retrieved_items": build_retrieved_items(retrieved_ids),
        "testcases": final_state.get("testcases") or [],
    }
