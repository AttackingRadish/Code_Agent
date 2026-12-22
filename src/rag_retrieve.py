import json
import os
import re
from pathlib import Path

# 必须在 import faiss / torch（rag_build 会间接导入 torch）之前设置；用 setdefault，命令行手动指定的值优先
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# 默认离线：嵌入模型只从本地 Hugging Face 缓存加载，不再联网查询 Hub。
# 新机器首次运行前，需要手动 HF_HUB_OFFLINE=0 下载模型（运行一次 rag_build.py 即可）：
#   cd src && HF_HUB_OFFLINE=0 ../venv/bin/python rag_build.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import faiss

from rag_build import (
    CORPUS_PATH,
    EMBEDDING_MODEL_NAME,
    INDEX_PATH,
    META_PATH,
    file_sha256,
    load_embedding_model,
)


# bge 官方建议：query 加这个前缀，语料不加
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# 与 step5_branch_flow 的 CATEGORY_* 取值保持一致。
# 这里不 import step5，因为之后 step5 要 import 本文件，避免循环导入。
FLOW_CATEGORY_EXCEPTION = "exception"
FLOW_CATEGORY_LOGIC_ERROR = "logic_error"
TIMEOUT_ERROR_TYPE = "TimeoutError"  # step3 超时后写进 stderr 的异常名

TOP_K_BY_CATEGORY = {"exception": 2, "timeout": 2, "logic": 3}

# ---------- 检索规则（阈值 + 重排）----------
# 1. exception / timeout：先按 error_type / category 过滤，过滤后有结果就直接取 top-k，不设阈值。
#    依据：32 条语料的测试里，过滤后正确条目的分数最低只有 0.515，卡 0.65 会误挡第 1、2、4、5 题。
# 2. 过滤后为空（比如语料里没有这个异常名）：退回全库，只保留向量分 >= FALLBACK_SCORE_THRESHOLD 的条目，
#    一条都不够就返回空列表，由调用方按“没有参考资料”处理。
#    0.65 来自全库排序里错误条目的最高分 0.636（第 6 题），这条规则目前还没被真实触发过。
# 3. logic：只在 category == "logic" 的语料里检索（排除异常 / 超时条目），不卡阈值，按合成分排序：
#        合成分 = 向量分 + KEYWORD_MATCH_WEIGHT × 关键词命中数
#    关键词命中数 = 该条语料的 code_patterns（正则）里，能在学习者代码中 re.search 到的个数（re.MULTILINE，每条最多算 1 次）。
#    keywords 只参与嵌入，不参与重排；code_patterns 只参与重排，不参与嵌入。关键词已封版，不再针对单题补。
FALLBACK_SCORE_THRESHOLD = 0.65
# 待校准参数，0.1 只是初始值。逻辑语料的向量分大致在 0.48–0.61，彼此只差 0.1 左右，
# 所以命中 1 个关键词（+0.1）就足以改变排序；如果出现“关键词碰巧命中、把正确条目挤下去”，先调小 w。
KEYWORD_MATCH_WEIGHT = 0.1
TIMEOUT_QUERY_PREFIX = "程序运行超时 死循环"
LOGIC_QUERY_PREFIX = "输出与预期不符"
LOGIC_OUTPUT_LIMIT = 200
LOGIC_CODE_LIMIT = 600

# traceback 里指向学习者代码的行，例如：  File "user_code.py", line 28, in order_total
USER_CODE_LINE_PATTERN = re.compile(r'File "(?:[^"]*[/\\])?user_code\.py", line (\d+)')
LOOP_LINE_PATTERN = re.compile(r"^\s*(while|for)\b")


# ---------- 构造 query ----------

def map_corpus_category(flow_category: str, error_type: str) -> str:
    """把流程里的类别映射到语料的 category；运行成功的类别返回空字符串，表示不检索。"""
    if flow_category == FLOW_CATEGORY_EXCEPTION:
        return "timeout" if error_type == TIMEOUT_ERROR_TYPE else "exception"
    if flow_category == FLOW_CATEGORY_LOGIC_ERROR:
        return "logic"
    return ""


def extract_exception_line(stderr_text: str) -> str:
    """traceback 最后一行顶格的内容，例如 KeyError: 'level'。"""
    for line in reversed(stderr_text.strip().splitlines()):
        if line and not line[0].isspace():
            return line.strip()
    return ""


def extract_error_source_line(stderr_text: str, code: str) -> str:
    """traceback 里最后一次指向学习者代码的那一行源码（调用链最深处）。"""
    line_numbers = USER_CODE_LINE_PATTERN.findall(stderr_text)
    if not line_numbers:
        return ""
    code_lines = code.split("\n")
    line_index = int(line_numbers[-1]) - 1
    if 0 <= line_index < len(code_lines):
        return code_lines[line_index].strip()
    return ""


def extract_loop_lines(code: str) -> str:
    return "\n".join(line.strip() for line in code.split("\n") if LOOP_LINE_PATTERN.match(line))


# ---------- 逻辑题 query（第 3 步）----------
# legacy：前缀 + 实际输出 + 预期输出 + 代码前 600 字（原写法）
# diff_keylines：前缀 + 逐行差异描述 + 代码里的结构行（def / for / while / class），不放其他代码（可选模式）
# 纯 diff 模式（不放代码）已删除：向量差距更差，且丢掉关键词后 w=0.1 下只剩 7/14。
# 第一批留出题已被正则污染，只看趋势，不用来调措辞。
LOGIC_QUERY_MODE = "legacy"
LOGIC_QUERY_MODES = ("legacy", "diff_keylines")
LOGIC_DIFF_MAX_LINES = 5
LOGIC_DIFF_VALUE_LIMIT = 80
LOGIC_KEYLINE_LIMIT = 8
KEY_LINE_PATTERN = re.compile(r"^\s*(def|for|while|class)\b")
MISSING_LINE = "（没有这一行）"


def build_output_diff(actual: str, expected: str) -> str:
    """逐行比较实际输出和预期输出，只描述不同的行。"""
    actual_lines = actual.strip().splitlines()
    expected_lines = expected.strip().splitlines()
    diff_lines = [f"实际输出 {len(actual_lines)} 行，预期输出 {len(expected_lines)} 行"]
    for line_index in range(max(len(actual_lines), len(expected_lines))):
        actual_value = actual_lines[line_index] if line_index < len(actual_lines) else MISSING_LINE
        expected_value = expected_lines[line_index] if line_index < len(expected_lines) else MISSING_LINE
        if actual_value.strip() != expected_value.strip():
            diff_lines.append(
                f"第 {line_index + 1} 行不同：实际 {actual_value.strip()[:LOGIC_DIFF_VALUE_LIMIT]}"
                f"｜预期 {expected_value.strip()[:LOGIC_DIFF_VALUE_LIMIT]}"
            )
        if len(diff_lines) > LOGIC_DIFF_MAX_LINES:
            break
    return "\n".join(diff_lines)


def extract_key_lines(code: str) -> str:
    key_lines = [line.strip() for line in code.split("\n") if KEY_LINE_PATTERN.match(line)]
    return "\n".join(key_lines[:LOGIC_KEYLINE_LIMIT])


def build_logic_query_parts(actual: str, expected: str, code: str) -> list[str]:
    if LOGIC_QUERY_MODE not in LOGIC_QUERY_MODES:
        raise ValueError(f"LOGIC_QUERY_MODE 必须是 {LOGIC_QUERY_MODES} 之一")
    if LOGIC_QUERY_MODE == "legacy":
        return [
            LOGIC_QUERY_PREFIX,
            "实际输出：" + actual.strip()[:LOGIC_OUTPUT_LIMIT],
            "预期输出：" + expected.strip()[:LOGIC_OUTPUT_LIMIT],
            code[:LOGIC_CODE_LIMIT],
        ]
    # diff_keylines
    return [LOGIC_QUERY_PREFIX, build_output_diff(actual, expected), extract_key_lines(code)]


def build_retrieval_plan(state: dict) -> dict:
    """根据 classify_node 之后的 state 决定检索方式。运行成功的类别返回空 dict。"""
    corpus_category = map_corpus_category(state["category"], state["error_type"])
    if not corpus_category:
        return {}

    run_result = state["run_result"]
    code = state["code"]

    if corpus_category == "exception":
        query_parts = [
            extract_exception_line(run_result["stderr"]),
            extract_error_source_line(run_result["stderr"], code),
        ]
        filter_field, filter_value = "error_type", state["error_type"]
    elif corpus_category == "timeout":
        query_parts = [TIMEOUT_QUERY_PREFIX, extract_loop_lines(code)]
        filter_field, filter_value = "category", "timeout"
    else:
        query_parts = build_logic_query_parts(run_result["stdout"], state.get("expected_output") or "", code)
        filter_field, filter_value = "category", "logic"  # 规则 3：排除异常 / 超时条目

    return {
        "corpus_category": corpus_category,
        "query": "\n".join(part for part in query_parts if part),
        "filter_field": filter_field,
        "filter_value": filter_value,
        "top_k": TOP_K_BY_CATEGORY[corpus_category],
        "code": code,  # 逻辑题关键词重排用完整代码，不受 LOGIC_CODE_LIMIT 截断
    }


# ---------- 检索 ----------

def count_keyword_hits(patterns: list[str], code: str) -> int:
    """code_patterns 里有几条正则能在学习者代码中匹配到（re.MULTILINE，每条最多算 1 次）。"""
    return sum(1 for pattern in patterns if pattern and re.search(pattern, code, re.MULTILINE))


class CorpusRetriever:
    def __init__(self):
        if not INDEX_PATH.exists() or not META_PATH.exists():
            raise SystemExit("找不到向量库，请先运行 rag_build.py")

        self.index = faiss.read_index(str(INDEX_PATH))
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.entries = meta["entries"]

        if meta["embedding_model"] != EMBEDDING_MODEL_NAME:
            raise SystemExit(f"向量库是用 {meta['embedding_model']} 建的，和当前的 {EMBEDDING_MODEL_NAME} 不一致，请重新运行 rag_build.py")
        if self.index.ntotal != len(self.entries):
            raise SystemExit("索引条数和元数据条数不一致，请重新运行 rag_build.py")
        if CORPUS_PATH.exists() and file_sha256(CORPUS_PATH) != meta["corpus_sha256"]:
            print("⚠️ rag_corpus.json 在建库之后改过，当前检索用的还是旧库，请重新运行 rag_build.py")

        self.model = load_embedding_model()

    def rank_all(self, query: str) -> list[dict]:
        """返回全部语料按相似度从高到低的排序，每项带 score。"""
        query_vector = self.model.encode(
            [QUERY_INSTRUCTION + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        scores, positions = self.index.search(query_vector, self.index.ntotal)
        ranked = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            ranked.append({"score": float(score), "entry": self.entries[position]})
        return ranked

    def retrieve(self, plan: dict) -> dict:
        """按文件顶部的“检索规则”取 top-k。

        返回：
          hits：最终给 prompt 用的条目，可能为空（退回全库且没有条目过阈值）
          ranked_all：全库按向量分排序（不过滤、不重排），测试脚本用来看分数分布
          used_fallback：是否因为过滤后为空而退回了全库
        逻辑题的 hits 每项额外带 keyword_hits 和 final_score。
        """
        ranked = self.rank_all(plan["query"])
        top_k = plan["top_k"]
        filtered = [item for item in ranked if item["entry"][plan["filter_field"]] == plan["filter_value"]]

        if plan["corpus_category"] == "logic":
            # 规则 3：只在逻辑语料里排，按合成分重排，不卡阈值
            reranked = []
            for item in filtered:
                keyword_hits = count_keyword_hits(item["entry"].get("code_patterns", []), plan["code"])
                reranked.append({
                    **item,
                    "keyword_hits": keyword_hits,
                    "final_score": item["score"] + KEYWORD_MATCH_WEIGHT * keyword_hits,
                })
            reranked.sort(key=lambda item: item["final_score"], reverse=True)
            return {"hits": reranked[:top_k], "ranked_all": ranked, "used_fallback": False}

        if filtered:
            # 规则 1：过滤后有结果，直接取 top-k，不设阈值
            return {"hits": filtered[:top_k], "ranked_all": ranked, "used_fallback": False}

        # 规则 2：过滤后为空，退回全库，只保留过阈值的条目
        passed = [item for item in ranked if item["score"] >= FALLBACK_SCORE_THRESHOLD]
        return {"hits": passed[:top_k], "ranked_all": ranked, "used_fallback": True}
