import hashlib
import json
import re
import os
import sys
from importlib.metadata import version
from pathlib import Path

# 必须在 import faiss / torch 之前设置，否则不生效；用 setdefault，命令行手动指定的值优先
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# 默认离线：嵌入模型只从本地 Hugging Face 缓存加载，不再联网查询 Hub
# （网络不通时，每次请求都要等 TCP 超时再重试，建库会卡十几分钟）。
# 新机器首次运行前，需要手动 HF_HUB_OFFLINE=0 下载模型，下载一次即可：
#   cd src && HF_HUB_OFFLINE=0 ../venv/bin/python rag_build.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ---------- 路径与模型 ----------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "data" / "rag_corpus.json"
INDEX_DIR = PROJECT_ROOT / "data" / "rag_index"
INDEX_PATH = INDEX_DIR / "corpus.faiss"
META_PATH = INDEX_DIR / "corpus_meta.json"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"


# ---------- 语料字段 ----------

REQUIRED_FIELDS = {
    "id": str,
    "language": str,
    "category": str,
    "error_type": str,
    "title": str,
    "error_patterns": list,
    "causes": list,
    "troubleshoot": list,
    "fix_direction": list,
    "snippet": str,
    "keywords": list,
}
VALID_CATEGORIES = {"exception", "logic", "timeout"}
MAX_SNIPPET_LINES = 2


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_corpus(corpus_path: Path) -> list[dict]:
    entries = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"{corpus_path} 的内容必须是非空数组")
    return entries


def validate_corpus(entries: list[dict]) -> None:
    """把所有问题一次列出来，方便整理语料时一次改完。"""
    problems = []
    seen_ids = set()

    for position, entry in enumerate(entries):
        entry_label = f"第 {position + 1} 条（id={entry.get('id', '?')}）"
        for field_name, field_type in REQUIRED_FIELDS.items():
            if field_name not in entry:
                problems.append(f"{entry_label} 缺少字段 {field_name}")
            elif not isinstance(entry[field_name], field_type):
                problems.append(f"{entry_label} 的 {field_name} 应该是 {field_type.__name__}")

        entry_id = entry.get("id")
        if entry_id in seen_ids:
            problems.append(f"{entry_label} 的 id 重复")
        seen_ids.add(entry_id)

        if entry.get("category") not in VALID_CATEGORIES:
            problems.append(f"{entry_label} 的 category 必须是 {sorted(VALID_CATEGORIES)} 之一")

        snippet_lines = str(entry.get("snippet", "")).strip().splitlines()
        if len(snippet_lines) > MAX_SNIPPET_LINES:
            problems.append(f"{entry_label} 的 snippet 有 {len(snippet_lines)} 行，最多 {MAX_SNIPPET_LINES} 行")

        # code_patterns：逻辑条目重排用的正则，不参与嵌入
        code_patterns = entry.get("code_patterns", [])
        if not isinstance(code_patterns, list):
            problems.append(f"{entry_label} 的 code_patterns 应该是 list")
        else:
            if entry.get("category") == "logic" and not code_patterns:
                problems.append(f"{entry_label} 是逻辑条目，缺少 code_patterns")
            for pattern in code_patterns:
                try:
                    re.compile(pattern)
                except (re.error, TypeError) as error:
                    problems.append(f"{entry_label} 的 code_patterns 里有无效正则 {pattern!r}：{error}")

    if problems:
        raise SystemExit("语料检查未通过：\n" + "\n".join(problems))


def build_embedding_text(entry: dict) -> str:
    """参与嵌入的只有 title + error_patterns + causes + keywords；排查和修改内容只在命中后放进 prompt。"""
    text_parts = [entry["title"]]
    text_parts.extend(entry["error_patterns"])
    text_parts.extend(entry["causes"])
    text_parts.append("代码特征：" + " ".join(entry["keywords"]))
    return "\n".join(text_parts)


def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")


def build_index() -> None:
    entries = load_corpus(CORPUS_PATH)
    validate_corpus(entries)

    embedding_texts = [build_embedding_text(entry) for entry in entries]
    model = load_embedding_model()
    # 向量归一化后，内积就等于余弦相似度
    vectors = model.encode(embedding_texts, normalize_embeddings=True, convert_to_numpy=True)
    vectors = np.asarray(vectors, dtype="float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))

    # 元数据按下标和向量一一对应；记下语料哈希，检索时能发现“改了语料没重建”
    meta = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "dimension": int(vectors.shape[1]),
        "corpus_path": str(CORPUS_PATH.relative_to(PROJECT_ROOT)),
        "corpus_sha256": file_sha256(CORPUS_PATH),
        "entries": entries,
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"语料条数：{len(entries)}")
    print(f"向量维度：{vectors.shape[1]}")
    print(f"索引文件：{INDEX_PATH.relative_to(PROJECT_ROOT)}")
    print(f"元数据：{META_PATH.relative_to(PROJECT_ROOT)}")
    print()
    print("各类型条数：")
    type_counts = {}
    for entry in entries:
        type_key = f"{entry['category']} / {entry['error_type']}"
        type_counts[type_key] = type_counts.get(type_key, 0) + 1
    for type_key, count in sorted(type_counts.items()):
        print(f"  {type_key}：{count}")


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}")
    for package_name in ("faiss-cpu", "sentence-transformers", "torch"):
        print(f"{package_name}=={version(package_name)}")
    print(f"嵌入模型：{EMBEDDING_MODEL_NAME}")
    print()
    build_index()
