"""Streamlit 入口：把现有的 ui/index.html 包装成代码诊断组件。

运行：
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from step9_testcase_flow import diagnose_for_ui
except Exception as import_error:  # 页面仍可打开，点击诊断时返回可读的错误提示。
    diagnose_for_ui = None
    _IMPORT_ERROR: Exception | None = import_error
else:
    _IMPORT_ERROR = None


st.set_page_config(layout="wide", page_title="代码诊断台")

_diagnosis_component = components.declare_component(
    "code_diagnosis_ui",
    path=str(ROOT / "ui"),
)

_STATE_KEY = "code_diagnosis_ui_state"

_PAGE_CSS = """
<style>
  /* 去掉 Streamlit 默认边距，让自定义组件铺满页面。 */
  [data-testid="stAppViewContainer"] { padding: 0 !important; }
  [data-testid="stAppViewContainer"] > .main,
  [data-testid="stMain"] { padding: 0 !important; }
  .block-container,
  [data-testid="stMainBlockContainer"] {
    padding: 0 !important;
    max-width: none !important;
  }
  [data-testid="stHeader"],
  [data-testid="stToolbar"],
  [data-testid="stDecoration"],
  footer { display: none !important; }
  [data-testid="stVerticalBlock"] { gap: 0 !important; }
  /* 仅用于注入样式的 markdown 容器不应占据一行。 */
  [data-testid="stElementContainer"]:has(style) { display: none !important; }
  [data-testid="stCustomComponentV1"] {
    display: block !important;
    margin: 0 !important;
    width: 100% !important;
    height: 100vh !important;
    border: 0 !important;
  }
  html, body { overflow: hidden !important; }
</style>
"""


def _new_state() -> dict[str, Any]:
    return {
        "processed_request_id": None,
        "result": None,
        "error": None,
    }


def _normalise_result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    """只保留前端渲染需要的字段，并确保 requestId 原样回传。"""
    error_line = result.get("error_line")
    if isinstance(error_line, str):
        error_line = error_line.strip()
        error_line = int(error_line) if error_line.isdigit() else None
    elif not isinstance(error_line, int) or isinstance(error_line, bool):
        error_line = None

    return {
        "requestId": request_id,
        "diagnosis": result.get("diagnosis") or "",
        "category": result.get("category") or "",
        "error_type": result.get("error_type") or "",
        "error_line": error_line,
        "retrieved_ids": result.get("retrieved_ids") or [],
        "retrieved_items": result.get("retrieved_items") or [],
        "testcases": result.get("testcases") or [],
    }


def _error_message(error: Exception) -> str:
    message = f"{type(error).__name__}: {error}"
    # 避免异常详情过长把结果区撑得难以阅读。
    return message if len(message) <= 800 else message[:800] + "…"


st.markdown(_PAGE_CSS, unsafe_allow_html=True)

state = st.session_state.setdefault(_STATE_KEY, _new_state())
component_value = _diagnosis_component(
    result=state.get("result"),
    error=state.get("error"),
    key="code_diagnosis_ui",
    default=None,
)

if (
    isinstance(component_value, dict)
    and component_value.get("action") == "diagnose"
):
    request_id = component_value.get("requestId")

    if request_id is not None and request_id != state.get("processed_request_id"):
        # 一旦开始处理就记下 requestId。组件 rerun 时还会带着同一个值回来，
        # 这次命中缓存分支，直接复用 session_state 中的结果，避免重复诊断。
        state["processed_request_id"] = request_id
        state["result"] = None
        state["error"] = None

        try:
            if diagnose_for_ui is None:
                raise RuntimeError(f"无法加载 diagnose_for_ui：{_IMPORT_ERROR}")

            result = diagnose_for_ui(
                component_value.get("code") or "",
                component_value.get("expected_output") or "",
                use_rag=bool(component_value.get("use_rag")),
            )
            if not isinstance(result, dict):
                raise TypeError("diagnose_for_ui 没有返回 dict")

            state["result"] = _normalise_result(request_id, result)
        except Exception as error:
            state["error"] = {
                "requestId": request_id,
                "message": _error_message(error),
            }

        st.rerun()
