"""测试用例生成模块：根据报错或逻辑错误，生成 2–3 个面向初学者的验证小测试。

只生成用例，不运行。供 step9_testcase_flow.py 的 testcase_node 调用。
"""

import json
import logging
import re

from step3_run_code_tool import get_client
from step5_branch_flow import (
    CATEGORY_EXCEPTION,
    CATEGORY_LOGIC_ERROR,
    MODEL_NAME,
    add_line_numbers,
)

logger = logging.getLogger(__name__)

SUPPORTED_CATEGORIES = (CATEGORY_EXCEPTION, CATEGORY_LOGIC_ERROR)
REQUIRED_FIELDS = ("input", "expected", "purpose")
MIN_CASES = 2
MAX_CASES = 3
MAX_ATTEMPTS = 2  # 第一次 + 解析或措辞校验失败后重试一次
OUTPUT_LIMIT_CHARS = 1500  # stdout 保留开头、stderr 保留结尾（traceback 最后一行才是真正的报错）
DEFAULT_FILENAME = "snippet.py"

_INTERNAL_TEMP_FILENAME_PATTERN = re.compile(
    r'(?:[^\s"\'`<>，。；：()（）]*[\\/])?user_code\.py'
)

_FORBIDDEN_TESTCASE_TERMS = (
    "当前代码",
    "改好",
    "本次问题",
    "复现",
    "根因",
    "诊断",
    "评测",
    "调试",
    "user_code.py",
    "临时文件",
    "子进程",
    "traceback",
)

# 最近一次失败的原因；成功时清空。便于测试脚本和前端排查
last_failure_reason = ""

SYSTEM_PROMPT = """你是一名耐心的编程辅导老师，正在给初学者设计 2 到 3 个动手小测试，帮助学习者确认自己对代码的理解。请用辅导老师对学生说话的口吻来写，不要像评测脚本或内部检查报告。

你会收到学习者的代码、真实运行结果和识别出的错误类型，逻辑错误还会附带预期输出。运行结果里可能有内部运行信息，只用来判断事实，不要把它们照抄到用例里。

要求：
1. 生成 2 到 3 个测试用例。每个用例只改输入数据或操作，用来观察一个具体行为；其中至少有一个用例能让学习者看到这次出错的现象。不要给出完整的修复代码。
2. 每个用例有三个字段，都要写给初学者看：
   - input：学习者可以直接照做的输入或操作，例如 check_score(75)、get_third([1, 2])。如果代码有语法错误、需要先补一处才能运行，就写成“先补上第 1 行末尾的冒号，再运行 check_score(75)”这样的操作。输入包含多行代码时，必须在 JSON 字符串中用 \\n 保留换行，不能压成一行；如果用例是“在原代码某行插入/修改”，先写成“在第 N 行前/后插入/修改……”并带上原代码行号或该行上下文，方便学习者对照，不要只给一段孤立代码。不要出现 user_code.py、临时文件、临时目录、子进程、traceback 路径、File "..."、line N 等内部实现细节。
   - expected：写运行后会看到什么，或修复后应该输出什么，用自然语言说清楚，例如“输出「及格」”“会看到 IndexError，提示列表索引超出范围”。不要写“当前代码会抛出……”“改好后会……”这类对比句子。expected 包含多行输出时，也用 \\n 保留换行，不要压成一行。
   - purpose：用初学者能懂的一句话说明这个用例测什么，例如“验证 75 分时函数返回及格”“确认列表长度足够时能正常取到第三个元素”。不要用“复现本次问题”“确认本次根因”“验证诊断”之类的内部腔调。
3. 三个字段里都不要出现“当前代码、改好后、本次问题、复现、根因、诊断、评测”这类内部评测词，也不要用“调试”口吻；不要出现 user_code.py、临时文件、子进程、traceback 路径等内部细节。提到的行号和变量名要与代码对得上。多行 input / expected 必须用 \\n 保留换行；使用“插入/修改原代码”的写法时，要写明原代码行号或上下文。
4. 只生成用例，不需要运行；语言简洁、友好、具体。
5. 只输出一个 JSON 数组，不要任何其他文字，不要 Markdown 代码块。格式：
[{"input": "...", "expected": "...", "purpose": "..."}]
"""

USER_TEMPLATE = """请为下面这段代码生成测试用例。

【问题类别】
__CATEGORY__

【错误类型】
__ERROR_TYPE__

【运行结果】
__RUN_RESULT__

【预期输出】
__EXPECTED_OUTPUT__

【学习者的代码】
__CODE__
"""

CATEGORY_LABELS = {
    CATEGORY_EXCEPTION: "运行报错（exception）",
    CATEGORY_LOGIC_ERROR: "逻辑错误（logic_error）：能运行，但输出与预期不符",
}


def format_run_result(run_result: dict) -> str:
    stdout = (run_result.get("stdout") or "").strip()
    stderr = (run_result.get("stderr") or "").strip()
    if len(stdout) > OUTPUT_LIMIT_CHARS:
        stdout = stdout[:OUTPUT_LIMIT_CHARS] + "\n...(后面省略)"
    if len(stderr) > OUTPUT_LIMIT_CHARS:
        stderr = "(前面省略)...\n" + stderr[-OUTPUT_LIMIT_CHARS:]
    return (
        f"returncode: {run_result.get('returncode', '-')}\n"
        f"stdout:\n{stdout or '(无输出)'}\n"
        f"stderr:\n{stderr or '(无)'}"
    )


def build_user_prompt(code: str, category: str, error_type: str, run_result: dict, expected_output) -> str:
    # 先替换其他占位符，最后替换代码，避免用户代码里的文字被误替换
    user_prompt = USER_TEMPLATE.replace("__CATEGORY__", CATEGORY_LABELS.get(category, category))
    user_prompt = user_prompt.replace("__ERROR_TYPE__", error_type or "(未识别)")
    user_prompt = user_prompt.replace("__RUN_RESULT__", format_run_result(run_result or {}))
    user_prompt = user_prompt.replace("__EXPECTED_OUTPUT__", (expected_output or "").strip() or "(未提供)")
    user_prompt = user_prompt.replace("__CODE__", add_line_numbers(code))
    return user_prompt


def call_testcase_model(messages: list[dict]) -> str:
    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        reasoning_effort="none",
    )
    return response.choices[0].message.content or ""


def to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False)


def sanitize_testcase_field(text: str, filename: str = DEFAULT_FILENAME) -> str:
    """去掉三个字段中暴露的内部临时文件名及其路径。"""
    replacement = (filename or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not replacement or replacement == "user_code.py":
        replacement = DEFAULT_FILENAME
    return _INTERNAL_TEMP_FILENAME_PATTERN.sub(replacement, text)


# 兼容之前只接收 input 字段的函数名。
sanitize_testcase_input = sanitize_testcase_field


def find_forbidden_testcase_terms(testcases: list[dict]) -> str:
    """返回第一条带内部评测口吻/实现细节的措辞问题；没有则返回空字符串。"""
    for index, testcase in enumerate(testcases, start=1):
        for field in REQUIRED_FIELDS:
            lowered = testcase[field].casefold()
            for term in _FORBIDDEN_TESTCASE_TERMS:
                if term.casefold() in lowered:
                    return f"第 {index} 个用例的 {field} 出现不适合给初学者看的词：{term}"
    return ""


def parse_testcases(
    reply: str, filename: str = DEFAULT_FILENAME
) -> tuple[list[dict], str]:
    """解析模型输出。成功返回 (用例列表, "")，失败返回 ([], 原因)。"""
    cleaned = reply.strip()
    cleaned = re.sub(r"^```[A-Za-z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end <= start:
        return [], "输出里没有 JSON 数组"

    try:
        data = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as error:
        return [], f"JSON 解析失败：{error}"
    if not isinstance(data, list):
        return [], "顶层不是数组"

    testcases = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            return [], f"第 {index} 个用例不是对象"
        testcase = {
            field: sanitize_testcase_field(to_text(item.get(field)), filename)
            for field in REQUIRED_FIELDS
        }
        missing_fields = [field for field, value in testcase.items() if not value]
        if missing_fields:
            return [], f"第 {index} 个用例缺少字段：{'、'.join(missing_fields)}"
        testcases.append(testcase)

    if len(testcases) < MIN_CASES:
        return [], f"只有 {len(testcases)} 个用例，至少需要 {MIN_CASES} 个"
    if len(testcases) > MAX_CASES:
        logger.info("模型给了 %d 个用例，只保留前 %d 个", len(testcases), MAX_CASES)
        testcases = testcases[:MAX_CASES]

    wording_problem = find_forbidden_testcase_terms(testcases)
    if wording_problem:
        return [], wording_problem
    return testcases, ""


def generate_testcases(
    code,
    category,
    error_type,
    run_result,
    expected_output=None,
    filename: str = DEFAULT_FILENAME,
) -> list[dict]:
    """生成 2–3 个测试用例，每个是 {input, expected, purpose}。

    只对 exception / logic_error 生成；其他类别直接返回空列表。
    解析失败重试一次，仍失败返回空列表，原因记在 last_failure_reason 和日志里。
    filename 用于清洗 input 中暴露的临时文件名，默认 snippet.py。
    """
    global last_failure_reason
    if category not in SUPPORTED_CATEGORIES:
        last_failure_reason = ""
        return []

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(code, category, error_type, run_result, expected_output)},
    ]
    failure_reason = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            reply = call_testcase_model(messages)
        except Exception as error:
            failure_reason = f"第 {attempt} 次调用模型失败：{error}"
            logger.warning(failure_reason)
            continue

        testcases, parse_reason = parse_testcases(reply, filename)
        if testcases:
            last_failure_reason = ""
            return testcases

        failure_reason = f"第 {attempt} 次输出无法使用：{parse_reason}"
        logger.warning(failure_reason)
        messages = messages + [
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": (
                    f"上面的输出不能直接给学习者看（{parse_reason}）。请重新输出：只输出一个 JSON 数组，"
                    f"包含 {MIN_CASES} 到 {MAX_CASES} 个对象，每个对象都有 input、expected、purpose 三个字段，"
                    "三个字段都用辅导老师对初学者说话的口吻。不要出现“当前代码、改好后、本次问题、"
                    "复现、根因、诊断、评测”等内部词，也不要出现 user_code.py、临时文件、子进程、"
                    "traceback 路径等内部实现细节。多行 input、expected 要用 \\n 保留换行；如果是在"
                    "原代码某行插入或修改，要写明原代码行号或上下文。input 写成学习者能直接照做的操作（语法错误可写成"
                    "“先补上第 1 行末尾的冒号，再运行 check_score(75)”），expected 写运行后会看到什么"
                    "或修复后的输出，purpose 写这个用例测什么。只输出 JSON 数组。"
                ),
            },
        ]

    last_failure_reason = failure_reason
    return []
