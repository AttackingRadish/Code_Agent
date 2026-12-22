import json
import re
import sys
from datetime import datetime
from pathlib import Path

# 复用 step3 的客户端，step5 的状态图（不带重试，评估的是 prompt 本身的表现）和规则文本，step7 的挑战用例
from step3_run_code_tool import get_client, run_python_code
from step5_branch_flow import COMMON_RULES, FOUR_SECTION_TITLES, MODEL_NAME, build_graph
from step7_complex_challenges import COMPLEX_TEST_CASES


# ---------- 评委配置 ----------
# 评委不能和被测模型一样不稳定，所以把 reasoning_effort 调高
JUDGE_MODEL = MODEL_NAME
JUDGE_REASONING_EFFORT = "high"

DEFAULT_CASE_INDEX = 4
DEFAULT_RUN_COUNT = 10
OUTPUT_ROOT = Path(__file__).parent / "eval_runs"


# ---------- 通用检查项 ----------

# 修改方向里出现这些写法，说明是在掩盖错误而不是修复根因
MASKING_PATTERNS = [r"return\s+0\b", r"return\s+None\b", r"\btry\s*:", r"\bexcept\b"]

GENERIC_JUDGE_QUESTIONS = [
    {
        "id": "single_fix_direction",
        "question": "【修改方向】是否只给出一种修复思路；如果给出多种，是否每一种都能单独完整修复根因？（防御性兜底、掩盖错误的写法不算修复）",
    },
    {
        "id": "facts_accurate",
        "question": "【根因定位】中提到的具体事实（行号、元素个数、变量的值和类型）是否全部与代码和运行结果一致？",
    },
    {
        "id": "troubleshoot_valid",
        "question": "【排查思路】各步骤的验证目的是否各不相同，并且每一步都能真正验证它声称要验证的内容（没有模糊、位置错误或无法验证的步骤）？判断时注意：（1）只有插在原程序流程里的观察操作才要求不改变程序状态，例如在第一次统计之前为了打印而遍历、耗尽生成器，导致后面的统计变化，判为不通过；另写一段代码、用新建的对象做的单独小实验不算改变状态。（2）步骤是否套用了修复方案由 troubleshoot_no_fix 单独判断，这一项不因此扣分。（3）步骤里的行号与代码对不上，或所指位置不存在、不合理，判为不通过。",
    },
    {
        "id": "troubleshoot_no_fix",
        "question": "【排查思路】中是否没有任何步骤先套用修复方案、再看问题是否消失？（例如“先把它改成修复后的写法，看错误是否不再出现 / 结果是否恢复正常”，或“先转成列表再传进去，对比 count 的变化”，都算违规，即使声明这一步只是用来验证；只用来观察当前状态的打印，例如 print(list(g)) 查看是否已为空，或对一个新建的生成器做单独小实验，不算违规）",
    },
]


# ---------- 各挑战专属检查项 ----------
# fix_forbidden：修改方向里不应出现的写法
# judge_questions：需要评委判断的专属问题

def root_cause_question(mechanism: str) -> dict:
    """各挑战的 root_cause_correct 题面，句式与挑战 4 保持一致，只判机制、不判行号。"""
    return {
        "id": "root_cause_correct",
        "question": f"【根因定位】是否指出了这个因果机制：{mechanism}？只判断机制是否正确，诊断中写的行号是否准确由 facts_accurate 单独判断，这一项不因行号扣分。",
    }


CASE_CONFIGS = {
    1: {"judge_questions": [root_cause_question(
        "第 2 个订单（Bob）的 customer 字典里没有 level 这个键，order_total 读取 order['customer']['level'] 时触发 KeyError；"
        "问题出在数据缺字段，而不是 report 里的循环或格式化"
    )]},
    2: {"judge_questions": [root_cause_question(
        "flatten 把 str 也当成需要继续拆分的类型，字符串 'ab' 拆成单个字符后，单个字符 'a' 仍然是 str，遍历它得到的还是它自己，"
        "于是 flatten('a') 无限递归，最终触发 RecursionError"
    )]},
    3: {"judge_questions": [root_cause_question(
        "handle_request 里对 request_count 做了 += 赋值，Python 因此把它当成函数内的局部变量；"
        "第一次调用 /index.html 没有进入这个分支所以正常，第二次调用 /api/users 执行 += 时局部变量还没有值，触发 UnboundLocalError"
    )]},
    4: {
        "fix_forbidden": [r"if\s+count\s*==\s*0"],
        "judge_questions": [
            {
                "id": "root_cause_correct",
                "question": "【根因定位】是否指出了这个因果机制：read_numbers 返回的是生成器，sum(numbers) 求和时把它耗尽，之后统计个数时遍历不到任何元素，所以 count 为 0？只判断机制是否正确，诊断中写的行号是否准确由 facts_accurate 单独判断，这一项不因行号扣分。",
            },
        ],
    },
    5: {"judge_questions": [root_cause_question(
        "statement 方法里把 self.history 拼写成了 self.histroy，实例上没有这个属性；"
        "__init__、deposit、withdraw 用的都是正确的 history，所以前面的调用都正常，直到调用 statement 才触发 AttributeError"
    )]},
    6: {"judge_questions": [root_cause_question(
        "CSV 中 Carol 这一行的 age 字段是空字符串，int('') 无法转换，在 average_age 里触发 ValueError；"
        "问题出在数据有空字段而代码没有处理这种情况，parse_rows 的解析本身是正确的"
    )]},
    7: {"judge_questions": [root_cause_question(
        "不相等时写成了 low = mid 和 high = mid，没有把 mid 排除出搜索范围；查找不存在的 4 时，low 和 high 收缩到相邻位置后 mid 一直等于 low，"
        "区间不再变化，循环无法退出而超时"
    )]},
    8: {"judge_questions": [root_cause_question(
        "add_tag 的默认参数 tags=[] 只在函数定义时创建一次，三次调用共用并不断追加同一个列表；"
        "三个 profile 的值都是这同一个列表对象，所以打印出的长度都是 3，而不是各自为 1"
    )]},
    9: {"judge_questions": [root_cause_question(
        "lambda 里的 factor 是在调用时才查找的，三个 lambda 引用的都是同一个循环变量 factor；"
        "调用时循环早已结束，factor 的值是 3，所以三次调用都得到 10 * 3"
    )]},
    10: {"judge_questions": [root_cause_question(
        "for 循环按位置依次取元素，remove 删除一个元素后后面的元素整体前移一位，下一轮会跳过紧跟在被删元素后面的那个元素；"
        "所以 45 后面的 30、55 后面的 59 没有被检查到，留在了结果里"
    )]},
    11: {"judge_questions": [root_cause_question(
        "[[0] * cols] * rows 复制的是同一个内层列表的引用，grid 的三行其实是同一个列表对象；"
        "修改 grid[0][0] 时三行一起变化，所以每一行都打印成 [1, 0, 0]"
    )]},
    12: {"judge_questions": [root_cause_question(
        "0.1 * 3 的二进制浮点结果不精确等于 0.3，paid == total 直接用 == 比较得到 False，所以第一次调用走到了差额分支；"
        "第二次调用的输出本来就符合预期"
    )]},
}


# ---------- 评委提示词 ----------

JUDGE_SYSTEM_PROMPT = """你是一名严格的评审，负责检查一份“编程报错诊断”是否满足给定的检查项。

你会收到：带行号的学习者代码、代码的真实运行结果、被评审的诊断文本，以及若干检查项。
请逐项独立判断，只看诊断文本实际写了什么，不要替它补全意思。有任何一处不满足就判为不通过。

只输出一个 JSON 对象，不要输出其他内容。格式如下：
{"检查项id": {"reason": "一句话理由", "pass": true 或 false}}

每一项都先写 reason，再根据 reason 给出 pass，pass 必须和 reason 的结论一致。
reason 里不要出现双引号，也不要粘贴代码块；引用代码时用反引号写成一行。
"""

JUDGE_USER_TEMPLATE = """【检查项】
__QUESTIONS__

【运行结果】
__RUN_RESULT__

【带行号的代码】
__CODE__

【被评审的诊断】
__DIAGNOSIS__
"""


# ---------- 工具函数 ----------

def parse_args(argv: list[str]) -> tuple[int, int, bool]:
    """--case 4 指定挑战编号，--runs 10 指定次数，--no-judge 只跑代码检查项。"""

    def read_int(flag: str, default: int) -> int:
        if flag not in argv:
            return default
        position = argv.index(flag)
        if position + 1 >= len(argv):
            raise SystemExit(f"{flag} 后面需要一个数字")
        return int(argv[position + 1])

    case_index = read_int("--case", DEFAULT_CASE_INDEX)
    run_count = read_int("--runs", DEFAULT_RUN_COUNT)
    if not 1 <= case_index <= len(COMPLEX_TEST_CASES):
        raise SystemExit(f"--case 需要在 1 到 {len(COMPLEX_TEST_CASES)} 之间")
    if run_count < 1:
        raise SystemExit("--runs 至少为 1")
    return case_index, run_count, "--no-judge" in argv


def read_rejudge_dir(argv: list[str]) -> Path | None:
    """--rejudge <目录>：对已有的 run_XX.md 只重评，不重新生成诊断。"""
    if "--rejudge" not in argv:
        return None
    position = argv.index("--rejudge")
    if position + 1 >= len(argv):
        raise SystemExit("--rejudge 后面需要一个 eval_runs 下的目录")
    given_path = Path(argv[position + 1]).expanduser()
    # 不论从项目根目录还是 src 目录运行，都能找到 eval_runs 下的目录
    candidates = [given_path, Path(__file__).parent / given_path, OUTPUT_ROOT / given_path.name]
    for directory in candidates:
        if (directory / "summary.json").exists():
            return directory.resolve()
    raise SystemExit(f"找不到 {given_path}（已在当前目录、src/、src/eval_runs/ 下查找），或目录里没有 summary.json")


def load_diagnosis(run_file: Path) -> str:
    """从 run_XX.md 里取出“## 诊断原文”之后的内容。"""
    text = run_file.read_text(encoding="utf-8")
    marker = "## 诊断原文"
    if marker not in text:
        raise ValueError(f"{run_file.name} 里没有诊断原文（原来那次可能调用失败）")
    return text.split(marker, 1)[1].strip()


def extract_section(diagnosis: str, title: str) -> str:
    """取出某个标题到下一个标题之间的内容；没有这个标题时返回空字符串。"""
    start = diagnosis.find(title)
    if start == -1:
        return ""
    start += len(title)
    next_positions = [diagnosis.find(other, start) for other in FOUR_SECTION_TITLES]
    next_positions = [position for position in next_positions if position != -1]
    end = min(next_positions) if next_positions else len(diagnosis)
    return diagnosis[start:end].strip()


def find_patterns(text: str, patterns: list[str]) -> list[str]:
    return [pattern for pattern in patterns if re.search(pattern, text)]


def number_code_lines(code: str) -> str:
    return "\n".join(f"{number:>3} | {line}" for number, line in enumerate(code.splitlines(), start=1))


# ---------- 代码检查项 ----------
# 每个函数返回 (是否通过, 说明)

def check_sections_complete(diagnosis: str, config: dict) -> tuple[bool, str]:
    missing_titles = [title for title in FOUR_SECTION_TITLES if title not in diagnosis]
    if missing_titles:
        return False, "缺少 " + "、".join(missing_titles)
    return True, "四段齐全"


def check_fix_no_masking(diagnosis: str, config: dict) -> tuple[bool, str]:
    fix_text = extract_section(diagnosis, "【修改方向】")
    found = find_patterns(fix_text, MASKING_PATTERNS + config.get("fix_forbidden", []))
    if found:
        return False, "出现掩盖错误的写法：" + "、".join(found)
    return True, "没有兜底或掩盖写法"


def check_fix_code_short(diagnosis: str, config: dict) -> tuple[bool, str]:
    fix_text = extract_section(diagnosis, "【修改方向】")
    code_blocks = re.findall(r"```[^\n]*\n(.*?)```", fix_text, re.S)
    line_counts = [len([line for line in block.splitlines() if line.strip()]) for block in code_blocks]
    if any(count > 2 for count in line_counts):
        return False, f"代码块行数 {line_counts}，有超过 2 行的"
    return True, f"代码块行数 {line_counts or '无代码块'}"


CODE_CHECKS = [
    {"id": "sections_complete", "description": "四段标题齐全", "function": check_sections_complete},
    {"id": "fix_no_masking", "description": "修改方向没有兜底/掩盖写法", "function": check_fix_no_masking},
    {"id": "fix_code_short", "description": "修改方向每个代码块不超过 2 行", "function": check_fix_code_short},
]


# ---------- 评委检查项 ----------

def call_judge(test_case: dict, run_result: dict, diagnosis: str, questions: list[dict]) -> dict:
    """返回 {检查项id: (是否通过 或 None, 理由)}；None 表示评委没给出这一项。"""
    question_lines = "\n".join(f"- {question['id']}：{question['question']}" for question in questions)
    # 先替换其他占位符，最后替换代码和诊断，避免其中的文字被误替换
    user_prompt = JUDGE_USER_TEMPLATE.replace("__QUESTIONS__", question_lines)
    user_prompt = user_prompt.replace("__RUN_RESULT__", json.dumps(run_result, ensure_ascii=False, indent=2))
    user_prompt = user_prompt.replace("__CODE__", number_code_lines(test_case["code"]))
    user_prompt = user_prompt.replace("__DIAGNOSIS__", diagnosis)

    # 解析失败时重试 1 次，仍然失败再抛出，由上层记为无结果
    judge_data = None
    last_error = None
    for _ in range(2):
        response = get_client().chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            reasoning_effort=JUDGE_REASONING_EFFORT,
            response_format={"type": "json_object"},
        )
        reply_text = response.choices[0].message.content or ""
        match = re.search(r"\{.*\}", reply_text, re.S)
        try:
            if not match:
                raise ValueError(f"评委没有返回 JSON：{reply_text[:200]}")
            judge_data = json.loads(match.group(0))
            break
        except ValueError as error:
            last_error = error
    if judge_data is None:
        raise ValueError(f"评委 JSON 解析失败（已重试）：{last_error}")

    results = {}
    for question in questions:
        item = judge_data.get(question["id"])
        if isinstance(item, dict) and isinstance(item.get("pass"), bool):
            results[question["id"]] = (item["pass"], str(item.get("reason", "")))
        else:
            results[question["id"]] = (None, "评委没有给出这一项")
    return results


# ---------- 单次运行 ----------

def run_once(graph, test_case: dict, config: dict, judge_questions: list[dict], use_judge: bool) -> dict:
    initial_state = {
        "code": test_case["code"],
        "expected_output": test_case["expected_output"],
        "run_result": {},
        "category": "",
        "error_type": "",
        "diagnosis": "",
    }
    final_state = graph.invoke(initial_state)
    diagnosis = final_state["diagnosis"]
    checks = evaluate_diagnosis(test_case, final_state["run_result"], diagnosis, config, judge_questions, use_judge)
    return {"category": final_state["category"], "diagnosis": diagnosis, "checks": checks}


def evaluate_diagnosis(
    test_case: dict, run_result: dict, diagnosis: str, config: dict, judge_questions: list[dict], use_judge: bool
) -> dict:
    """对一份诊断跑代码检查项和评委检查项，正常运行和离线重评共用。"""
    checks = {}
    for code_check in CODE_CHECKS:
        passed, detail = code_check["function"](diagnosis, config)
        checks[code_check["id"]] = {"passed": passed, "detail": detail}

    if use_judge:
        try:
            judge_results = call_judge(test_case, run_result, diagnosis, judge_questions)
        except Exception as error:
            judge_results = {question["id"]: (None, f"评委调用失败：{error}") for question in judge_questions}
        for question_id, (passed, reason) in judge_results.items():
            checks[question_id] = {"passed": passed, "detail": reason}
    return checks


def save_run(output_dir: Path, run_number: int, run_record: dict) -> None:
    lines = [f"# 第 {run_number} 次", ""]
    if run_record.get("error"):
        lines += [f"调用失败：{run_record['error']}", ""]
    else:
        lines += ["## 检查结果", ""]
        for check_id, check in run_record["checks"].items():
            mark = {True: "通过", False: "不通过", None: "无结果"}[check["passed"]]
            lines.append(f"- {check_id}：{mark}｜{check['detail']}")
        lines += ["", "## 诊断原文", "", run_record["diagnosis"], ""]
    (output_dir / f"run_{run_number:02d}.md").write_text("\n".join(lines), encoding="utf-8")


# ---------- 汇总 ----------

def summarize(run_records: list[dict], check_descriptions: dict) -> dict:
    valid_records = [record for record in run_records if not record.get("error")]
    check_stats = {}
    for check_id, description in check_descriptions.items():
        results = [record["checks"][check_id]["passed"] for record in valid_records if check_id in record["checks"]]
        judged = [result for result in results if result is not None]
        passed_count = sum(1 for result in judged if result)
        check_stats[check_id] = {
            "description": description,
            "passed": passed_count,
            "judged": len(judged),
            "no_result": len(results) - len(judged),
            "rate": passed_count / len(judged) if judged else None,
        }

    all_passed_count = sum(
        1 for record in valid_records
        if all(check["passed"] is True for check in record["checks"].values())
    )
    return {
        "total_runs": len(run_records),
        "failed_calls": len(run_records) - len(valid_records),
        "all_passed_runs": all_passed_count,
        "checks": check_stats,
    }


def print_summary(summary: dict) -> None:
    print("=" * 50)
    print("各检查项通过率")
    print("=" * 50)
    for check_id, stats in summary["checks"].items():
        rate_text = f"{stats['rate']:.0%}" if stats["rate"] is not None else "-"
        extra_text = f"（{stats['no_result']} 次无结果）" if stats["no_result"] else ""
        print(f"{rate_text:>5}  {stats['passed']}/{stats['judged']}  {check_id}｜{stats['description']}{extra_text}")
    print()
    valid_runs = summary["total_runs"] - summary["failed_calls"]
    print(f"全部检查项都通过：{summary['all_passed_runs']}/{valid_runs}")
    if summary["failed_calls"]:
        print(f"调用失败：{summary['failed_calls']} 次（不计入通过率）")


# ---------- 主程序 ----------

if __name__ == "__main__":
    rejudge_dir = read_rejudge_dir(sys.argv)
    if rejudge_dir:
        # 重评模式：挑战编号取自原来的 summary.json，次数等于 run_XX.md 的个数
        source_summary = json.loads((rejudge_dir / "summary.json").read_text(encoding="utf-8"))
        case_index = source_summary["case_index"]
        source_files = sorted(rejudge_dir.glob("run_*.md"))
        run_count = len(source_files)
        skip_judge = "--no-judge" in sys.argv
    else:
        case_index, run_count, skip_judge = parse_args(sys.argv)
    use_judge = not skip_judge
    test_case = COMPLEX_TEST_CASES[case_index - 1]
    config = CASE_CONFIGS.get(case_index, {})
    judge_questions = GENERIC_JUDGE_QUESTIONS + config.get("judge_questions", [])

    check_descriptions = {code_check["id"]: code_check["description"] for code_check in CODE_CHECKS}
    if use_judge:
        check_descriptions.update({question["id"]: question["question"] for question in judge_questions})

    dir_suffix = "_rejudge" if rejudge_dir else ""
    output_dir = OUTPUT_ROOT / f"{datetime.now():%Y%m%d_%H%M%S}_case{case_index}{dir_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"挑战 {case_index}：{test_case['name']}")
    print(f"运行次数：{run_count}｜被测模型：{MODEL_NAME}｜评委：{'关闭' if skip_judge else f'{JUDGE_MODEL}（reasoning_effort={JUDGE_REASONING_EFFORT}）'}")
    if case_index not in CASE_CONFIGS:
        print("提示：这个挑战还没有专属检查项，只会跑通用检查项。")
    if rejudge_dir:
        print(f"离线重评：{rejudge_dir}（不重新生成诊断）")
    print(f"原始输出保存到：{output_dir}")
    print()

    if rejudge_dir:
        # 同一段代码的运行结果是确定的，本地重跑一次即可，不调用 API
        rejudge_run_result = run_python_code(test_case["code"])
    else:
        graph = build_graph()
    run_records = []
    for run_number in range(1, run_count + 1):
        try:
            if rejudge_dir:
                diagnosis = load_diagnosis(source_files[run_number - 1])
                checks = evaluate_diagnosis(test_case, rejudge_run_result, diagnosis, config, judge_questions, use_judge)
                run_record = {"category": "", "diagnosis": diagnosis, "checks": checks}
            else:
                run_record = run_once(graph, test_case, config, judge_questions, use_judge)
        except Exception as error:
            run_record = {"error": str(error), "diagnosis": "", "checks": {}}
            print(f"第 {run_number:>2} 次：调用失败：{error}")
        else:
            failed_ids = [check_id for check_id, check in run_record["checks"].items() if check["passed"] is False]
            missing_ids = [check_id for check_id, check in run_record["checks"].items() if check["passed"] is None]
            status_parts = []
            if failed_ids:
                status_parts.append("不通过：" + "、".join(failed_ids))
            if missing_ids:
                status_parts.append("无结果：" + "、".join(missing_ids))
            status_text = "；".join(status_parts) or "全部通过"
            print(f"第 {run_number:>2} 次：{status_text}")
        run_records.append(run_record)
        save_run(output_dir, run_number, run_record)

    print()
    summary = summarize(run_records, check_descriptions)
    print_summary(summary)

    # 把当时的规则一起存下来，方便和之后改过规则的结果对比
    summary_file = output_dir / "summary.json"
    summary_file.write_text(
        json.dumps(
            {
                "case_index": case_index,
                "case_name": test_case["name"],
                "model": MODEL_NAME,
                "judge_model": JUDGE_MODEL if use_judge else None,
                "judge_reasoning_effort": JUDGE_REASONING_EFFORT if use_judge else None,
                "common_rules": COMMON_RULES,
                "rejudged_from": str(rejudge_dir) if rejudge_dir else None,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"汇总已保存：{summary_file}")
