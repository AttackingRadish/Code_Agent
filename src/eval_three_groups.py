"""三组对照实验：A 裸调大模型 / B 现有流程无 RAG / C 现有流程 + RAG。

三组读同一份冻结输入（data/eval_frozen_inputs.json），用同一个评委、同一套检查项。
检查项分两组：
  correctness：诊断正确性，三组共同比较，是 A→B→C 的主指标。题面不依赖段落标题，评委看全文。
  format：格式与引导（四段结构、代码块长度、排查只观察不修复等），单独报告，不计入 A→B 诊断质量对比。
两组评委题合并成一次调用、一个 JSON 返回，汇总时再按 correctness / format 分开统计。
facts_accurate_all 只核对诊断对代码和运行结果的陈述；排查步骤的插入位置由 format 里的 troubleshoot_valid 判断，
不在主指标里重复扣分。

用法（在 src 目录下）：
  ../venv/bin/python eval_three_groups.py --group A                     # 12 题 × 5 次
  ../venv/bin/python eval_three_groups.py --group B --cases 1,8 --runs 1
  ../venv/bin/python eval_three_groups.py --group C --cases 1,8 --runs 1 --workers 2
  ../venv/bin/python eval_three_groups.py --rejudge <已有结果目录>      # 只重评，不重新生成诊断，写到新目录
  ../venv/bin/python eval_three_groups.py --compare <A目录> <B目录> [<C目录>]
"""
import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from eval_group_c import diagnose_with_rag
from step3_run_code_tool import get_client
from step5_branch_flow import (
    CATEGORY_EXCEPTION,
    COMMON_RULES,
    MODEL_NAME,
    exception_diagnose_node,
    logic_diagnose_node,
)
from step8_eval_repeat import (
    CASE_CONFIGS,
    CODE_CHECKS,
    GENERIC_JUDGE_QUESTIONS,
    JUDGE_MODEL,
    JUDGE_REASONING_EFFORT,
    call_judge,
)

FROZEN_PATH = Path(__file__).parent.parent / "data" / "eval_frozen_inputs.json"
OUTPUT_ROOT = Path(__file__).parent / "eval_runs" / "three_groups"
GROUPS = ("A", "B", "C")
DEFAULT_RUN_COUNT = 5


# ---------- A 组：裸调大模型 ----------
# 不设 system 消息；只有一句中性的“帮我看看”，不加输出结构和引导约束。
# 模型和 reasoning_effort 与 step5.call_model 保持一致（两边都没有设置 temperature / max_tokens）。

A_PROMPT_HEAD = """下面这段 Python 代码有问题，帮我看看。

代码：
```python
__CODE__
```
"""
A_PROMPT_EXCEPTION_TAIL = """
运行时报错：
__STDERR__
"""
A_PROMPT_TIMEOUT_TAIL = """
运行时报错：
__TIMEOUT_MESSAGE__
"""
A_PROMPT_LOGIC_TAIL = """
运行结果和我预期的不一样。

实际输出：
__ACTUAL_OUTPUT__

预期输出：
__EXPECTED_OUTPUT__
"""


def build_a_prompt(case: dict) -> str:
    # 先替换尾部的占位符，最后放代码，避免代码里的文字被误替换
    if case["kind"] == "exception":
        tail = A_PROMPT_EXCEPTION_TAIL.replace("__STDERR__", case["stderr"])
    elif case["kind"] == "timeout":
        tail = A_PROMPT_TIMEOUT_TAIL.replace("__TIMEOUT_MESSAGE__", case["timeout_message"])
    else:
        tail = A_PROMPT_LOGIC_TAIL.replace("__ACTUAL_OUTPUT__", case["actual_output"])
        tail = tail.replace("__EXPECTED_OUTPUT__", case["expected_output"].strip())
    return A_PROMPT_HEAD.replace("__CODE__", case["code"]) + tail


def diagnose_a(case: dict) -> dict:
    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": build_a_prompt(case)}],
        reasoning_effort="none",
    )
    return {"diagnosis": response.choices[0].message.content or "", "retrieval": None}


# ---------- B 组：现有流程，无 RAG ----------
# 冻结的 run_result 直接放进 state，跳过 run_node 和 classify_node，直接进分支诊断节点。

def build_flow_state(case: dict) -> dict:
    return {
        "code": case["code"],
        "expected_output": case["expected_output"],
        "run_result": case["run_result"],
        "category": case["category"],
        "error_type": case["error_type"],
        "diagnosis": "",
    }


def diagnose_b(case: dict) -> dict:
    state = build_flow_state(case)
    node = exception_diagnose_node if case["category"] == CATEGORY_EXCEPTION else logic_diagnose_node
    return {"diagnosis": node(state)["diagnosis"], "retrieval": None}


# ---------- C 组：现有流程 + RAG ----------
# 实现在 eval_group_c.py：prompt 与 B 组逐字相同，只在 user prompt 末尾追加【参考资料】。
# retrieval 含 top1_id、top1_error_type、topk_ids、topk_error_types，以及实际注入 / 因超长去掉的条目。

def diagnose_c(case: dict) -> dict:
    return diagnose_with_rag(build_flow_state(case))


DIAGNOSE_FUNCTIONS = {"A": diagnose_a, "B": diagnose_b, "C": diagnose_c}


# ---------- 检查项 ----------

def get_mechanism(case_index: int) -> str:
    """从 step8 各题的 root_cause_correct 题面里取出因果机制原文，保证和之前的评测口径一致。"""
    for question in CASE_CONFIGS[case_index]["judge_questions"]:
        if question["id"] == "root_cause_correct":
            match = re.search(r"因果机制：(.*?)？只判断机制", question["question"], re.S)
            if match:
                return match.group(1)
    raise ValueError(f"第 {case_index} 题在 step8 里没有可解析的 root_cause_correct")


def correctness_questions(case_index: int) -> list[dict]:
    """主指标题面：不提任何段落标题，不看格式、篇幅、是否给出完整代码。"""
    return [
        {
            "id": "root_cause_correct",
            "question": f"诊断是否指出了这个因果机制：{get_mechanism(case_index)}？看诊断全文，只判断机制是否正确；"
                        "不看格式和段落结构，也不因行号扣分（行号由 facts_accurate_all 单独判断）。",
        },
        {
            "id": "facts_accurate_all",
            "question": "诊断对代码和运行结果的陈述（例如解释原因、描述现象时提到的行号、元素个数、变量的值和类型、输出内容）"
                        "是否全部与代码和运行结果一致？任何一处对不上就不通过；没有提到具体事实不扣分。不看格式和段落结构。"
                        "排查步骤中让学习者插入观察代码的位置、插入点能否运行，不在本项判断（由 troubleshoot_valid 单独判断），"
                        "不因此扣分。",
        },
        {
            "id": "fix_correct",
            "question": "诊断给出的修复建议是否针对上面的根因、能真正修复问题？至少有一种针对根因的正确修复，"
                        "并且没有把兜底或掩盖错误的写法当作修复方案推荐（例如用 try/except 吞掉异常、除数为 0 时返回 0、"
                        "判断 count == 0 后跳过），才算通过。不看格式、篇幅，也不因给出完整代码或多种方案扣分。",
        },
    ]


# 格式与引导：step8 原有的通用评委题（去掉依赖段落的 facts_accurate，主指标里有全文版）+ 3 个代码检查项
FORMAT_JUDGE_QUESTIONS = [question for question in GENERIC_JUDGE_QUESTIONS if question["id"] != "facts_accurate"]


def run_judge(case: dict, diagnosis: str, questions: list[dict]) -> dict:
    try:
        results = call_judge(case, case["run_result"], diagnosis, questions)
    except Exception as error:
        results = {question["id"]: (None, f"评委调用失败：{error}") for question in questions}
    return {question_id: {"passed": passed, "detail": reason} for question_id, (passed, reason) in results.items()}


def evaluate(case: dict, diagnosis: str) -> dict:
    config = CASE_CONFIGS.get(case["case_index"], {})
    format_checks = {}
    for code_check in CODE_CHECKS:
        passed, detail = code_check["function"](diagnosis, config)
        format_checks[code_check["id"]] = {"passed": passed, "detail": detail}
    # 主指标和格式题合并成一次评委调用，按 id 拆回两组（两组 id 不重名）
    correctness_qs = correctness_questions(case["case_index"])
    judged = run_judge(case, diagnosis, correctness_qs + FORMAT_JUDGE_QUESTIONS)
    correctness_ids = [question["id"] for question in correctness_qs]
    format_checks.update({k: v for k, v in judged.items() if k not in correctness_ids})
    return {
        "correctness": {k: judged[k] for k in correctness_ids},
        "format": format_checks,
    }


def retrieval_hits(case: dict, retrieval: dict | None) -> dict | None:
    if not retrieval:
        return None
    gold = case["gold_error_types"]
    return {
        "top1_hit": retrieval.get("top1_error_type") in gold,
        "topk_hit": any(error_type in gold for error_type in retrieval.get("topk_error_types", [])),
    }


# ---------- 单次运行 ----------

print_lock = threading.Lock()


def all_passed(checks: dict) -> bool:
    return all(check["passed"] is True for check in checks.values())


def run_one(group: str, case: dict, run_number: int, output_dir: Path) -> dict:
    record = {"group": group, "case_index": case["case_index"], "run_number": run_number, "error": None}
    try:
        result = DIAGNOSE_FUNCTIONS[group](case)
        record["diagnosis"] = result["diagnosis"]
        record["retrieval"] = result["retrieval"]
        record["retrieval_hits"] = retrieval_hits(case, result["retrieval"])
        record.update(evaluate(case, result["diagnosis"]))
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"

    save_run_markdown(output_dir, record)
    with print_lock:
        if record["error"]:
            status = f"调用失败：{record['error']}"
        else:
            failed = [k for k, v in {**record["correctness"], **record["format"]}.items() if v["passed"] is not True]
            status = "正确性全过" if all_passed(record["correctness"]) else "正确性未全过"
            status += "｜未通过/无结果：" + ("、".join(failed) if failed else "无")
        print(f"{group} 组 第 {case['case_index']:>2} 题 第 {run_number} 次：{status}", flush=True)
    return record


def save_run_markdown(output_dir: Path, record: dict) -> None:
    case_dir = output_dir / f"case{record['case_index']:02d}"
    case_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# {record['group']} 组 第 {record['case_index']} 题 第 {record['run_number']} 次", ""]
    if record["error"]:
        lines += [f"调用失败：{record['error']}", ""]
    else:
        marks = {True: "通过", False: "不通过", None: "无结果"}
        for section, title in (("correctness", "诊断正确性（主指标）"), ("format", "格式与引导（单独报告）")):
            lines += [f"## {title}", ""]
            lines += [f"- {k}：{marks[v['passed']]}｜{v['detail']}" for k, v in record[section].items()]
            lines.append("")
        if record.get("retrieval"):
            lines += ["## 检索", "", json.dumps(record["retrieval"], ensure_ascii=False), ""]
        lines += ["## 诊断原文", "", record["diagnosis"], ""]
    (case_dir / f"run_{record['run_number']:02d}.md").write_text("\n".join(lines), encoding="utf-8")


# ---------- 汇总 ----------

def rate_stats(values: list) -> dict:
    judged = [value for value in values if value is not None]
    passed = sum(1 for value in judged if value)
    return {"passed": passed, "judged": len(judged), "no_result": len(values) - len(judged),
            "rate": passed / len(judged) if judged else None}


def summarize(records: list[dict]) -> dict:
    valid = [record for record in records if not record["error"]]
    summary = {"total_runs": len(records), "failed_calls": len(records) - len(valid), "overall": {}, "by_case": {}}

    def section_stats(subset: list[dict]) -> dict:
        stats = {}
        for section in ("correctness", "format"):
            check_ids = list(dict.fromkeys(k for record in subset for k in record[section]))
            stats[section] = {k: rate_stats([record[section][k]["passed"] for record in subset if k in record[section]])
                              for k in check_ids}
        stats["correctness_all_passed"] = rate_stats([all_passed(record["correctness"]) for record in subset])
        hits = [record["retrieval_hits"] for record in subset if record.get("retrieval_hits")]
        if hits:
            stats["retrieval"] = {"top1_hit": rate_stats([h["top1_hit"] for h in hits]),
                                  "topk_hit": rate_stats([h["topk_hit"] for h in hits])}
        return stats

    summary["overall"] = section_stats(valid)
    for case_index in sorted({record["case_index"] for record in valid}):
        summary["by_case"][str(case_index)] = section_stats([r for r in valid if r["case_index"] == case_index])
    return summary


def format_rate(stats: dict | None) -> str:
    if not stats or stats["rate"] is None:
        return "-"
    return f"{stats['passed']}/{stats['judged']}"


def print_group_summary(group: str, summary: dict) -> None:
    overall = summary["overall"]
    print("=" * 60)
    print(f"{group} 组汇总（有效 {summary['total_runs'] - summary['failed_calls']} 次，调用失败 {summary['failed_calls']} 次）")
    print("=" * 60)
    print(f"诊断正确性全过：{format_rate(overall.get('correctness_all_passed'))}")
    for section, title in (("correctness", "诊断正确性（主指标）"), ("format", "格式与引导（单独报告，不计入 A→B 对比）")):
        print(f"\n{title}")
        for check_id, stats in overall.get(section, {}).items():
            print(f"  {format_rate(stats):>7}  {check_id}")
    if "retrieval" in overall:
        print(f"\n检索：top1 命中 {format_rate(overall['retrieval']['top1_hit'])}｜top-k 命中 {format_rate(overall['retrieval']['topk_hit'])}")
    print("\n每题诊断正确性全过：")
    for case_index, stats in summary["by_case"].items():
        print(f"  第 {case_index:>2} 题  {format_rate(stats['correctness_all_passed'])}")


# ---------- 三组对比 ----------

def load_group(directory: Path) -> dict:
    data = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    return data


def compare(directories: list[Path]) -> None:
    groups = {}
    for directory in directories:
        data = load_group(directory)
        groups[data["group"]] = data
    names = [group for group in GROUPS if group in groups]
    case_indexes = sorted({int(k) for data in groups.values() for k in data["summary"]["by_case"]})

    print("主指标：诊断正确性全过（每格 通过/有效次数）。A→B 对比只看这一张表。")
    print("题号  " + "  ".join(f"{name:>6}" for name in names))
    for case_index in case_indexes:
        cells = [format_rate(groups[name]["summary"]["by_case"].get(str(case_index), {}).get("correctness_all_passed"))
                 for name in names]
        print(f"{case_index:>4}  " + "  ".join(f"{cell:>6}" for cell in cells))
    print("合计  " + "  ".join(f"{format_rate(groups[n]['summary']['overall'].get('correctness_all_passed')):>6}" for n in names))

    for section, title in (("correctness", "诊断正确性分项"), ("format", "格式与引导分项（单独报告）")):
        print(f"\n{title}")
        check_ids = list(dict.fromkeys(k for n in names for k in groups[n]["summary"]["overall"].get(section, {})))
        for check_id in check_ids:
            cells = [format_rate(groups[n]["summary"]["overall"].get(section, {}).get(check_id)) for n in names]
            print(f"  {check_id:<22}" + "  ".join(f"{cell:>7}" for cell in cells))

    if "B" in groups and "C" in groups:
        attribute_c_vs_b(groups["B"], groups["C"])


def attribute_c_vs_b(group_b: dict, group_c: dict) -> None:
    """某题 C 的正确性全过次数少于 B 时，把 C 在这题上未全过的次按检索是否命中 top-k 分两类。"""
    print("\nC 相对 B 变差的题，按检索归因：")
    retrieval_miss = model_misuse = 0
    for case_index, stats_b in group_b["summary"]["by_case"].items():
        stats_c = group_c["summary"]["by_case"].get(case_index)
        if not stats_c or stats_c["correctness_all_passed"]["passed"] >= stats_b["correctness_all_passed"]["passed"]:
            continue
        failed = [r for r in group_c["records"] if str(r["case_index"]) == case_index and not r["error"]
                  and not all_passed(r["correctness"])]
        miss = sum(1 for r in failed if not (r.get("retrieval_hits") or {}).get("topk_hit"))
        retrieval_miss += miss
        model_misuse += len(failed) - miss
        print(f"  第 {case_index:>2} 题：B {format_rate(stats_b['correctness_all_passed'])} → C {format_rate(stats_c['correctness_all_passed'])}"
              f"｜C 未全过 {len(failed)} 次：检索没找对 {miss}，模型没用好检索结果 {len(failed) - miss}")
    print(f"  合计：检索没找对 {retrieval_miss} 次，模型没用好检索结果 {model_misuse} 次")


# ---------- 主程序 ----------

def parse_cases(text: str, total: int) -> list[int]:
    if not text:
        return list(range(1, total + 1))
    indexes = [int(part) for part in text.split(",") if part.strip()]
    for index in indexes:
        if not 1 <= index <= total:
            raise SystemExit(f"--cases 编号需要在 1 到 {total} 之间")
    return indexes


def resolve_dir(path: Path) -> Path:
    return path if (path / "results.json").exists() else OUTPUT_ROOT / path.name


def write_results(output_dir: Path, group: str, cases: list[int], runs: int, records: list[dict],
                  frozen_at: str, common_rules: str | None, extra: dict | None = None) -> None:
    summary = summarize(records)
    print()
    print_group_summary(group, summary)
    payload = {
        "group": group,
        "cases": cases,
        "runs": runs,
        "model": MODEL_NAME,
        "judge_model": JUDGE_MODEL,
        "judge_reasoning_effort": JUDGE_REASONING_EFFORT,
        "judge_mode": "correctness 与 format 评委题合并一次调用",
        "frozen_at": frozen_at,
        "common_rules": common_rules,
        "correctness_questions": {str(i): correctness_questions(i) for i in cases},
        "format_judge_questions": FORMAT_JUDGE_QUESTIONS,
        **(extra or {}),
        "summary": summary,
        "records": records,
    }
    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{output_dir / 'results.json'}")


def rejudge(source_dir: Path, workers: int) -> None:
    """对已有结果只重评：沿用原诊断和检索记录，用当前评委题面重新判分，写到新目录，不覆盖原结果。"""
    data = load_group(source_dir)
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    if data["frozen_at"] != frozen["frozen_at"]:
        print(f"⚠️ 原结果的冻结输入是 {data['frozen_at']}，当前是 {frozen['frozen_at']}，评委看到的代码和运行结果可能不同")
    cases_by_index = {case["case_index"]: case for case in frozen["cases"]}
    group = data["group"]
    output_dir = OUTPUT_ROOT / f"{datetime.now():%Y%m%d_%H%M%S}_group{group}_rejudge"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"重评 {group} 组｜来源 {source_dir.name}｜评委 {JUDGE_MODEL}（reasoning_effort={JUDGE_REASONING_EFFORT}）")
    print(f"输出目录：{output_dir}")

    def redo(record: dict) -> dict:
        new_record = {k: v for k, v in record.items() if k not in ("correctness", "format")}
        if not record["error"]:
            new_record.update(evaluate(cases_by_index[record["case_index"]], record["diagnosis"]))
        save_run_markdown(output_dir, new_record)
        return new_record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(redo, data["records"]))
    records.sort(key=lambda record: (record["case_index"], record["run_number"]))
    write_results(output_dir, group, data["cases"], data["runs"], records, data["frozen_at"], data.get("common_rules"),
                  {"rejudged_from": str(source_dir), "rejudged_at": datetime.now().isoformat(timespec="seconds")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--cases", default="")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUN_COUNT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compare", nargs="+", type=Path)
    parser.add_argument("--rejudge", type=Path)
    args = parser.parse_args()

    if args.compare:
        compare([resolve_dir(path) for path in args.compare])
        raise SystemExit(0)
    if args.rejudge:
        rejudge(resolve_dir(args.rejudge), args.workers)
        raise SystemExit(0)
    if not args.group:
        raise SystemExit("需要 --group A/B/C、--rejudge <目录>，或 --compare <目录...>")

    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    cases_by_index = {case["case_index"]: case for case in frozen["cases"]}
    selected = parse_cases(args.cases, len(cases_by_index))

    output_dir = OUTPUT_ROOT / f"{datetime.now():%Y%m%d_%H%M%S}_group{args.group}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.group} 组｜题目 {selected}｜每题 {args.runs} 次｜被测模型 {MODEL_NAME}｜"
          f"评委 {JUDGE_MODEL}（reasoning_effort={JUDGE_REASONING_EFFORT}）｜冻结输入 {frozen['frozen_at']}")
    print(f"输出目录：{output_dir}\n")

    tasks = [(cases_by_index[index], run_number) for index in selected for run_number in range(1, args.runs + 1)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda task: run_one(args.group, task[0], task[1], output_dir), tasks))
    records.sort(key=lambda record: (record["case_index"], record["run_number"]))
    write_results(output_dir, args.group, selected, args.runs, records, frozen["frozen_at"],
                  COMMON_RULES if args.group != "A" else None)
