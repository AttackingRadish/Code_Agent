import json
from importlib.metadata import version

# 复用 step4 中已跑通的状态图和打印工具，不改动原文件
from step4_langgraph_flow import build_graph, preview_value


SECTION_TITLES = ["【报错类型】", "【根因定位】", "【排查思路】", "【修改方向】"]

TEST_CASES = [
    {
        "name": "索引错误（IndexError）",
        "code": (
            "def get_third(items):\n"
            "    return items[2]\n"
            "\n"
            "data = [1, 2]\n"
            "print(get_third(data))"
        ),
    },
    {
        "name": "语法错误（函数定义少了冒号）",
        "code": (
            "def check_score(score)\n"
            "    if score >= 60:\n"
            "        return \"及格\"\n"
            "    return \"不及格\"\n"
            "\n"
            "print(check_score(75))"
        ),
    },
    {
        "name": "类型错误（字符串和整数相加）",
        "code": (
            "count = \"1\"\n"
            "total = count + 1\n"
            "print(total)"
        ),
    },
    {
        "name": "逻辑错误（求平均值时除以了 len() - 1）",
        # 逻辑错误不会报错，把预期结果写进注释，模型才能判断输出不对
        "code": (
            "# 预期输出：90.0\n"
            "def get_average(numbers):\n"
            "    total = 0\n"
            "    for num in numbers:\n"
            "        total += num\n"
            "    return total / (len(numbers) - 1)\n"
            "\n"
            "scores = [80, 90, 100]\n"
            "print(get_average(scores))"
        ),
    },
    {
        "name": "死循环（超时 + 海量输出）",
        "code": (
            "while True:\n"
            "    print(1)"
        ),
    },
]


def run_case(graph, test_case: dict) -> dict:
    """跑一个用例，打印每个节点对 state 的更新，返回最终 state。"""
    initial_state = {"code": test_case["code"], "run_result": {}, "diagnosis": ""}
    current_state = dict(initial_state)

    for step_output in graph.stream(initial_state, stream_mode="updates"):
        for node_name, state_update in step_output.items():
            current_state.update(state_update)
            print(f"---------- {node_name} 执行后 ----------")
            print(f"更新的字段：{list(state_update.keys())}")
            print(json.dumps(preview_value(state_update), ensure_ascii=False, indent=2))
            print()

    return current_state


def check_sections(diagnosis: str) -> str:
    """检查四段标题是否齐全。"""
    missing_titles = [title for title in SECTION_TITLES if title not in diagnosis]
    if not missing_titles:
        return "完整"
    return "缺少 " + "、".join(missing_titles)


if __name__ == "__main__":
    print(f"langgraph 版本：{version('langgraph')}")
    print()

    graph = build_graph()
    summary_rows = []

    for case_index, test_case in enumerate(TEST_CASES, start=1):
        print("#" * 50)
        print(f"用例 {case_index}：{test_case['name']}")
        print("#" * 50)
        print(test_case["code"])
        print()

        try:
            final_state = run_case(graph, test_case)
        except Exception as error:
            print(f"调用失败：{error}")
            print()
            summary_rows.append(
                {"index": case_index, "name": test_case["name"], "returncode": "-", "structure": f"调用失败：{error}"}
            )
            continue

        print("========== 最终诊断结果 ==========")
        print(final_state["diagnosis"])
        print()

        summary_rows.append(
            {
                "index": case_index,
                "name": test_case["name"],
                "returncode": final_state["run_result"].get("returncode", "-"),
                "structure": check_sections(final_state["diagnosis"]),
            }
        )

    print("=" * 50)
    print("汇总")
    print("=" * 50)
    for row in summary_rows:
        print(f"用例 {row['index']}｜{row['name']}｜returncode={row['returncode']}｜四段结构：{row['structure']}")
