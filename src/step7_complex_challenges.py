import sys
from importlib.metadata import version

# 复用 step5 的分类常量、运行节点和分类节点，以及 step6 带检查与重试的状态图
from step5_branch_flow import (
    CATEGORY_EXCEPTION,
    CATEGORY_LOGIC_ERROR,
    classify_node,
    run_node,
)
from step6_check_retry import build_graph, run_case


# ---------- 复杂挑战用例 ----------
# 每个用例都是多函数 / 多层数据 / 类的真实场景，报错位置和根因往往不在同一行

KEY_ERROR_CODE = '''orders = [
    {"id": 1, "customer": {"name": "Alice", "level": "vip"}, "items": [{"price": 30, "qty": 2}]},
    {"id": 2, "customer": {"name": "Bob"}, "items": [{"price": 15, "qty": 1}, {"price": 5, "qty": 4}]},
]

DISCOUNT = {"vip": 0.8, "normal": 1.0}


def order_total(order):
    subtotal = sum(item["price"] * item["qty"] for item in order["items"])
    level = order["customer"]["level"]
    return subtotal * DISCOUNT[level]


def report(orders):
    lines = []
    for order in orders:
        lines.append(f"{order['customer']['name']}: {order_total(order):.2f}")
    return "\\n".join(lines)


print(report(orders))'''

RECURSION_CODE = '''def flatten(nested):
    result = []
    for element in nested:
        if isinstance(element, (list, str)):
            result.extend(flatten(element))
        else:
            result.append(element)
    return result


print(flatten([1, [2, [3, "ab"]], 4]))'''

UNBOUND_LOCAL_CODE = '''request_count = 0


def handle_request(path):
    if path.startswith("/api"):
        request_count += 1
        return f"api:{path}"
    return f"static:{path}"


for path in ["/index.html", "/api/users", "/api/orders"]:
    print(handle_request(path))
print("api 请求数：", request_count)'''

GENERATOR_EXHAUSTED_CODE = '''def read_numbers(lines):
    return (int(line) for line in lines if line.strip())


def summary(numbers):
    total = sum(numbers)
    count = sum(1 for _ in numbers)
    return total / count


raw_lines = ["10", "20", "", "30"]
print(summary(read_numbers(raw_lines)))'''

CLASS_ATTRIBUTE_CODE = '''class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance
        self.history = []

    def deposit(self, amount):
        self.balance += amount
        self.history.append(("deposit", amount))

    def withdraw(self, amount):
        if amount > self.balance:
            raise ValueError("余额不足")
        self.balance -= amount
        self.history.append(("withdraw", amount))

    def statement(self):
        return [f"{kind}:{amount}" for kind, amount in self.histroy]


account = BankAccount("Alice", 100)
account.deposit(50)
account.withdraw(30)
print(account.balance)
print(account.statement())'''

CSV_VALUE_ERROR_CODE = '''CSV_TEXT = """name,age,score
Alice,20,88
Bob,21,92
Carol,,75
Dave,22,81"""


def parse_rows(text):
    header, *rows = text.strip().splitlines()
    keys = header.split(",")
    return [dict(zip(keys, row.split(","))) for row in rows]


def average_age(records):
    ages = [int(record["age"]) for record in records]
    return sum(ages) / len(ages)


print(average_age(parse_rows(CSV_TEXT)))'''

BINARY_SEARCH_LOOP_CODE = '''def binary_search(sorted_items, target):
    low, high = 0, len(sorted_items) - 1
    while low <= high:
        mid = (low + high) // 2
        if sorted_items[mid] == target:
            return mid
        if sorted_items[mid] < target:
            low = mid
        else:
            high = mid
    return -1


numbers = [1, 3, 5, 7, 9, 11]
print(binary_search(numbers, 9))
print(binary_search(numbers, 4))'''

MUTABLE_DEFAULT_CODE = '''def add_tag(tag, tags=[]):
    tags.append(tag)
    return tags


def build_profiles(names):
    profiles = {}
    for name in names:
        profiles[name] = add_tag("new_user")
    return profiles


profiles = build_profiles(["alice", "bob", "carol"])
for name, tags in profiles.items():
    print(name, len(tags))'''

LATE_BINDING_CODE = '''def make_multipliers():
    multipliers = []
    for factor in range(1, 4):
        multipliers.append(lambda x: x * factor)
    return multipliers


results = [func(10) for func in make_multipliers()]
print(results)'''

REMOVE_WHILE_ITERATING_CODE = '''def remove_failed(scores, passing=60):
    for score in scores:
        if score < passing:
            scores.remove(score)
    return scores


print(remove_failed([90, 45, 30, 80, 55, 59, 100]))'''

SHARED_ROW_CODE = '''def make_grid(rows, cols):
    return [[0] * cols] * rows


grid = make_grid(3, 3)
grid[0][0] = 1
for row in grid:
    print(row)'''

FLOAT_COMPARE_CODE = '''def split_bill(total, people):
    share = round(total / people, 2)
    paid = share * people
    if paid == total:
        return f"每人 {share}，刚好付清"
    return f"每人 {share}，差额 {round(total - paid, 2)}"


print(split_bill(0.3, 3))
print(split_bill(100, 3))'''


COMPLEX_TEST_CASES = [
    {
        "name": "嵌套字典缺键（KeyError，报错在调用链深处）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_error_type": "KeyError",
        "expected_output": "",
        "code": KEY_ERROR_CODE,
    },
    {
        "name": "递归没有终止（字符串被当成列表继续拆）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_error_type": "RecursionError",
        "expected_output": "",
        "code": RECURSION_CODE,
    },
    {
        "name": "函数内修改全局变量（UnboundLocalError，前一次调用正常）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_error_type": "UnboundLocalError",
        "expected_output": "",
        "code": UNBOUND_LOCAL_CODE,
    },
    {
        "name": "生成器被遍历两次（ZeroDivisionError，根因不在除法行）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_error_type": "ZeroDivisionError",
        "expected_output": "",
        "code": GENERATOR_EXHAUSTED_CODE,
    },
    {
        "name": "类属性拼写错误（AttributeError，前面的方法都正常）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_error_type": "AttributeError",
        "expected_output": "",
        "code": CLASS_ATTRIBUTE_CODE,
    },
    {
        "name": "CSV 空字段转整数（ValueError，问题在数据而不在代码）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_error_type": "ValueError",
        "expected_output": "",
        "code": CSV_VALUE_ERROR_CODE,
    },
    {
        "name": "二分查找边界不收缩（找不到时死循环超时）",
        "expected_category": CATEGORY_EXCEPTION,
        "expected_error_type": "TimeoutError",
        "expected_output": "",
        "code": BINARY_SEARCH_LOOP_CODE,
    },
    {
        "name": "可变默认参数（列表在多次调用间共享）",
        "expected_category": CATEGORY_LOGIC_ERROR,
        "expected_error_type": "",
        "expected_output": "alice 1\nbob 1\ncarol 1",
        "code": MUTABLE_DEFAULT_CODE,
    },
    {
        "name": "闭包延迟绑定（lambda 都用了最后的 factor）",
        "expected_category": CATEGORY_LOGIC_ERROR,
        "expected_error_type": "",
        "expected_output": "[10, 20, 30]",
        "code": LATE_BINDING_CODE,
    },
    {
        "name": "遍历时删除列表元素（漏删相邻元素）",
        "expected_category": CATEGORY_LOGIC_ERROR,
        "expected_error_type": "",
        "expected_output": "[90, 80, 100]",
        "code": REMOVE_WHILE_ITERATING_CODE,
    },
    {
        "name": "列表乘法共享同一行（改一格变一列）",
        "expected_category": CATEGORY_LOGIC_ERROR,
        "expected_error_type": "",
        "expected_output": "[1, 0, 0]\n[0, 0, 0]\n[0, 0, 0]",
        "code": SHARED_ROW_CODE,
    },
    {
        "name": "浮点数直接用 == 比较（0.1 * 3 != 0.3）",
        "expected_category": CATEGORY_LOGIC_ERROR,
        "expected_error_type": "",
        "expected_output": "每人 0.1，刚好付清\n每人 33.33，差额 0.01",
        "code": FLOAT_COMPARE_CODE,
    },
]


# ---------- 命令行参数 ----------

def parse_selected_indexes(argv: list[str]) -> list[int]:
    """--only 1,3,8 只跑指定编号的用例；不传则全部运行。"""
    if "--only" not in argv:
        return list(range(1, len(COMPLEX_TEST_CASES) + 1))
    position = argv.index("--only")
    if position + 1 >= len(argv):
        raise SystemExit("--only 后面需要用例编号，例如 --only 1,3,8")
    return [int(text) for text in argv[position + 1].split(",") if text.strip()]


def check_error_type(test_case: dict, actual_error_type: str) -> str:
    expected_error_type = test_case["expected_error_type"]
    if not expected_error_type:
        return "-"
    if actual_error_type == expected_error_type:
        return f"{actual_error_type}（符合）"
    return f"{actual_error_type or '-'}（不符，预期 {expected_error_type}）"


# ---------- 离线预检：只运行代码和分类，不调用模型 ----------

def dry_run(selected_indexes: list[int]) -> bool:
    print("========== 离线预检（不调用 API） ==========")
    all_matched = True
    for case_index in selected_indexes:
        test_case = COMPLEX_TEST_CASES[case_index - 1]
        state = {"code": test_case["code"], "expected_output": test_case["expected_output"]}
        state.update(run_node(state))
        state.update(classify_node(state))

        category_matched = state["category"] == test_case["expected_category"]
        error_matched = state["error_type"] == test_case["expected_error_type"] or not test_case["expected_error_type"]
        all_matched = all_matched and category_matched and error_matched

        status = "OK  " if category_matched and error_matched else "FAIL"
        print(
            f"{status} 用例 {case_index}｜{test_case['name']}"
            f"｜returncode={state['run_result']['returncode']}"
            f"｜分类={state['category']}"
            f"｜错误类型={check_error_type(test_case, state['error_type'])}"
        )
        if test_case["expected_category"] == CATEGORY_LOGIC_ERROR:
            print(f"     实际输出：{state['run_result']['stdout'].strip()!r}")
    print()
    print("全部符合预期" if all_matched else "存在不符合预期的用例")
    return all_matched


# ---------- 主程序 ----------

if __name__ == "__main__":
    print(f"langgraph 版本：{version('langgraph')}")
    print()

    selected_indexes = parse_selected_indexes(sys.argv)

    if "--dry-run" in sys.argv:
        sys.exit(0 if dry_run(selected_indexes) else 1)

    graph = build_graph()
    summary_rows = []

    for case_index in selected_indexes:
        test_case = COMPLEX_TEST_CASES[case_index - 1]
        print("#" * 50)
        print(f"挑战 {case_index}：{test_case['name']}")
        print("#" * 50)
        print(test_case["code"])
        print(f"预期输出：{test_case['expected_output'] or '(未提供)'}")
        print()

        try:
            final_state = run_case(graph, test_case, verbose="--verbose" in sys.argv)
        except Exception as error:
            print(f"调用失败：{error}")
            print()
            summary_rows.append(f"挑战 {case_index}｜{test_case['name']}｜调用失败：{error}")
            continue

        print("========== 最终诊断结果 ==========")
        print(final_state["diagnosis"])
        print()

        category = final_state["category"]
        category_check = "符合" if category == test_case["expected_category"] else f"不符（预期 {test_case['expected_category']}）"
        check_text = "通过" if final_state["check_passed"] else "未通过：" + "；".join(final_state["check_problems"])
        summary_rows.append(
            f"挑战 {case_index}｜{test_case['name']}"
            f"｜分类={category}（{category_check}）"
            f"｜错误类型={check_error_type(test_case, final_state['error_type'])}"
            f"｜尝试次数={final_state['attempt_count']}"
            f"｜检查：{check_text}"
        )

    print("=" * 50)
    print("汇总")
    print("=" * 50)
    for row in summary_rows:
        print(row)
