# 留出题：和 step7 的 12 道题同样的错误类型，换一种写法或场景。
# 用途：检验当前语料 keywords 和 KEYWORD_MATCH_WEIGHT 能否泛化。
# 规则：只跑不改。不要根据这些题的结果去调关键词或 w，否则它们就不再是留出题。
#
# 字段：
#   case_id            编号，H-L* 逻辑 / H-E* 异常 / H-T* 超时
#   name               场景描述
#   variant            和原题相比换了什么写法（用来解释结果）
#   expected_category  预期检索类别：logic / exception / timeout
#   gold_types         应命中的语料 error_type；语料里没有该类型的题照样列出，用来看退回全库的行为
#   expected_output    逻辑题填正确输出；异常 / 超时题为空字符串
#   code               学习者代码

HOLDOUT_CASES = [
    # ---------- 逻辑：MutableDefaultArg ----------
    {
        "case_id": "H-L1",
        "name": "词频统计用字典作默认参数",
        "variant": "默认值是 ={}（原题是 =[]）",
        "expected_category": "logic",
        "gold_types": ["MutableDefaultArg"],
        "expected_output": "{'a': 2, 'b': 1}\n{'b': 1, 'c': 1}",
        "code": '''def count_words(text, counts={}):
    for word in text.split():
        counts[word] = counts.get(word, 0) + 1
    return counts


print(count_words("a b a"))
print(count_words("b c"))''',
    },
    {
        "case_id": "H-L2",
        "name": "类的 __init__ 用带类型注解的列表作默认参数",
        "variant": "类方法 + 类型注解 items: list = []（不含子串 =[]）",
        "expected_category": "logic",
        "gold_types": ["MutableDefaultArg"],
        "expected_output": "alice ['apple']\nbob ['pear']",
        "code": '''class Cart:
    def __init__(self, owner, items: list = []):
        self.owner = owner
        self.items = items

    def add(self, item):
        self.items.append(item)


alice = Cart("alice")
alice.add("apple")
bob = Cart("bob")
bob.add("pear")
print(alice.owner, alice.items)
print(bob.owner, bob.items)''',
    },
    # ---------- 逻辑：ModifyWhileIterating ----------
    {
        "case_id": "H-L3",
        "name": "遍历优惠券时用 del 删除过期项",
        "variant": "for-each 里 del items[items.index(x)]",
        "expected_category": "logic",
        "gold_types": ["ModifyWhileIterating"],
        "expected_output": "['A', 'D']",
        "code": '''def drop_expired(coupons):
    for coupon in coupons:
        if coupon["expired"]:
            del coupons[coupons.index(coupon)]
    return [coupon["code"] for coupon in coupons]


coupons = [
    {"code": "A", "expired": False},
    {"code": "B", "expired": True},
    {"code": "C", "expired": True},
    {"code": "D", "expired": False},
]
print(drop_expired(coupons))''',
    },
    {
        "case_id": "H-L4",
        "name": "enumerate 遍历时 pop(i) 删除负数",
        "variant": "items.pop(i) + enumerate",
        "expected_category": "logic",
        "gold_types": ["ModifyWhileIterating"],
        "expected_output": "[3, 5]",
        "code": '''def remove_negatives(values):
    for i, value in enumerate(values):
        if value < 0:
            values.pop(i)
    return values


print(remove_negatives([3, -1, -2, 5, -4, -6]))''',
    },
    {
        "case_id": "H-L5",
        "name": "range(len()) 下标遍历时 del 删除空字符串",
        "variant": "for i in range(len(x)) + del x[i]（带越界保护，不报错只漏删）",
        "expected_category": "logic",
        "gold_types": ["ModifyWhileIterating"],
        "expected_output": "['a', 'b']",
        "code": '''def drop_empty(names):
    for i in range(len(names)):
        if i < len(names) and names[i] == "":
            del names[i]
    return names


print(drop_empty(["a", "", "", "b", ""]))''',
    },
    # ---------- 逻辑：SharedRowListMul ----------
    {
        "case_id": "H-L6",
        "name": "井字棋棋盘用空格字符串初始化",
        "variant": "[[\" \"] * w] * h（不含子串 [[\"\"] *）",
        "expected_category": "logic",
        "gold_types": ["SharedRowListMul"],
        "expected_output": "[' ', ' ', ' ']\n[' ', 'X', ' ']\n[' ', ' ', ' ']",
        "code": '''def make_board(width, height):
    return [[" "] * width] * height


board = make_board(3, 3)
board[1][1] = "X"
for row in board:
    print(row)''',
    },
    {
        "case_id": "H-L7",
        "name": "先建一行再乘行数的座位表",
        "variant": "row = [0] * n; [row] * m（代码里没有 [[）",
        "expected_category": "logic",
        "gold_types": ["SharedRowListMul"],
        "expected_output": "已售座位数： 1",
        "code": '''def make_seating(rows, cols):
    empty_row = [0] * cols
    return [empty_row] * rows


seats = make_seating(2, 4)
seats[0][2] = 1
print("已售座位数：", sum(sum(row) for row in seats))''',
    },
    # ---------- 逻辑：LateBindingClosure ----------
    {
        "case_id": "H-L8",
        "name": "循环里 def 定义按钮回调",
        "variant": "循环内嵌套 def（不用 lambda，也没有 callback 字样）",
        "expected_category": "logic",
        "gold_types": ["LateBindingClosure"],
        "expected_output": "clicked save\nclicked open",
        "code": '''def register_handlers(names):
    handlers = {}
    for name in names:
        def handler():
            return f"clicked {name}"
        handlers[name] = handler
    return handlers


handlers = register_handlers(["save", "open", "quit"])
print(handlers["save"]())
print(handlers["open"]())''',
    },
    # ---------- 逻辑：FloatCompare ----------
    {
        "case_id": "H-L9",
        "name": "进度累加后判断是否等于 1.0",
        "variant": "循环累加 progress = progress + step 后 == 1.0（不用 += / sum / round）",
        "expected_category": "logic",
        "gold_types": ["FloatCompare"],
        "expected_output": "任务完成\n任务完成",
        "code": '''def check_progress(steps):
    progress = 0.0
    for step in steps:
        progress = progress + step
    if progress == 1.0:
        return "任务完成"
    return f"还差 {1.0 - progress:.2f}"


print(check_progress([0.1] * 10))
print(check_progress([0.5, 0.25, 0.25]))''',
    },
    # ---------- 异常 ----------
    {
        "case_id": "H-E1",
        "name": "词频统计直接 counts[word] += 1",
        "variant": "KeyError 出在计数场景（原题是嵌套字典缺键）",
        "expected_category": "exception",
        "gold_types": ["KeyError"],
        "expected_output": "",
        "code": '''def count_words(words):
    counts = {}
    for word in words:
        counts[word] += 1
    return counts


print(count_words(["apple", "pear", "apple"]))''',
    },
    {
        "case_id": "H-E2",
        "name": "比较相邻元素时 i + 1 越界",
        "variant": "IndexError 来自 prices[i + 1]（12 道题里没有 IndexError）",
        "expected_category": "exception",
        "gold_types": ["IndexError"],
        "expected_output": "",
        "code": '''def has_increase(prices):
    for i in range(len(prices)):
        if prices[i + 1] > prices[i]:
            return True
    return False


print(has_increase([5, 4, 3]))''',
    },
    {
        "case_id": "H-E3",
        "name": "对字符串分数直接 sum",
        "variant": "TypeError: int + str 出在 sum()（语料条目是 str + int 拼接）",
        "expected_category": "exception",
        "gold_types": ["TypeError"],
        "expected_output": "",
        "code": '''scores = {"alice": "90", "bob": "85"}
average = sum(scores.values()) / len(scores)
print(average)''',
    },
    {
        "case_id": "H-E4",
        "name": "正则没匹配上就调用 .group()",
        "variant": "AttributeError: NoneType 来自 re.match（原题是类属性拼写）",
        "expected_category": "exception",
        "gold_types": ["AttributeError"],
        "expected_output": "",
        "code": r'''import re


def get_year(date_text):
    match = re.match(r"(\d{4})-\d{2}-\d{2}", date_text)
    return match.group(1)


print(get_year("2024-05-01"))
print(get_year("05/01/2024"))''',
    },
    {
        "case_id": "H-E5",
        "name": "递归步长为 2，跳过了终止条件",
        "variant": "RecursionError 来自 n - 2 跨过 n == 0（原题是字符串被当列表拆）",
        "expected_category": "exception",
        "gold_types": ["RecursionError"],
        "expected_output": "",
        "code": '''def count_down(n):
    if n == 0:
        return [0]
    return [n] + count_down(n - 2)


print(count_down(5))''',
    },
    {
        "case_id": "H-E6",
        "name": "next() 在生成器里找不到元素",
        "variant": "StopIteration（语料里没有这个类型，看退回全库和阈值）",
        "expected_category": "exception",
        "gold_types": ["StopIteration"],
        "expected_output": "",
        "code": '''users = [{"name": "alice", "admin": False}, {"name": "bob", "admin": False}]
first_admin = next(user for user in users if user["admin"])
print(first_admin["name"])''',
    },
    # ---------- 超时 ----------
    {
        "case_id": "H-T1",
        "name": "链表遍历忘记移动指针",
        "variant": "while 条件变量没更新（赋值给了别的变量），不是 i += 1 / 二分",
        "expected_category": "timeout",
        "gold_types": ["Timeout"],
        "expected_output": "",
        "code": '''class Node:
    def __init__(self, value, next_node=None):
        self.value = value
        self.next_node = next_node


def list_total(head):
    total = 0
    current = head
    while current is not None:
        total += current.value
        next_node = current.next_node
    return total


chain = Node(1, Node(2, Node(3)))
print(list_total(chain))''',
    },
    {
        "case_id": "H-T2",
        "name": "浮点步进用 != 作循环条件",
        "variant": "while x != 1.0: x += 0.1（超时的根因是浮点精度）",
        "expected_category": "timeout",
        "gold_types": ["Timeout"],
        "expected_output": "",
        "code": '''x = 0.0
steps = 0
while x != 1.0:
    x += 0.1
    steps += 1
print(steps)''',
    },
]
