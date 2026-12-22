# RAG 检索增强设计方案

> 状态：方案阶段（第一步），还没有写代码。日期：2026-12-20
>
> 目标：用现有评测尺子做“有 RAG vs 无 RAG”对比，并补一组“裸调大模型”基线，形成三组对照。约束：没有显卡，本地 CPU 能跑。

## 0. 现有流程

现有流程：`run_node → classify_node → 按类别分到 exception / logic / success 三个诊断节点`，状态里有 `category` 和 `error_type`。下面的方案按这个结构设计。

---

## 1. 嵌入方案

| 方案 | pip 包 / 模型 | 优点 | 缺点 |
|---|---|---|---|
| **A. 本地 bge-small-zh（推荐）** | `sentence-transformers` + `BAAI/bge-small-zh-v1.5`（512 维，约 95MB） | CPU 编码几十条语料只要几秒；不花钱，离线可用；中文效果好；结果可复现，适合做对照实验 | 要装 torch（CPU 版约 200MB+）；对英文报错原文的语义理解一般，需要配合“类型精确过滤” |
| B. 本地 bge-m3 | 同上，换成 `BAAI/bge-m3`（约 2.2GB） | 中英混合效果最好 | CPU 上慢，内存占用大，对几十条语料来说没必要 |
| C. 轻量 ONNX | `fastembed` + 小型 bge 模型 | 不依赖 torch，安装轻 | 能用的模型少，出问题时不好排查 |
| D. API 嵌入 | 走 OpenAI 兼容接口，如硅基流动托管的 bge-m3、智谱 embedding-3 | 不占本地资源 | 要另开账号、另配 key；有网络依赖和费用；服务端更新可能让结果变化，影响对照实验。DeepSeek 是否有公开的嵌入接口，以官方文档为准 |

**推荐 A。** 检索时，query 前面加上 bge 官方建议的前缀 `为这个句子生成表示以用于检索相关文章：`，语料本身不加。

```
pip install sentence-transformers -i https://pypi.tuna.tsinghua.edu.cn/simple
export HF_ENDPOINT=https://hf-mirror.com   # 国内下载模型用，可选
```

## 2. 向量库：推荐 FAISS

- **FAISS（推荐）**：`pip install faiss-cpu`。语料只有几十条，用 `IndexFlatIP`（精确内积；向量先归一化，就等于余弦相似度）完全够用。元数据另存一个 JSON，按下标对应。依赖最少，原理一句话就能讲清楚，答辩时好解释。
- Chroma：`pip install chromadb`。自带持久化和元数据过滤，但依赖多（onnxruntime 等），而且默认会自己下载嵌入模型，容易和我们指定的模型混用。等语料到几千条、需要增量更新时再考虑换。

**版本号**：装好后运行 `pip show faiss-cpu sentence-transformers | grep Version`，把实际版本用 `==` 固定写进 `requirements.txt`，保证三组对照用的是同一套环境。

## 3. 语料 JSON 设计

文件放在 `data/rag_corpus.json`，内容是一个数组，每条语料对应一个独立的知识点：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 唯一编号，如 `py-index-001`，评测日志用它记录命中了哪条 |
| `language` | str | 固定写 `python`，以后扩展到其他语言时用 |
| `category` | str | `exception` / `logic` / `timeout`，与 `classify_node` 的类别对应 |
| `error_type` | str | 异常名，如 `IndexError`；逻辑错误写子类，如 `MutableDefaultArg` |
| `title` | str | 一句话概括 |
| `error_patterns` | list[str] | 典型报错原文（异常类）或典型现象（逻辑类） |
| `causes` | list[str] | 常见成因，2–4 条 |
| `troubleshoot` | list[str] | 排查思路，写通用的，不针对某道题 |
| `fix_direction` | list[str] | 修改方向 |
| `snippet` | str | 示意代码，最多 2 行，不能是完整答案 |
| `keywords` | list[str] | 代码特征词，如 `def f(x=[])`、`lambda`、`for ... in ... remove` |

**切分**：每条语料本身就很短，一条就是一个 chunk，不再切分。参与嵌入的文本是 `title + error_patterns + causes + keywords` 拼接起来的；`troubleshoot`、`fix_direction`、`snippet` 不参与嵌入，只在命中后放进 prompt。

**和 12 道题的对应**：每个报错类型写 1–3 条（同一类型可以有不同成因），另外加 5–8 条“干扰项”（`ValueError`、`NameError`、`RecursionError`、`ImportError` 等），否则检索太容易，测不出检索质量。总共 25–35 条就够。

| 题目涉及的类型 | `category` | `error_type` |
|---|---|---|
| IndexError / SyntaxError / TypeError / ZeroDivisionError / KeyError / UnboundLocalError / AttributeError | exception | 对应的异常名 |
| 死循环 / 超时 | timeout | `Timeout` |
| 可变默认参数 | logic | `MutableDefaultArg` |
| 闭包延迟绑定 | logic | `LateBindingClosure` |
| 遍历时删除元素 | logic | `ModifyWhileIterating` |
| 列表乘法共享行 | logic | `SharedRowListMul` |
| 浮点比较 | logic | `FloatCompare` |

**⚠️ 硬约束：语料不能照着那 12 道题写。** 题里的变量名、具体数字都不能出现在语料里，否则“有 RAG”组相当于提前看了答案，对照就不公平了。语料要写成教材式的通用知识。

**示例（5 条）：**

```json
[
  {
    "id": "py-index-001",
    "language": "python",
    "category": "exception",
    "error_type": "IndexError",
    "title": "按固定下标访问序列，但序列长度不够",
    "error_patterns": ["IndexError: list index out of range", "IndexError: string index out of range"],
    "causes": ["默认序列至少有 N 个元素，实际传入的更短", "循环边界写成 range(len(x) + 1) 或 i <= len(x)", "用 len(x) 当作最后一个元素的下标"],
    "troubleshoot": ["看 traceback 最后一行指向哪一个下标表达式", "在访问前打印 len(序列) 和下标值，对比两者"],
    "fix_direction": ["访问前检查长度，或修正循环边界", "最后一个元素用 x[-1] 或 x[len(x) - 1]"],
    "snippet": "if len(items) > 2:\n    value = items[2]",
    "keywords": ["[2]", "range(len", "<= len"]
  },
  {
    "id": "py-unbound-001",
    "language": "python",
    "category": "exception",
    "error_type": "UnboundLocalError",
    "title": "函数里给外层同名变量赋值，导致它变成局部变量",
    "error_patterns": ["UnboundLocalError: cannot access local variable 'x' where it is not associated with a value", "UnboundLocalError: local variable 'x' referenced before assignment"],
    "causes": ["函数体里任何位置出现了对 x 的赋值（包括 +=），x 在整个函数里都按局部变量处理", "只在某个 if 分支里赋值，另一条路径直接读取"],
    "troubleshoot": ["在函数里找出所有对该名字的赋值语句，包括 +=", "确认报错那一次运行走的是哪个分支"],
    "fix_direction": ["改成通过参数传入、返回新值", "确实要修改模块级变量时才用 global 声明"],
    "snippet": "def add(total, n):\n    return total + n",
    "keywords": ["+=", "global", "if"]
  },
  {
    "id": "py-logic-mutdefault-001",
    "language": "python",
    "category": "logic",
    "error_type": "MutableDefaultArg",
    "title": "默认参数是列表或字典，多次调用共享同一个对象",
    "error_patterns": ["第二次调用的结果里带着上一次调用留下的元素", "不传参数调用时，返回值越来越长"],
    "causes": ["默认值在 def 执行时只创建一次，之后所有调用共用这个对象", "函数内部对默认参数做了 append / update 等原地修改"],
    "troubleshoot": ["连续调用两次，每次都打印 id(默认参数)，看是不是同一个对象", "查看 函数名.__defaults__ 在两次调用之间有没有变化"],
    "fix_direction": ["默认值改成 None，在函数内部新建对象"],
    "snippet": "def f(x=None):\n    x = [] if x is None else x",
    "keywords": ["=[]", "={}", "def", "append"]
  },
  {
    "id": "py-logic-latebind-001",
    "language": "python",
    "category": "logic",
    "error_type": "LateBindingClosure",
    "title": "循环里创建的 lambda 或内部函数，调用时都拿到循环变量的最后一个值",
    "error_patterns": ["每个函数调用的结果都一样", "结果全部等于最后一次循环的值"],
    "causes": ["闭包保存的是变量本身，而不是创建时的值；调用时才去读取，这时循环已经结束"],
    "troubleshoot": ["在调用每个函数前后打印循环变量的当前值", "对比函数创建时和调用时，循环变量分别是多少"],
    "fix_direction": ["用默认参数在创建时固定当前值，或者用 functools.partial"],
    "snippet": "funcs.append(lambda i=i: i * 2)",
    "keywords": ["lambda", "for", "append", "闭包"]
  },
  {
    "id": "py-logic-float-001",
    "language": "python",
    "category": "logic",
    "error_type": "FloatCompare",
    "title": "用 == 比较浮点数运算结果",
    "error_patterns": ["条件判断明明应该成立却返回 False", "0.1 + 0.2 == 0.3 结果是 False"],
    "causes": ["二进制浮点数无法精确表示大多数十进制小数，运算会产生微小误差"],
    "troubleshoot": ["用 repr() 打印参与比较的两个值，看小数点后的尾数"],
    "fix_direction": ["改用 math.isclose 并设定容差", "涉及金额时用 decimal.Decimal 或以分为单位的整数"],
    "snippet": "math.isclose(a, b, rel_tol=1e-9)",
    "keywords": ["==", "float", "0.1", "round"]
  }
]
```

## 4. 接入 LangGraph

**图结构**：在 `classify_node` 和分支之间插入一个节点，路由函数不用改：

```
run_node → classify_node → retrieve_node → (route_by_category) → exception / logic / success
```

- `DiagnoseState` 加两个字段：`retrieved_ids: list`（写进评测日志）和 `rag_context: str`。
- 类别是 `success` 或 `unverified` 时，`retrieve_node` 直接返回空，不做检索。
- 加一个开关 `USE_RAG`（命令行参数或环境变量）。关掉时 `retrieve_node` 返回空字符串，这样“有 RAG / 无 RAG”跑的是同一份代码。
- 计划接在 **`step5_branch_flow.py`**（最终基线跑的就是这个流程）。如果在用 `step6_check_retry.py`，接法相同。实现前先读这两个文件，确认具体接哪个。

**query 怎么构造**（按类别区分，这一点很关键）：

| 类别 | 过滤 | query |
|---|---|---|
| exception | 先在 `error_type` 等于该异常名的语料里检索；没有匹配就退回全库检索 | traceback 最后一行 + 报错位置那一行源码 |
| timeout | `category == timeout` | `"程序运行超时 死循环"` + 循环语句所在的行（`while` / `for`） |
| logic | 不过滤 | `"输出与预期不符"` + 实际输出与预期输出的前 200 字 + 代码前 600 字 |

答辩要点：**异常类题目的命中主要靠精确过滤，向量检索真正起作用的是逻辑错误题**。逻辑错误没有异常名，只能靠代码特征（`keywords` 字段就是为此设计的）和现象描述去匹配。

**top-k 和 token 控制**：

- exception / timeout 过滤后取 k=2，logic 取 k=3。
- 设一个相似度阈值（先定 0.4，第二步用 12 道题的实际分数校准），低于阈值的不放进 prompt。宁可不给，也不要给错。
- 每条只渲染 `title + causes + troubleshoot + fix_direction + snippet`，每条最多约 300 字，`rag_context` 总长最多约 900 字（约 600–800 token）。超长就整条去掉，不截断半条。
- 放置位置：在 user prompt 里加一个【参考资料】段，并说明“仅供参考，以运行结果和代码为准，不相关就忽略”。**已经冻结的 `COMMON_RULES` 和评委题面一律不改**。RAG 只改 user prompt，保证对照组之间只差这一个变量。

## 5. 三组对照

| 组 | 内容 |
|---|---|
| A 裸调大模型 | 像 step2 那样单次调用：代码 + 报错（逻辑题给预期输出），不运行代码，不分支，不用 RAG |
| B 现有流程，无 RAG | 直接复用冻结基线 `184336_case1` 到 `185615_case12`；或者把开关关掉重跑一遍，排除时间带来的漂移 |
| C 现有流程 + RAG | 开关打开 |

三组都是 12 题 × 5 次，用同一个评委。另外单独统计**检索命中率**：top-k 里有没有类型正确的那条语料。诊断变差时，可以据此分清是检索没找对，还是模型没用好。

## 6. 第二步计划（确认方案后再做）

- `src/rag_build.py`：读取语料 JSON，切分、嵌入、建库、持久化；
- `src/rag_retrieve.py`：给定 query，返回 top-k 语料；
- 给出 `retrieve_node` 接入现有流程的具体改法。

## 7. 待确认事项

1. 嵌入用 `bge-small-zh-v1.5`、向量库用 FAISS，是否可以？
2. 接入 `step5_branch_flow.py`（基线流程），还是 `step6_check_retry.py`？
3. 语料放在 `data/rag_corpus.json`：等你整理好再做，还是先用这 5 条示例把代码跑通？
