import json
import os
import subprocess
import sys
import tempfile

from openai import OpenAI


API_KEY = os.environ.get("DEEPSEEK_API_KEY")
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-flash"

RUN_TIMEOUT_SECONDS = 5
MAX_TOOL_ROUNDS = 5

_client = None


def get_client() -> OpenAI:
    """第一次调用时才创建客户端，之后复用；导入本模块时不需要 API key。"""
    global _client
    if _client is None:
        if not API_KEY:
            raise RuntimeError("未设置环境变量 DEEPSEEK_API_KEY，无法调用模型。")
        _client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _client


# ---------- 工具函数：真实运行代码 ----------

MAX_OUTPUT_BYTES = 2000


def read_limited_output(file_path: str) -> str:
    """读取输出文件；超长时只保留开头和结尾各一半，中间加截断提示。"""
    file_size = os.path.getsize(file_path)
    with open(file_path, "rb") as output_file:
        if file_size <= MAX_OUTPUT_BYTES:
            return output_file.read().decode("utf-8", errors="replace")

        half_size = MAX_OUTPUT_BYTES // 2
        head_bytes = output_file.read(half_size)
        output_file.seek(-half_size, os.SEEK_END)
        tail_bytes = output_file.read(half_size)

    head_text = head_bytes.decode("utf-8", errors="replace")
    tail_text = tail_bytes.decode("utf-8", errors="replace")
    omitted_bytes = file_size - 2 * half_size
    return f"{head_text}\n...[输出过长已截断，省略约 {omitted_bytes} 字节]...\n{tail_text}"


def clean_temp_paths(text: str, temp_dir: str) -> str:
    """去掉输出中的临时目录前缀，只保留 user_code.py 这样的文件名。"""
    # macOS 上 /var 是 /private/var 的软链接，两种写法都替换
    for dir_path in {temp_dir, os.path.realpath(temp_dir)}:
        text = text.replace(dir_path + os.sep, "")
    return text


def run_python_code(code: str) -> dict:
    """把代码写入临时文件，用当前解释器运行，返回截断后的运行结果。"""
    with tempfile.TemporaryDirectory() as temp_dir:
        script_path = os.path.join(temp_dir, "user_code.py")
        stdout_path = os.path.join(temp_dir, "stdout.txt")
        stderr_path = os.path.join(temp_dir, "stderr.txt")
        with open(script_path, "w", encoding="utf-8") as script_file:
            script_file.write(code)

        # PYTHONUNBUFFERED：超时被 kill 时，已经打印的内容不会留在缓冲区里丢掉
        run_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        timed_out = False
        returncode = -1

        # 输出直接写入文件、不进内存，避免海量输出撑爆内存
        with open(stdout_path, "wb") as stdout_file, open(stderr_path, "wb") as stderr_file:
            try:
                completed = subprocess.run(
                    [sys.executable, script_path],
                    stdout=stdout_file,
                    stderr=stderr_file,
                    timeout=RUN_TIMEOUT_SECONDS,
                    cwd=temp_dir,
                    env=run_env,
                )
                returncode = completed.returncode
            except subprocess.TimeoutExpired:
                # subprocess.run 超时会自动 kill 子进程
                timed_out = True

        stdout_text = clean_temp_paths(read_limited_output(stdout_path), temp_dir)
        stderr_text = clean_temp_paths(read_limited_output(stderr_path), temp_dir)

    if timed_out:
        timeout_notice = f"TimeoutError: 代码运行超过 {RUN_TIMEOUT_SECONDS} 秒被强制终止，可能存在死循环。"
        stderr_text = f"{stderr_text}\n{timeout_notice}" if stderr_text else timeout_notice

    return {
        "success": returncode == 0 and not timed_out,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "returncode": returncode,
    }


# ---------- 工具注册信息 ----------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python_code",
            "description": "在隔离的临时文件中真实运行一段 Python 代码，返回 success、stdout、stderr、returncode。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "要运行的完整 Python 源代码",
                    },
                },
                "required": ["code"],
            },
        },
    },
]

AVAILABLE_FUNCTIONS = {
    "run_python_code": run_python_code,
}


SYSTEM_PROMPT = """你是一名经验丰富、耐心的编程辅导助手，负责帮助学习者排查程序报错。

工作流程：
1. 收到代码后，必须先调用 run_python_code 工具真实运行用户的原始代码，不要自行修改后再运行。
2. 根据工具返回的运行状态、运行输出和报错信息进行分析，不要凭空猜测报错内容。
3. 如果代码运行成功、没有报错，也要说明这一点，并检查输出是否符合常理。

最终回答请严格按照以下四段结构输出，段落标题必须原样保留，顺序不能改变，也不要添加其他段落：

【报错类型】
说明这是什么类型的错误，以及这类错误通常意味着什么。

【根因定位】
结合代码和真实运行结果，指出出错的具体位置（哪一行、哪个变量或哪个调用），并解释为什么会出错。

【排查思路】
分步骤给出学习者可以自己动手验证的排查方法，例如打印哪些变量、检查哪些条件。

【修改方向】
说明应该从哪个方向修改代码，可以给出一到两行示意代码。

必须遵守的规则：
1. 不要直接输出完整的修复后代码，也不要重写整个函数或整个程序。
2. 示意代码最多一到两行，只用于说明思路。
3. 语言简洁清晰，面向初学者，重点是引导学习者自己理解和修改。
4. 不要把运行结果的内部字段名写进诊断，不要出现 returncode、stdout、stderr 这类字段名；需要说明时改用“程序正常运行（没有报错）”“程序运行退出，出现异常”“运行输出”“报错信息”等自然表述。
"""


USER_TEMPLATE = """请帮我排查下面这段代码的问题。请先运行它，再根据运行结果进行诊断。

【我的代码】
__CODE__
"""


# ---------- 带工具调用的诊断 ----------

def execute_tool_call(tool_call) -> dict:
    """根据模型给出的工具调用，执行对应函数并返回结果。"""
    function_name = tool_call.function.name
    target_function = AVAILABLE_FUNCTIONS.get(function_name)
    if target_function is None:
        return {"success": False, "stdout": "", "stderr": f"未知工具：{function_name}", "returncode": -1}

    try:
        arguments = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError as parse_error:
        return {"success": False, "stdout": "", "stderr": f"工具参数解析失败：{parse_error}", "returncode": -1}

    return target_function(**arguments)


def diagnose_with_tool(code: str) -> str:
    """让模型先调用工具运行代码，再输出四段式诊断。"""
    user_prompt = USER_TEMPLATE.replace("__CODE__", code)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    for round_index in range(1, MAX_TOOL_ROUNDS + 1):
        response = get_client().chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            reasoning_effort="none",
        )
        assistant_message = response.choices[0].message

        # 没有工具调用，说明模型已给出最终回答
        if not assistant_message.tool_calls:
            return assistant_message.content or ""

        # 先把带 tool_calls 的 assistant 消息加入历史
        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in assistant_message.tool_calls
                ],
            }
        )

        # 逐个执行工具，并把结果以 role="tool" 回传
        for tool_call in assistant_message.tool_calls:
            tool_result = execute_tool_call(tool_call)

            print(f"---------- 第 {round_index} 轮工具调用：{tool_call.function.name} ----------")
            print(f"returncode: {tool_result['returncode']}")
            print("捕获的 stderr:")
            print(tool_result["stderr"] if tool_result["stderr"] else "(空)")
            print()

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                }
            )

    return f"已达到最大工具调用轮数（{MAX_TOOL_ROUNDS}），模型仍未给出最终回答。"


if __name__ == "__main__":
    test_code = (
        "def get_third(items):\n"
        "    return items[2]\n"
        "\n"
        "while True:\n" 
        "   print(1)\n"
        "data = [1, 2]\n"
        "print(get_third(data))"
    )

    print("========== 输入代码 ==========")
    print(test_code)
    print()

    try:
        diagnosis_result = diagnose_with_tool(test_code)
    except Exception as error:
        diagnosis_result = f"调用失败：{error}"

    print("========== 诊断结果 ==========")
    print(diagnosis_result)
