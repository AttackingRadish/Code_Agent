import os

from openai import OpenAI


API_KEY = os.environ.get("DEEPSEEK_API_KEY")
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-flash"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


SYSTEM_PROMPT = """你是一名经验丰富、耐心的编程辅导助手，负责帮助学习者排查程序报错。

请严格按照以下四段结构输出，段落标题必须原样保留，顺序不能改变，也不要添加其他段落：

【报错类型】
说明这是什么类型的错误，以及这类错误通常意味着什么。

【根因定位】
结合用户的代码和报错信息，指出出错的具体位置（哪一行、哪个变量或哪个调用），并解释为什么会出错。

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


USER_TEMPLATE = """请帮我排查下面这段代码的报错。

【我的代码】
__CODE__

【报错信息】
__ERROR__
"""


def diagnose(code, error_msg):
    user_prompt = USER_TEMPLATE.replace("__CODE__", code)
    user_prompt = user_prompt.replace("__ERROR__", error_msg)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        reasoning_effort="none",
    )

    result_text = response.choices[0].message.content
    return result_text


TEST_CASES = [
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
        "error_msg": (
            "  File \"demo.py\", line 1\n"
            "    def check_score(score)\n"
            "                          ^\n"
            "SyntaxError: expected ':'"
        ),
    },
    {
        "name": "类型错误（字符串和整数相加）",
        "code": (
            "count = \"1\"\n"
            "total = count + 1\n"
            "print(total)"
        ),
        "error_msg": (
            "Traceback (most recent call last):\n"
            "  File \"demo.py\", line 2, in <module>\n"
            "    total = count + 1\n"
            "            ~~~~~~^~~\n"
            "TypeError: can only concatenate str (not \"int\") to str"
        ),
    },
    {
        "name": "逻辑错误（求平均值时除以了 len() - 1）",
        "code": (
            "def get_average(numbers):\n"
            "    total = 0\n"
            "    for num in numbers:\n"
            "        total += num\n"
            "    return total / (len(numbers) - 1)\n"
            "\n"
            "scores = [80, 90, 100]\n"
            "print(get_average(scores))"
        ),
        "error_msg": "无报错，但运行结果不对，预期是 90.0，实际是 135.0",
    },
]


if __name__ == "__main__":
    for case_index, test_case in enumerate(TEST_CASES, start=1):
        print("#" * 50)
        print(f"用例 {case_index}：{test_case['name']}")
        print("#" * 50)
        print()

        print("========== 输入代码 ==========")
        print(test_case["code"])
        print()

        print("========== 报错信息 ==========")
        print(test_case["error_msg"])
        print()

        try:
            diagnosis_result = diagnose(test_case["code"], test_case["error_msg"])
        except Exception as error:
            diagnosis_result = f"调用失败：{error}"

        print("========== 诊断结果 ==========")
        print(diagnosis_result)
        print()
        print()
