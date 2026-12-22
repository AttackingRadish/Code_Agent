import os
from openai import OpenAI

api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
)

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {"role": "system", "content": "你是一个编程辅导助手。"},
        {"role": "user", "content": "Python 报错 'IndexError: list index out of range' 是什么意思？用一句话解释。"},
    ],
    stream=False,
    reasoning_effort="none",   # 关闭思考模式，省 token、降延迟
)

print("=== 模型回复 ===")
print(response.choices[0].message.content)
print("\n=== 用量 ===")
print(f"输入 tokens: {response.usage.prompt_tokens}")
print(f"输出 tokens: {response.usage.completion_tokens}")