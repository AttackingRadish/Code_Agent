# 编程报错智能排查与辅导 Agent

面向编程初学者的作业报错诊断与引导式辅导 Agent。

## 环境要求
- Python 3.12
- Node 仅用于其他工具，本项目运行不需要 Node

## 安装
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## 配置
export DEEPSEEK_API_KEY="sk-你的key"

## 运行
streamlit run app.py

## 说明
- 首次运行 RAG 前需要构建索引：
  cd src && ../venv/bin/python rag_build.py
- 本地文件保存：Chrome/Edge 支持原地覆盖，Safari/360 会降级为下载。
