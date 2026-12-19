# 医疗文本智能分析与问答系统

人工智能专业课程项目，使用 DeepSeek 蒸馏模型处理非结构化中文文本，从数据导入、结构化抽取到检索增强问答、批处理与结果统计实现完整应用流程。

## 功能

- 文本、CSV 等文件导入，清洗、长文本分块、批量处理、CSV/JSON 导出。
- 五类实体抽取（疾病、症状、检验指标、治疗、用药），支持多种提示模板、JSON 解析与领域规则整理。
- TF-IDF 与余弦相似度构建本地知识库，检索相关上下文增强问答。
- Gradio 可视化界面，兼容 OpenAI 请求格式的 FastAPI 服务。
- 合成样本生成器、提示策略/量化/批量推理对照实验。

## 本地运行

建议独立 Python 3.10+ 环境，根据本机 CUDA 环境安装匹配的 PyTorch。`config.py` 默认配置 7B 模型和 INT4 量化，显存不足可改用较小模型及合适的量化方式。模型由 Hugging Face 下载或放入 `models/`。

```bash
pip install -r requirements.txt
python scripts/generate_dataset.py
python scripts/build_knowledge_base.py
python scripts/run_api.py
```

已下载模型可以通过环境变量传入，例如 Windows PowerShell：

```powershell
$env:MEDICAL_MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
$env:MEDICAL_MODEL_PATH = "D:\models\DeepSeek-R1-Distill-Qwen-1.5B"
$env:MEDICAL_QUANTIZATION = "int4"
python scripts/run_api.py
```

`MEDICAL_MODEL_PATH` 允许直接复用本机模型文件夹。请将该路径替换为实际模型所在目录。若修改 `MEDICAL_API_PORT`，前后端启动终端需使用相同端口。

另开终端，在项目根目录启动界面：

```bash
python -m frontend.app
```

页面 `http://127.0.0.1:7860`，API 文档 `http://127.0.0.1:8000/docs`。前端也可连接配置中的兼容 OpenAI 接口的本地推理服务。vLLM 结构化输出应按服务版本配置相应参数；内置 FastAPI 提供基础文本生成，JSON 结果由应用层解析。

## 目录

| 路径 | 功能 |
| --- | --- |
| `frontend/` | Gradio 页面和交互 |
| `src/api/`, `src/model/` | API 与模型推理 |
| `src/data/`, `src/processing/` | 数据处理、批量、长文本 |
| `src/extraction/`, `src/prompts/` | 实体抽取和提示模板 |
| `src/qa/` | 问答与检索增强 |
| `src/analysis/`, `src/experiments/` | 趋势、实验与评估 |

课程实验使用程序生成的合成数据，公开版由生成器重建演示数据。真实病历、下载资料、日志、课程个人材料、权重和索引未收入仓库。项目用于软件工程课程学习和技术演示，不适用于临床诊断及治疗决策。
