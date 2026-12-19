"""Medical Q&A engine using extracted entities as context."""

from typing import Generator, List, Optional

from openai import OpenAI

import config
from src.extraction.entities import MedicalEntities
from src.utils.logger import setup_logger

logger = setup_logger("qa.engine")

QA_SYSTEM_PROMPT = """你是一个专业的医疗健康智能问答助手。你可以基于已有的病历分析结果，回答患者或医务人员提出的问题。

在回答问题时，请遵循以下原则：
1. 基于提供的医学信息给出准确、专业的回答
2. 如果提供的信息不足以回答问题，请明确说明
3. 使用清晰、易懂的语言，对专业术语进行适当解释
4. 如果需要给出建议，请注明这是仅供参考的建议，不构成诊疗意见
5. 回答中不要编造信息，严格基于给定的病历数据"""


class MedicalQAEngine:
    """Q&A engine for medical questions based on extracted entities."""

    def __init__(self, api_base_url: str = None):
        api_base_url = api_base_url or f"http://{config.API_HOST}:{config.API_PORT}/v1"
        self.client = OpenAI(base_url=api_base_url, api_key="local")

    def _build_context(self, entities: MedicalEntities) -> str:
        """Build context string from extracted entities."""
        parts = []

        if entities.disease_names:
            parts.append(f"疾病诊断：{'、'.join(entities.disease_names)}")

        if entities.symptoms:
            parts.append(f"临床症状：{'、'.join(entities.symptoms)}")

        if entities.test_indicators:
            indicators = []
            for ti in entities.test_indicators:
                val_str = f"{ti.value}{ti.unit}" if ti.value else ""
                ref_str = f"（正常范围：{ti.normal_range}）" if ti.normal_range else ""
                indicators.append(f"{ti.name}: {val_str}{ref_str}")
            parts.append(f"检查指标：{'；'.join(indicators)}")

        if entities.treatment_plans:
            parts.append(f"治疗方案：{'、'.join(entities.treatment_plans)}")

        if entities.medication_info:
            meds = []
            for m in entities.medication_info:
                med_str = m.name
                if m.dosage or m.frequency:
                    med_str += f" {m.dosage} {m.frequency}".strip()
                if m.route:
                    med_str += f"（{m.route}）"
                meds.append(med_str)
            parts.append(f"用药信息：{'；'.join(meds)}")

        return "\n".join(parts)

    def answer(
        self,
        question: str,
        entities: MedicalEntities,
        original_text: str = "",
        conversation_history: List[dict] = None,
    ) -> str:
        """Answer a medical question with context from extracted entities."""
        context = self._build_context(entities)

        messages = []
        history = conversation_history or []

        if not history:
            messages.append({"role": "system", "content": QA_SYSTEM_PROMPT})
            messages.append({
                "role": "system",
                "content": f"以下是患者的病历分析结果：\n\n{context}"
            })
            if original_text:
                messages.append({
                    "role": "system",
                    "content": f"原始病历文本：\n{original_text[:2000]}"
                })
        else:
            messages.extend(history)

        messages.append({"role": "user", "content": question})

        response = self.client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=messages,
            temperature=0.3,
            max_tokens=2048,
        )

        answer = response.choices[0].message.content
        return answer

    def answer_stream(
        self,
        question: str,
        entities: MedicalEntities,
        original_text: str = "",
    ) -> Generator[str, None, None]:
        """Streaming answer to a medical question."""
        context = self._build_context(entities)
        messages = [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "system", "content": f"以下是患者的病历分析结果：\n\n{context}"},
        ]
        if original_text:
            messages.append({
                "role": "system",
                "content": f"原始病历文本：\n{original_text[:2000]}"
            })
        messages.append({"role": "user", "content": question})

        stream = self.client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=messages,
            temperature=0.3,
            max_tokens=2048,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
