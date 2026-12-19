"""Prompt template base class and the four medical extraction strategies."""

from abc import ABC, abstractmethod
from typing import Dict, List


class PromptTemplate(ABC):
    """Base class for medical extraction prompt templates."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    @abstractmethod
    def build_system_prompt(self) -> str:
        """Return the system prompt for the model."""

    @abstractmethod
    def build_user_prompt(self, medical_text: str) -> str:
        """Build the user prompt with the medical text to analyze."""

    def build_messages(self, medical_text: str) -> List[dict]:
        """Return full messages list for the chat API."""
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": self.build_user_prompt(medical_text)},
        ]

    def __repr__(self):
        return f"PromptTemplate({self.name})"


# ============================================================
# Shared format specification
# ============================================================

_SHARED_FORMAT = """输出格式（严格JSON，key名必须英文）：
{
  "disease_names": ["疾病1", "疾病2"],
  "symptoms": ["症状1", "症状2"],
  "test_indicators": [
    {"name": "指标名", "value": "数值", "unit": "单位", "normal_range": "参考范围"}
  ],
  "treatment_plans": ["方案1", "方案2"],
  "medication_info": [
    {"name": "药名", "dosage": "剂量", "frequency": "频次", "duration": "疗程", "route": "途径"}
  ]
}
无对应信息时填空数组 []。禁止用中文key，禁止把数组写成对象，禁止输出任何文字、分析或markdown代码块。"""

_SHARED_EXAMPLE1 = """示例1：
医疗文本："患者，男，65岁，因'反复胸闷、气短3天'入院。既往有高血压病史10年。入院血压160/95mmHg，心率88次/分。诊断为冠心病、高血压病2级。给予阿司匹林肠溶片100mg qd、阿托伐他汀钙片20mg qn治疗。"
输出：{"disease_names":["冠心病","高血压病2级"],"symptoms":["胸闷","气短"],"test_indicators":[{"name":"血压","value":"160/95","unit":"mmHg","normal_range":"<140/90"},{"name":"心率","value":"88","unit":"次/分","normal_range":"60-100"}],"treatment_plans":["药物治疗","降压治疗"],"medication_info":[{"name":"阿司匹林肠溶片","dosage":"100mg","frequency":"qd","duration":"","route":"口服"},{"name":"阿托伐他汀钙片","dosage":"20mg","frequency":"qn","duration":"","route":"口服"}]}"""

_SHARED_EXAMPLE2 = """示例2：
医疗文本："患者，女，58岁，因'多饮、多尿、体重下降2月'就诊。查空腹血糖9.8mmol/L，餐后2h血糖15.2mmol/L，糖化血红蛋白8.5%。诊断为2型糖尿病。建议：糖尿病饮食控制、二甲双胍片0.5g bid口服、定期监测血糖、适当运动。"
输出：{"disease_names":["2型糖尿病"],"symptoms":["多饮","多尿","体重下降"],"test_indicators":[{"name":"空腹血糖","value":"9.8","unit":"mmol/L","normal_range":"3.9-6.1"},{"name":"餐后2h血糖","value":"15.2","unit":"mmol/L","normal_range":"<7.8"},{"name":"糖化血红蛋白","value":"8.5","unit":"%","normal_range":"4.0-6.0"}],"treatment_plans":["饮食控制","血糖监测","运动疗法"],"medication_info":[{"name":"二甲双胍片","dosage":"0.5g","frequency":"bid","duration":"","route":"口服"}]}"""

_SHARED_RULES = """请参照以上示例的格式和抽取逻辑，从以下医疗文本中提取结构化信息，直接输出JSON："""


# ============================================================
# Template 1: Zero-Shot
# ============================================================

ZERO_SHOT_SYSTEM = f"""你是一名医学信息提取专家。从医疗文本中提取结构化信息，直接输出JSON。

{_SHARED_FORMAT}"""

ZERO_SHOT_USER = f"""{_SHARED_EXAMPLE1}

{_SHARED_EXAMPLE2}

{_SHARED_RULES}
{{text}}"""


class ZeroShotTemplate(PromptTemplate):
    def __init__(self):
        super().__init__(
            name="zero-shot",
            description="零样本直接抽取：提供格式规范和两个完整示例，引导模型直接输出结构化JSON",
        )

    def build_system_prompt(self) -> str:
        return ZERO_SHOT_SYSTEM

    def build_user_prompt(self, medical_text: str) -> str:
        return ZERO_SHOT_USER.replace("{text}", medical_text)


# ============================================================
# Template 2: Few-Shot
# ============================================================

FEW_SHOT_SYSTEM = f"""你是一名经验丰富的医学信息提取专家。从医疗文本中提取结构化信息，直接输出JSON。

{_SHARED_FORMAT}"""

FEW_SHOT_USER = f"""请参照以下示例中的抽取格式和逻辑：

{_SHARED_EXAMPLE1}

{_SHARED_EXAMPLE2}

{_SHARED_RULES}
{{text}}"""


class FewShotTemplate(PromptTemplate):
    def __init__(self):
        super().__init__(
            name="few-shot",
            description="少样本示例学习：提供两个完整的带标注示例，引导模型模仿输出格式和抽取逻辑",
        )

    def build_system_prompt(self) -> str:
        return FEW_SHOT_SYSTEM

    def build_user_prompt(self, medical_text: str) -> str:
        return FEW_SHOT_USER.replace("{text}", medical_text)


# ============================================================
# Template 3: Chain-of-Thought
# ============================================================

COT_SYSTEM = f"""你是一名资深临床医学专家。请系统性分析医疗文本，确保覆盖疾病、症状、检查、治疗、用药五个维度。直接输出JSON。

{_SHARED_FORMAT}"""

COT_USER = f"""请参照以下示例格式，从以下医疗文本中提取信息并直接输出JSON：

{_SHARED_EXAMPLE1}

{_SHARED_EXAMPLE2}

{_SHARED_RULES}
{{text}}"""


class ChainOfThoughtTemplate(PromptTemplate):
    def __init__(self):
        super().__init__(
            name="chain-of-thought",
            description="思维链系统分析：覆盖疾病→症状→指标→治疗→用药五个维度，参考两个示例进行结构化信息提取",
        )

    def build_system_prompt(self) -> str:
        return COT_SYSTEM

    def build_user_prompt(self, medical_text: str) -> str:
        return COT_USER.replace("{text}", medical_text)


# ============================================================
# Template 4: Role-Play
# ============================================================

ROLE_PLAY_SYSTEM = f"""你是一位在三甲医院工作20年的主任医师，正在为住院医师审核电子病历。请提取完整准确的临床信息，直接输出JSON。

{_SHARED_FORMAT}"""

ROLE_PLAY_USER = f"""请审核以下病历并提取关键信息，参照示例格式直接输出JSON：

{_SHARED_EXAMPLE1}

{_SHARED_EXAMPLE2}

{_SHARED_RULES}
{{text}}"""


class RolePlayTemplate(PromptTemplate):
    def __init__(self):
        super().__init__(
            name="role-play",
            description="角色扮演：模拟资深主任医师审核病历，参照两个标准示例进行专业结构化信息提取",
        )

    def build_system_prompt(self) -> str:
        return ROLE_PLAY_SYSTEM

    def build_user_prompt(self, medical_text: str) -> str:
        return ROLE_PLAY_USER.replace("{text}", medical_text)


# ============================================================
# Template Registry
# ============================================================

TEMPLATES: Dict[str, PromptTemplate] = {
    "zero-shot": ZeroShotTemplate(),
    "few-shot": FewShotTemplate(),
    "chain-of-thought": ChainOfThoughtTemplate(),
    "role-play": RolePlayTemplate(),
}


def get_template(name: str) -> PromptTemplate:
    """Get a prompt template by name."""
    if name not in TEMPLATES:
        raise ValueError(f"Unknown template: {name}. Available: {list(TEMPLATES.keys())}")
    return TEMPLATES[name]


def list_templates() -> List[dict]:
    """List all available prompt templates with descriptions."""
    return [
        {"name": t.name, "description": t.description}
        for t in TEMPLATES.values()
    ]
