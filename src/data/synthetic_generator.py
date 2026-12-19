"""Synthetic medical text dataset generator.

Generates 320+ medical text samples with ground-truth annotations across 3 document types.
Uses DISEASE PROFILES to ensure medical consistency: each disease maps to its own
symptoms, test indicators, treatments, and medications — no random mismatches.
"""

import json
import os
import random
from typing import Dict, List, Tuple

import config

# ============================================================
# Disease Profiles: 30+ diseases, each with matching
# symptoms / tests / treatments / medications
# ============================================================

DISEASE_PROFILES = {
    "原发性高血压": {
        "category": "心血管",
        "aliases": ["高血压病", "高血压"],
        "symptoms": ["头痛", "头晕", "耳鸣", "心悸", "眼花"],
        "test_indicators": [
            {"name": "血压", "value": "165/98", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "88", "unit": "次/分", "normal_range": "60-100"},
            {"name": "心电图", "value": "左室高电压", "unit": "", "normal_range": "正常心电图"},
            {"name": "总胆固醇", "value": "5.8", "unit": "mmol/L", "normal_range": "<5.2"},
        ],
        "treatments": ["降压治疗", "低盐低脂饮食", "定期监测血压", "运动疗法", "药物治疗"],
        "medications": [
            {"name": "硝苯地平控释片", "dosage": "30mg", "frequency": "qd", "route": "口服"},
            {"name": "厄贝沙坦片", "dosage": "150mg", "frequency": "qd", "route": "口服"},
            {"name": "美托洛尔缓释片", "dosage": "47.5mg", "frequency": "qd", "route": "口服"},
            {"name": "氨氯地平片", "dosage": "5mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "冠状动脉粥样硬化性心脏病": {
        "category": "心血管",
        "aliases": ["冠心病", "冠状动脉性心脏病"],
        "symptoms": ["胸闷", "胸痛", "心悸", "气短", "乏力"],
        "test_indicators": [
            {"name": "血压", "value": "145/92", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "78", "unit": "次/分", "normal_range": "60-100"},
            {"name": "心电图", "value": "ST-T改变", "unit": "", "normal_range": "正常心电图"},
            {"name": "总胆固醇", "value": "6.2", "unit": "mmol/L", "normal_range": "<5.2"},
            {"name": "低密度脂蛋白", "value": "4.1", "unit": "mmol/L", "normal_range": "<3.4"},
        ],
        "treatments": ["药物治疗", "抗血小板治疗", "调脂治疗", "扩冠治疗", "低盐低脂饮食", "定期复查心电图"],
        "medications": [
            {"name": "阿司匹林肠溶片", "dosage": "100mg", "frequency": "qd", "route": "口服"},
            {"name": "阿托伐他汀钙片", "dosage": "20mg", "frequency": "qn", "route": "口服"},
            {"name": "硝酸异山梨酯片", "dosage": "5mg", "frequency": "tid", "route": "口服"},
            {"name": "氯吡格雷片", "dosage": "75mg", "frequency": "qd", "route": "口服"},
            {"name": "单硝酸异山梨酯缓释片", "dosage": "30mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "急性心肌梗死": {
        "category": "心血管",
        "aliases": ["心梗", "急性心梗", "心肌梗塞"],
        "symptoms": ["剧烈胸痛", "胸闷", "大汗淋漓", "呼吸困难", "濒死感", "心悸"],
        "test_indicators": [
            {"name": "血压", "value": "100/65", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "105", "unit": "次/分", "normal_range": "60-100"},
            {"name": "心电图", "value": "ST段抬高", "unit": "", "normal_range": "正常心电图"},
            {"name": "肌钙蛋白", "value": "2.5", "unit": "ng/mL", "normal_range": "<0.04"},
        ],
        "treatments": ["急诊PCI手术", "抗血小板治疗", "抗凝治疗", "调脂治疗", "吸氧治疗", "心电监护"],
        "medications": [
            {"name": "阿司匹林肠溶片", "dosage": "300mg", "frequency": "即刻", "route": "口服"},
            {"name": "氯吡格雷片", "dosage": "300mg", "frequency": "即刻", "route": "口服"},
            {"name": "阿托伐他汀钙片", "dosage": "40mg", "frequency": "qn", "route": "口服"},
            {"name": "美托洛尔缓释片", "dosage": "25mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "慢性心力衰竭": {
        "category": "心血管",
        "aliases": ["心衰", "心功能不全", "慢性心功能不全"],
        "symptoms": ["呼吸困难", "下肢水肿", "乏力", "心悸", "夜间阵发性呼吸困难", "端坐呼吸"],
        "test_indicators": [
            {"name": "血压", "value": "110/70", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "96", "unit": "次/分", "normal_range": "60-100"},
            {"name": "心脏彩超", "value": "EF 38%", "unit": "", "normal_range": "结构正常"},
            {"name": "血肌酐", "value": "125", "unit": "μmol/L", "normal_range": "44-133"},
        ],
        "treatments": ["药物治疗", "利尿治疗", "强心治疗", "限盐限水", "定期监测体重", "心脏康复"],
        "medications": [
            {"name": "呋塞米片", "dosage": "20mg", "frequency": "qd", "route": "口服"},
            {"name": "螺内酯片", "dosage": "20mg", "frequency": "qd", "route": "口服"},
            {"name": "美托洛尔缓释片", "dosage": "23.75mg", "frequency": "qd", "route": "口服"},
            {"name": "厄贝沙坦片", "dosage": "75mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "心房颤动": {
        "category": "心血管",
        "aliases": ["房颤"],
        "symptoms": ["心悸", "胸闷", "乏力", "头晕", "脉律不齐"],
        "test_indicators": [
            {"name": "血压", "value": "128/85", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "112", "unit": "次/分", "normal_range": "60-100"},
            {"name": "心电图", "value": "心房颤动", "unit": "", "normal_range": "正常心电图"},
        ],
        "treatments": ["药物治疗", "抗凝治疗", "心率控制", "定期复查心电图", "射频消融评估"],
        "medications": [
            {"name": "美托洛尔缓释片", "dosage": "47.5mg", "frequency": "qd", "route": "口服"},
            {"name": "阿司匹林肠溶片", "dosage": "100mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "2型糖尿病": {
        "category": "内分泌",
        "aliases": ["糖尿病", "非胰岛素依赖型糖尿病"],
        "symptoms": ["多饮", "多尿", "多食", "体重下降", "视物模糊", "乏力"],
        "test_indicators": [
            {"name": "空腹血糖", "value": "9.8", "unit": "mmol/L", "normal_range": "3.9-6.1"},
            {"name": "餐后2h血糖", "value": "15.2", "unit": "mmol/L", "normal_range": "<7.8"},
            {"name": "糖化血红蛋白", "value": "8.5", "unit": "%", "normal_range": "4.0-6.0"},
            {"name": "尿糖", "value": "++", "unit": "", "normal_range": "阴性"},
        ],
        "treatments": ["药物治疗", "饮食控制", "运动疗法", "血糖监测", "糖尿病教育", "定期复查糖化血红蛋白"],
        "medications": [
            {"name": "二甲双胍片", "dosage": "0.5g", "frequency": "bid", "route": "口服"},
            {"name": "格列美脲片", "dosage": "2mg", "frequency": "qd", "route": "口服"},
            {"name": "胰岛素注射液", "dosage": "16U", "frequency": "bid", "route": "皮下注射"},
        ],
    },
    "甲状腺功能亢进症": {
        "category": "内分泌",
        "aliases": ["甲亢", "甲状腺功能亢进"],
        "symptoms": ["心悸", "多汗", "手抖", "消瘦", "易怒", "多食", "突眼"],
        "test_indicators": [
            {"name": "心率", "value": "110", "unit": "次/分", "normal_range": "60-100"},
            {"name": "FT3", "value": "12.5", "unit": "pmol/L", "normal_range": "3.1-6.8"},
            {"name": "FT4", "value": "35.2", "unit": "pmol/L", "normal_range": "12-22"},
            {"name": "TSH", "value": "0.01", "unit": "mIU/L", "normal_range": "0.27-4.2"},
        ],
        "treatments": ["药物治疗", "抗甲亢治疗", "定期复查甲功", "低碘饮食", "β受体阻滞剂辅助治疗"],
        "medications": [
            {"name": "甲巯咪唑片", "dosage": "10mg", "frequency": "tid", "route": "口服"},
            {"name": "美托洛尔缓释片", "dosage": "25mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "高脂血症": {
        "category": "内分泌",
        "aliases": ["血脂异常", "高血脂"],
        "symptoms": ["头晕", "乏力", "无明显不适"],
        "test_indicators": [
            {"name": "总胆固醇", "value": "7.2", "unit": "mmol/L", "normal_range": "<5.2"},
            {"name": "甘油三酯", "value": "3.5", "unit": "mmol/L", "normal_range": "<1.7"},
            {"name": "低密度脂蛋白", "value": "4.8", "unit": "mmol/L", "normal_range": "<3.4"},
            {"name": "高密度脂蛋白", "value": "0.9", "unit": "mmol/L", "normal_range": ">1.0"},
        ],
        "treatments": ["药物治疗", "调脂治疗", "低脂饮食", "运动疗法", "定期复查血脂"],
        "medications": [
            {"name": "阿托伐他汀钙片", "dosage": "20mg", "frequency": "qn", "route": "口服"},
            {"name": "瑞舒伐他汀钙片", "dosage": "10mg", "frequency": "qn", "route": "口服"},
        ],
    },
    "高尿酸血症": {
        "category": "内分泌",
        "aliases": ["痛风", "高尿酸"],
        "symptoms": ["关节疼痛", "关节红肿", "活动受限"],
        "test_indicators": [
            {"name": "尿酸", "value": "560", "unit": "μmol/L", "normal_range": "150-420"},
            {"name": "血肌酐", "value": "95", "unit": "μmol/L", "normal_range": "44-133"},
        ],
        "treatments": ["药物治疗", "降尿酸治疗", "低嘌呤饮食", "多饮水", "避免饮酒", "定期复查尿酸"],
        "medications": [
            {"name": "别嘌醇片", "dosage": "100mg", "frequency": "qd", "route": "口服"},
            {"name": "碳酸钙D3片", "dosage": "600mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "慢性阻塞性肺疾病": {
        "category": "呼吸",
        "aliases": ["COPD", "慢阻肺", "慢性阻塞性肺病"],
        "symptoms": ["咳嗽", "咳痰", "气喘", "呼吸困难", "活动后加重", "胸闷"],
        "test_indicators": [
            {"name": "呼吸频率", "value": "24", "unit": "次/分", "normal_range": "16-20"},
            {"name": "血氧饱和度", "value": "91", "unit": "%", "normal_range": "95-100"},
            {"name": "胸部X线", "value": "肺气肿征", "unit": "", "normal_range": "未见异常"},
            {"name": "白细胞计数", "value": "9.2", "unit": "×10^9/L", "normal_range": "4.0-10.0"},
        ],
        "treatments": ["药物治疗", "平喘治疗", "吸氧治疗", "雾化吸入治疗", "康复训练", "戒烟"],
        "medications": [
            {"name": "沙美特罗替卡松吸入剂", "dosage": "50/250μg", "frequency": "bid", "route": "吸入"},
            {"name": "氨茶碱片", "dosage": "100mg", "frequency": "tid", "route": "口服"},
        ],
    },
    "支气管哮喘": {
        "category": "呼吸",
        "aliases": ["哮喘"],
        "symptoms": ["气喘", "咳嗽", "胸闷", "呼吸困难", "夜间加重", "喉间哮鸣"],
        "test_indicators": [
            {"name": "呼吸频率", "value": "22", "unit": "次/分", "normal_range": "16-20"},
            {"name": "血氧饱和度", "value": "93", "unit": "%", "normal_range": "95-100"},
            {"name": "胸部X线", "value": "肺过度充气", "unit": "", "normal_range": "未见异常"},
        ],
        "treatments": ["药物治疗", "平喘治疗", "雾化吸入治疗", "避免过敏原", "定期随访"],
        "medications": [
            {"name": "沙美特罗替卡松吸入剂", "dosage": "50/250μg", "frequency": "bid", "route": "吸入"},
            {"name": "氨茶碱片", "dosage": "100mg", "frequency": "tid", "route": "口服"},
        ],
    },
    "社区获得性肺炎": {
        "category": "呼吸",
        "aliases": ["肺炎", "肺部感染"],
        "symptoms": ["发热", "咳嗽", "咳黄痰", "胸痛", "呼吸困难", "乏力", "纳差"],
        "test_indicators": [
            {"name": "体温", "value": "38.8", "unit": "℃", "normal_range": "36.0-37.0"},
            {"name": "呼吸频率", "value": "24", "unit": "次/分", "normal_range": "16-20"},
            {"name": "白细胞计数", "value": "14.5", "unit": "×10^9/L", "normal_range": "4.0-10.0"},
            {"name": "胸部X线", "value": "右肺斑片状阴影", "unit": "", "normal_range": "未见异常"},
        ],
        "treatments": ["药物治疗", "抗感染治疗", "对症支持治疗", "休息", "多饮水", "定期复查胸片"],
        "medications": [
            {"name": "头孢呋辛酯片", "dosage": "500mg", "frequency": "bid", "route": "口服"},
            {"name": "左氧氟沙星片", "dosage": "500mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "脑梗死": {
        "category": "神经",
        "aliases": ["脑梗塞", "缺血性脑卒中", "脑血栓", "脑中风"],
        "symptoms": ["肢体麻木", "肢体无力", "口齿不清", "头晕", "头痛", "视物模糊", "面瘫"],
        "test_indicators": [
            {"name": "血压", "value": "170/100", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "82", "unit": "次/分", "normal_range": "60-100"},
            {"name": "头颅CT", "value": "左侧基底节区低密度灶", "unit": "", "normal_range": "未见异常"},
            {"name": "颈动脉彩超", "value": "左侧颈动脉斑块", "unit": "", "normal_range": "内膜光滑"},
        ],
        "treatments": ["药物治疗", "抗血小板治疗", "改善循环治疗", "康复训练", "降压治疗", "言语康复"],
        "medications": [
            {"name": "阿司匹林肠溶片", "dosage": "100mg", "frequency": "qd", "route": "口服"},
            {"name": "氯吡格雷片", "dosage": "75mg", "frequency": "qd", "route": "口服"},
            {"name": "阿托伐他汀钙片", "dosage": "20mg", "frequency": "qn", "route": "口服"},
            {"name": "氨氯地平片", "dosage": "5mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "脑出血": {
        "category": "神经",
        "aliases": ["脑溢血", "出血性脑卒中"],
        "symptoms": ["剧烈头痛", "恶心呕吐", "肢体瘫痪", "意识障碍", "言语不清", "面部麻木"],
        "test_indicators": [
            {"name": "血压", "value": "195/110", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "68", "unit": "次/分", "normal_range": "60-100"},
            {"name": "头颅CT", "value": "右侧基底节区高密度影", "unit": "", "normal_range": "未见异常"},
        ],
        "treatments": ["急诊手术治疗", "降颅压治疗", "降压治疗", "止血治疗", "康复训练", "重症监护"],
        "medications": [
            {"name": "硝苯地平控释片", "dosage": "30mg", "frequency": "qd", "route": "口服"},
            {"name": "厄贝沙坦片", "dosage": "300mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "帕金森病": {
        "category": "神经",
        "aliases": ["震颤麻痹"],
        "symptoms": ["静止性震颤", "运动迟缓", "肌强直", "姿势步态异常", "面部表情减少", "流涎"],
        "test_indicators": [
            {"name": "血压", "value": "120/78", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "72", "unit": "次/分", "normal_range": "60-100"},
        ],
        "treatments": ["药物治疗", "康复训练", "物理治疗", "日常生活能力训练", "定期随访"],
        "medications": [],
    },
    "慢性胃炎": {
        "category": "消化",
        "aliases": ["胃炎", "慢性浅表性胃炎"],
        "symptoms": ["上腹痛", "腹胀", "纳差", "恶心", "反酸", "嗳气"],
        "test_indicators": [
            {"name": "胃镜", "value": "胃黏膜充血水肿", "unit": "", "normal_range": "黏膜光滑"},
            {"name": "幽门螺杆菌", "value": "阳性", "unit": "", "normal_range": "阴性"},
        ],
        "treatments": ["药物治疗", "抑酸治疗", "保护胃黏膜", "饮食调理", "规律作息", "戒烟限酒"],
        "medications": [
            {"name": "奥美拉唑肠溶胶囊", "dosage": "20mg", "frequency": "bid", "route": "口服"},
        ],
    },
    "消化性溃疡": {
        "category": "消化",
        "aliases": ["胃溃疡", "十二指肠溃疡", "消化道溃疡"],
        "symptoms": ["上腹痛", "反酸", "嗳气", "腹胀", "黑便", "呕血"],
        "test_indicators": [
            {"name": "胃镜", "value": "十二指肠球部溃疡", "unit": "", "normal_range": "黏膜光滑"},
            {"name": "幽门螺杆菌", "value": "阳性", "unit": "", "normal_range": "阴性"},
            {"name": "血红蛋白", "value": "95", "unit": "g/L", "normal_range": "120-160"},
        ],
        "treatments": ["药物治疗", "抑酸治疗", "抗HP治疗", "保护胃黏膜", "饮食调理", "定期复查胃镜"],
        "medications": [
            {"name": "奥美拉唑肠溶胶囊", "dosage": "20mg", "frequency": "bid", "route": "口服"},
        ],
    },
    "肝硬化": {
        "category": "消化",
        "aliases": ["肝纤维化", "肝硬化失代偿期"],
        "symptoms": ["腹胀", "乏力", "纳差", "黄疸", "下肢水肿", "腹水"],
        "test_indicators": [
            {"name": "谷丙转氨酶", "value": "85", "unit": "U/L", "normal_range": "0-40"},
            {"name": "谷草转氨酶", "value": "72", "unit": "U/L", "normal_range": "0-40"},
            {"name": "总胆红素", "value": "42", "unit": "μmol/L", "normal_range": "3.4-17.1"},
            {"name": "白蛋白", "value": "28", "unit": "g/L", "normal_range": "35-55"},
        ],
        "treatments": ["药物治疗", "保肝治疗", "利尿治疗", "饮食控制", "限制钠盐", "戒酒", "定期复查肝功能"],
        "medications": [
            {"name": "呋塞米片", "dosage": "40mg", "frequency": "qd", "route": "口服"},
            {"name": "螺内酯片", "dosage": "20mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "脂肪肝": {
        "category": "消化",
        "aliases": ["非酒精性脂肪肝", "脂肪性肝病"],
        "symptoms": ["乏力", "右上腹不适", "无明显不适", "纳差"],
        "test_indicators": [
            {"name": "谷丙转氨酶", "value": "62", "unit": "U/L", "normal_range": "0-40"},
            {"name": "谷草转氨酶", "value": "48", "unit": "U/L", "normal_range": "0-40"},
            {"name": "总胆固醇", "value": "6.0", "unit": "mmol/L", "normal_range": "<5.2"},
            {"name": "甘油三酯", "value": "2.8", "unit": "mmol/L", "normal_range": "<1.7"},
        ],
        "treatments": ["饮食控制", "运动疗法", "保肝治疗", "调脂治疗", "戒酒", "定期复查肝功能及B超"],
        "medications": [
            {"name": "阿托伐他汀钙片", "dosage": "10mg", "frequency": "qn", "route": "口服"},
        ],
    },
    "慢性肾衰竭": {
        "category": "肾脏",
        "aliases": ["慢性肾功能不全", "肾衰", "慢性肾脏病"],
        "symptoms": ["乏力", "纳差", "下肢水肿", "恶心", "皮肤瘙痒", "夜尿增多"],
        "test_indicators": [
            {"name": "血肌酐", "value": "385", "unit": "μmol/L", "normal_range": "44-133"},
            {"name": "尿素氮", "value": "18.5", "unit": "mmol/L", "normal_range": "3.2-7.1"},
            {"name": "血红蛋白", "value": "85", "unit": "g/L", "normal_range": "120-160"},
            {"name": "尿酸", "value": "520", "unit": "μmol/L", "normal_range": "150-420"},
        ],
        "treatments": ["药物治疗", "饮食控制", "控制血压", "纠正贫血", "利尿治疗", "定期血液透析评估"],
        "medications": [
            {"name": "呋塞米片", "dosage": "20mg", "frequency": "bid", "route": "口服"},
            {"name": "碳酸钙D3片", "dosage": "600mg", "frequency": "qd", "route": "口服"},
            {"name": "硝苯地平控释片", "dosage": "30mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "糖尿病肾病": {
        "category": "肾脏",
        "aliases": ["DN", "糖尿病性肾病"],
        "symptoms": ["下肢水肿", "乏力", "泡沫尿", "视物模糊", "纳差"],
        "test_indicators": [
            {"name": "空腹血糖", "value": "10.5", "unit": "mmol/L", "normal_range": "3.9-6.1"},
            {"name": "糖化血红蛋白", "value": "9.2", "unit": "%", "normal_range": "4.0-6.0"},
            {"name": "血肌酐", "value": "220", "unit": "μmol/L", "normal_range": "44-133"},
            {"name": "尿蛋白", "value": "+++", "unit": "", "normal_range": "阴性"},
            {"name": "尿素氮", "value": "12.5", "unit": "mmol/L", "normal_range": "3.2-7.1"},
        ],
        "treatments": ["药物治疗", "血糖控制", "降压治疗", "饮食控制", "限制蛋白质摄入", "定期监测肾功能"],
        "medications": [
            {"name": "二甲双胍片", "dosage": "0.25g", "frequency": "bid", "route": "口服"},
            {"name": "胰岛素注射液", "dosage": "20U", "frequency": "bid", "route": "皮下注射"},
            {"name": "厄贝沙坦片", "dosage": "150mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "缺铁性贫血": {
        "category": "血液",
        "aliases": ["贫血", "营养不良性贫血"],
        "symptoms": ["头晕", "乏力", "面色苍白", "心悸", "纳差", "脱发"],
        "test_indicators": [
            {"name": "血红蛋白", "value": "78", "unit": "g/L", "normal_range": "120-160"},
            {"name": "红细胞计数", "value": "3.2", "unit": "×10^12/L", "normal_range": "4.0-5.5"},
            {"name": "血清铁", "value": "5.2", "unit": "μmol/L", "normal_range": "11-30"},
        ],
        "treatments": ["补铁治疗", "饮食调理", "病因治疗", "定期复查血常规"],
        "medications": [],
    },
    "腰椎间盘突出症": {
        "category": "骨科",
        "aliases": ["腰椎间盘突出", "腰突症"],
        "symptoms": ["腰痛", "下肢放射痛", "下肢麻木", "活动受限", "间歇性跛行"],
        "test_indicators": [
            {"name": "腰椎MRI", "value": "L4-5椎间盘突出", "unit": "", "normal_range": "未见异常"},
            {"name": "直腿抬高试验", "value": "阳性30°", "unit": "", "normal_range": "阴性"},
        ],
        "treatments": ["保守治疗", "物理治疗", "药物治疗", "康复训练", "避免久坐", "必要时手术治疗"],
        "medications": [
            {"name": "碳酸钙D3片", "dosage": "600mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "类风湿关节炎": {
        "category": "免疫",
        "aliases": ["类风湿", "RA"],
        "symptoms": ["关节疼痛", "关节肿胀", "晨僵", "活动受限", "乏力", "低热"],
        "test_indicators": [
            {"name": "类风湿因子", "value": "85", "unit": "IU/mL", "normal_range": "<20"},
            {"name": "血沉", "value": "45", "unit": "mm/h", "normal_range": "0-20"},
            {"name": "白细胞计数", "value": "8.5", "unit": "×10^9/L", "normal_range": "4.0-10.0"},
        ],
        "treatments": ["药物治疗", "抗风湿治疗", "物理治疗", "康复训练", "定期复查"],
        "medications": [
            {"name": "碳酸钙D3片", "dosage": "600mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "甲状腺功能减退症": {
        "category": "内分泌",
        "aliases": ["甲减", "甲状腺功能低下"],
        "symptoms": ["乏力", "畏寒", "体重增加", "记忆力减退", "便秘", "皮肤干燥", "脱发"],
        "test_indicators": [
            {"name": "FT3", "value": "2.1", "unit": "pmol/L", "normal_range": "3.1-6.8"},
            {"name": "FT4", "value": "6.5", "unit": "pmol/L", "normal_range": "12-22"},
            {"name": "TSH", "value": "25.0", "unit": "mIU/L", "normal_range": "0.27-4.2"},
        ],
        "treatments": ["药物治疗", "甲状腺激素替代治疗", "定期复查甲功", "合理饮食"],
        "medications": [
            {"name": "左甲状腺素钠片", "dosage": "50μg", "frequency": "qd", "route": "口服"},
        ],
    },
    "失眠症": {
        "category": "精神",
        "aliases": ["失眠", "睡眠障碍"],
        "symptoms": ["入睡困难", "早醒", "多梦", "白天困倦", "注意力不集中", "焦虑"],
        "test_indicators": [
            {"name": "血压", "value": "135/88", "unit": "mmHg", "normal_range": "<140/90"},
            {"name": "心率", "value": "85", "unit": "次/分", "normal_range": "60-100"},
        ],
        "treatments": ["药物治疗", "心理治疗", "睡眠卫生教育", "规律作息", "放松训练"],
        "medications": [],  # No standard chronic meds; treatment is mostly behavioral
    },
    "慢性乙型肝炎": {
        "category": "消化",
        "aliases": ["乙肝", "慢性乙肝", "CHB"],
        "symptoms": ["乏力", "纳差", "肝区不适", "黄疸", "恶心"],
        "test_indicators": [
            {"name": "谷丙转氨酶", "value": "120", "unit": "U/L", "normal_range": "0-40"},
            {"name": "谷草转氨酶", "value": "95", "unit": "U/L", "normal_range": "0-40"},
            {"name": "总胆红素", "value": "28", "unit": "μmol/L", "normal_range": "3.4-17.1"},
            {"name": "乙肝表面抗原", "value": "阳性", "unit": "", "normal_range": "阴性"},
            {"name": "HBV-DNA", "value": "5.6×10^5", "unit": "IU/mL", "normal_range": "<100"},
        ],
        "treatments": ["药物治疗", "抗病毒治疗", "保肝治疗", "定期复查肝功能和HBV-DNA", "戒酒"],
        "medications": [],  # Antiviral therapy
    },
    "骨质疏松症": {
        "category": "骨科",
        "aliases": ["骨质疏松", "骨量减少"],
        "symptoms": ["骨骼疼痛", "身高变矮", "驼背", "易骨折", "乏力"],
        "test_indicators": [
            {"name": "骨密度T值", "value": "-2.8", "unit": "", "normal_range": ">-1.0"},
            {"name": "血钙", "value": "2.15", "unit": "mmol/L", "normal_range": "2.1-2.6"},
        ],
        "treatments": ["药物治疗", "补充钙剂和维生素D", "运动疗法", "防跌倒", "定期复查骨密度"],
        "medications": [
            {"name": "碳酸钙D3片", "dosage": "600mg", "frequency": "qd", "route": "口服"},
        ],
    },
    "过敏性鼻炎": {
        "category": "耳鼻喉",
        "aliases": ["变应性鼻炎", "鼻炎"],
        "symptoms": ["鼻塞", "流涕", "打喷嚏", "鼻痒", "眼痒", "嗅觉减退"],
        "test_indicators": [
            {"name": "过敏原检测", "value": "尘螨阳性", "unit": "", "normal_range": "阴性"},
        ],
        "treatments": ["药物治疗", "避免过敏原", "鼻腔冲洗", "脱敏治疗"],
        "medications": [],
    },
    "泌尿系感染": {
        "category": "泌尿",
        "aliases": ["尿路感染", "UTI"],
        "symptoms": ["尿频", "尿急", "尿痛", "发热", "腰痛", "下腹不适"],
        "test_indicators": [
            {"name": "体温", "value": "38.2", "unit": "℃", "normal_range": "36.0-37.0"},
            {"name": "白细胞计数", "value": "13.2", "unit": "×10^9/L", "normal_range": "4.0-10.0"},
            {"name": "尿白细胞", "value": "+++", "unit": "", "normal_range": "阴性"},
            {"name": "尿细菌", "value": "阳性", "unit": "", "normal_range": "阴性"},
        ],
        "treatments": ["药物治疗", "抗感染治疗", "多饮水", "注意个人卫生", "定期复查尿常规"],
        "medications": [
            {"name": "左氧氟沙星片", "dosage": "500mg", "frequency": "qd", "route": "口服"},
        ],
    },
}

# ============================================================
# Text Templates
# ============================================================

OUTPATIENT_TEMPLATES = [
    """患者，{gender}，{age}岁，因"{symptom1}、{symptom2}{duration}"来院就诊。
既往史：{history}。
查体：{physical_exam}。
辅助检查：{lab_results}。
初步诊断：{diagnosis}。
处理意见：{treatment}。""",

    """主诉：{symptom1}、{symptom2}{duration}。
现病史：患者于{duration}前无明显诱因出现{symptom1}，伴{symptom2}，{extra_symptoms}。{history_detail}
查体：T {temp}℃，P {pulse}次/分，R {rr}次/分，BP {bp}mmHg。
{lab_results_short}
诊断：{diagnosis}。
治疗计划：{treatment}。""",

    """就诊时间：2024年{month}月{day}日
主诉：{symptom1}{duration}
现病史：{history_detail}
既往史：{history}
体格检查：{physical_exam}
辅助检查结果：{lab_results}
诊断：{diagnosis}
治疗方案：{treatment}
医师签名：王医师""",
]

DISCHARGE_TEMPLATES = [
    """出院小结

住院号：{hospital_id}
姓名：{name}
性别：{gender}
年龄：{age}岁
入院日期：{admit_date}
出院日期：{discharge_date}
住院天数：{los}天

入院情况：患者因"{symptom1}、{symptom2}{duration}"入院。{history}
入院诊断：{diagnosis}

住院经过：入院后完善相关检查，{lab_summary}。给予{inpatient_treatment}治疗。

出院诊断：{diagnosis}

出院情况：经治疗后患者{outcome_status}。查体：{physical_exam}。

出院医嘱：
{discharge_orders}

出院带药：
{discharge_meds}

医师签名：李主任医师""",

    """出院小结

患者{gender}，{age}岁，因"{symptom1}{duration}"于{admit_date}入院。
既往有{history}病史。

入院后查：{lab_summary}

主要诊断：
{disease_list}

治疗经过：
住院期间给予{treatment_detail}等综合治疗。

出院时情况：
患者{symptom1}{improvement_desc}，{outcome_detail}。

出院用药指导：
{discharge_meds}

随访建议：
{follow_up}

住院医师：张医师""",
]

LAB_REPORT_TEMPLATES = [
    """检验报告单

报告号：{report_id}
姓名：{name}
性别：{gender}
年龄：{age}岁
送检科室：{department}
送检医师：{doctor}
标本类型：{sample_type}
采样时间：{sample_time}
报告时间：{report_time}

检验项目及结果：
{lab_items}

备注：{note}
检验者：赵检验师
审核者：孙主任检验师""",

    """{department}检验报告

患者信息：{gender}，{age}岁
临床诊断：{diagnosis}

检验结果：
{lab_items}

结论：{conclusion}

报告日期：{report_time}
报告医师：{doctor}""",
]

# ============================================================
# Helper functions
# ============================================================

def _rand_item(items):
    return random.choice(items) if items else ""


def _rand_int(a, b):
    return random.randint(a, b)


def _rand_float(a, b, precision=1):
    return round(random.uniform(a, b), precision)


# ============================================================
# Generator class
# ============================================================

class SyntheticMedicalDataGenerator:
    """Generate synthetic medical dataset using disease profiles for consistency."""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.samples: List[dict] = []
        self.disease_names = list(DISEASE_PROFILES.keys())
        # Shuffle once for reproducibility
        self._shuffled_diseases = list(self.disease_names)
        random.shuffle(self._shuffled_diseases)
        self._disease_index = 0

    def _gen_person(self):
        gender = random.choice(["男", "女"])
        age = random.choice([38, 42, 48, 52, 55, 58, 62, 65, 68, 70, 72, 75, 78])
        surname = random.choice("张王李赵刘陈杨黄周吴")
        if gender == "男":
            given = random.choice(["伟", "强", "军", "建国", "志明", "文斌", "海峰", "国华", "志强"])
        else:
            given = random.choice(["芳", "秀英", "丽华", "敏", "静", "玉兰", "晓红", "桂英", "淑芬"])
        return gender, age, surname + given

    def _pick_disease(self) -> dict:
        """Pick a disease profile, cycling through all 30+ to ensure coverage."""
        name = self._shuffled_diseases[self._disease_index % len(self._shuffled_diseases)]
        self._disease_index += 1
        profile = DISEASE_PROFILES[name].copy()
        profile["name"] = name
        return profile

    def _gen_symptoms_from_profile(self, profile: dict, n: int = None) -> List[str]:
        """Get symptoms from the disease profile (always medically consistent)."""
        pool = profile["symptoms"]
        if len(pool) == 0:
            return ["不适"]
        max_n = min(5, len(pool))
        min_n = min(2, len(pool))
        n = n or random.randint(min_n, max_n)
        n = min(n, len(pool))
        n = max(n, 1)
        return random.sample(pool, n)

    def _gen_test_indicators_from_profile(self, profile: dict, n: int = None) -> List[dict]:
        """Get test indicators from the disease profile, with randomized abnormal values."""
        pool = profile["test_indicators"]
        if len(pool) == 0:
            return []
        max_n = min(7, len(pool))
        min_n = min(1, len(pool))
        n = n or random.randint(min_n, max_n)
        n = min(n, len(pool))
        n = max(n, 1)
        selected = random.sample(pool, n)
        results = []
        for t in selected:
            val = t["value"]
            # Randomize numeric values within ±15% for variety
            try:
                numeric = float(val.replace("<", "").replace(">", "").split("/")[0])
                variation = random.uniform(0.85, 1.15)
                new_val = round(numeric * variation, 1)
                val = str(new_val)
                if "/" in t["value"]:  # e.g., "165/98" for BP
                    parts = t["value"].split("/")
                    lower = round(float(parts[1].replace("<", "").replace(">", "")) * random.uniform(0.85, 1.15), 0)
                    val = f"{new_val}/{int(lower)}"
            except (ValueError, IndexError):
                pass  # Keep original value for non-numeric items

            results.append({
                "name": t["name"],
                "value": val,
                "unit": t["unit"],
                "normal_range": t["normal_range"],
            })
        return results

    def _gen_treatments_from_profile(self, profile: dict, n: int = None) -> List[str]:
        """Get treatments from the disease profile."""
        pool = profile["treatments"]
        if len(pool) == 0:
            return ["定期复查"]
        max_n = min(6, len(pool))
        min_n = min(3, len(pool))
        n = n or random.randint(min_n, max_n)
        n = min(n, len(pool))
        n = max(n, 1)
        return random.sample(pool, n)

    def _gen_medications_from_profile(self, profile: dict, n: int = None) -> List[dict]:
        """Get medications from the disease profile."""
        pool = profile["medications"]
        if not pool:
            return []
        n = n or random.randint(1, min(4, len(pool)))
        n = min(n, len(pool))
        selected = random.sample(pool, n)
        meds = []
        for m in selected:
            meds.append({
                "name": m["name"],
                "dosage": m["dosage"],
                "frequency": m["frequency"],
                "duration": random.choice(["", "长期", "2周", "1个月", "3个月", "遵医嘱"]),
                "route": m["route"],
            })
        return meds

    # ---- Document generators ----

    def generate_outpatient(self) -> Tuple[str, dict]:
        gender, age, name = self._gen_person()
        profile = self._pick_disease()

        # For comorbidities (20% chance), pick a second disease
        if random.random() < 0.2:
            profile2 = self._pick_disease()
            diseases = [profile, profile2]
        else:
            diseases = [profile]

        # Gather from primary profile
        symptoms = self._gen_symptoms_from_profile(profile)
        test_indicators = self._gen_test_indicators_from_profile(profile)
        treatments = self._gen_treatments_from_profile(profile)
        medications = self._gen_medications_from_profile(profile)

        disease_names = [d["name"] for d in diseases]

        history_disease = random.choice(diseases)
        history = f"有{history_disease['name']}病史{random.randint(3, 15)}年"

        duration = random.choice(["1周", "3天", "2周", "1个月", "5天", "10天", "2天"])

        bp_ind = next((t for t in test_indicators if t["name"] == "血压"), None)
        hr_ind = next((t for t in test_indicators if t["name"] == "心率"), None)
        tg_ind = next((t for t in test_indicators if t["name"] == "体温"), None)

        bp_val = bp_ind["value"] if bp_ind else f"{_rand_int(110, 165)}/{_rand_int(68, 100)}"
        hr_val = hr_ind["value"] if hr_ind else str(_rand_int(65, 105))
        tg_val = tg_ind["value"] if tg_ind else f"{_rand_float(36.0, 38.5)}"

        # Select extra symptoms from the disease's pool (different from main symptoms)
        extra_pool = [s for s in profile["symptoms"] if s not in symptoms[:2]]
        extra_symptoms = "、".join(random.sample(extra_pool, min(2, len(extra_pool)))) if extra_pool else ""

        lab_short = "、".join(
            f"{ti['name']}:{ti['value']}{ti['unit']}" for ti in test_indicators[:4]
        )
        lab_full = "\n".join(
            f"  {ti['name']}: {ti['value']}{ti['unit']} (正常范围: {ti['normal_range']})"
            for ti in test_indicators
        )

        diagnosis_text = "、".join(f"{i+1}.{d['name']}" for i, d in enumerate(diseases))
        treatment_text = "、".join(treatments[:5])
        med_parts = []
        for i, m in enumerate(medications):
            med_parts.append(f"{i+1}.{m['name']} {m['dosage']} {m['frequency']} {m['route']}")
        med_text = "；".join(med_parts) if med_parts else "暂无长期用药"

        physical = f"BP {bp_val}mmHg，HR {hr_val}次/分，T {tg_val}℃"

        history_detail = (
            f"患者既往{history}，未规律治疗。"
            if random.random() < 0.4
            else f"患者{history}，平素控制尚可。"
        )

        template = random.choice(OUTPATIENT_TEMPLATES)
        text = template.format(
            gender=gender, age=age,
            symptom1=symptoms[0] if len(symptoms) > 0 else "不适",
            symptom2=symptoms[1] if len(symptoms) > 1 else "",
            duration=duration,
            history=history,
            physical_exam=physical,
            lab_results=lab_full,
            lab_results_short=lab_short,
            diagnosis=diagnosis_text,
            treatment=f"1.药物治疗：{med_text}；2.{treatment_text}",

            extra_symptoms=extra_symptoms,
            history_detail=history_detail,
            temp=tg_val, pulse=hr_val, rr=_rand_int(16, 24), bp=bp_val,
            month=_rand_int(1, 12), day=_rand_int(1, 28),
        )

        annotations = {
            "disease_names": disease_names,
            "symptoms": [s for s in symptoms[:5]],
            "test_indicators": test_indicators,
            "treatment_plans": treatments[:5],
            "medication_info": medications,
            "doc_type": "门诊病历摘要",
        }

        return text.strip(), annotations

    def generate_discharge(self) -> Tuple[str, dict]:
        gender, age, name = self._gen_person()
        profile = self._pick_disease()

        if random.random() < 0.2:
            profile2 = self._pick_disease()
            diseases = [profile, profile2]
        else:
            diseases = [profile]

        symptoms = self._gen_symptoms_from_profile(profile)
        test_indicators = self._gen_test_indicators_from_profile(profile)
        treatments = self._gen_treatments_from_profile(profile)
        medications = self._gen_medications_from_profile(profile)

        disease_names = [d["name"] for d in diseases]
        duration = random.choice(["1周", "2周", "3天", "5天", "10天"])

        lab_summary = "、".join(
            f"{ti['name']} {ti['value']}{ti['unit']}" for ti in test_indicators[:5]
        )
        med_lines = []
        for i, m in enumerate(medications):
            med_lines.append(
                f"{i+1}. {m['name']} {m['dosage']} {m['frequency']} {m['route']}"
            )
        med_text = "\n".join(med_lines) if med_lines else "暂无"
        disease_list = "\n".join(f"{i+1}. {d['name']}" for i, d in enumerate(diseases))

        follow_options = [
            f"1.{_rand_int(1,3)}个月后门诊复查{profile['name']}相关指标；\n2.不适随诊",
        ]
        if "血压" in str(treatments) or any("血压" in ti.get("name", "") for ti in test_indicators):
            follow_options.append("1.每日自测血压并记录；\n2.1个月后门诊复查；\n3.不适随诊")
        if "血糖" in str(treatments) or any("血糖" in ti.get("name", "") for ti in test_indicators):
            follow_options.append("1.每日监测血糖并记录；\n2.糖尿病饮食；\n3.1个月后门诊复查糖化血红蛋白；\n4.不适随诊")

        # Generate consistent dates: discharge = admit + LOS
        from datetime import datetime as dt, timedelta
        los = _rand_int(3, 21)
        admit_date = dt(2024, _rand_int(1, 10), _rand_int(1, 25))
        discharge_date = admit_date + timedelta(days=los)
        # Ensure discharge doesn't go beyond Dec 2024
        if discharge_date.year > 2024:
            discharge_date = dt(2024, 12, 28)
            los = (discharge_date - admit_date).days

        template = random.choice(DISCHARGE_TEMPLATES)
        text = template.format(
            hospital_id=f"ZY{_rand_int(10000, 99999)}",
            name=name, gender=gender, age=age,
            admit_date=admit_date.strftime("%Y-%m-%d"),
            discharge_date=discharge_date.strftime("%Y-%m-%d"),
            los=los,
            symptom1=symptoms[0] if symptoms else "不适",
            symptom2=symptoms[1] if len(symptoms) > 1 else "",
            duration=duration,
            history=f"有{disease_names[0]}病史{_rand_int(2, 20)}年",
            diagnosis="、".join(disease_names),
            lab_summary=lab_summary,
            inpatient_treatment="、".join(treatments[:4]),
            outcome_status=random.choice(["症状明显好转", "病情稳定", "症状缓解", "一般情况良好"]),
            physical_exam=f"BP {_rand_int(110,140)}/{_rand_int(70,95)}mmHg，HR {_rand_int(68,96)}次/分",
            discharge_orders=f"1.继续口服药物治疗；\n2.{random.choice(['定期监测血压', '定期监测血糖', '定期复查肝肾功能', '定期复查相关指标'])}；\n3.{random.choice(['低盐低脂饮食', '糖尿病饮食', '适当运动', '戒烟限酒', '合理膳食'])}；",
            discharge_meds=med_text,
            disease_list=disease_list,
            treatment_detail="、".join(treatments),
            improvement_desc=random.choice(["较前明显好转", "明显改善", "基本缓解"]),
            outcome_detail=random.choice(["生命体征平稳，饮食睡眠可", "各项指标较前改善", "一般情况良好"]),
            follow_up=random.choice(follow_options),
        )

        annotations = {
            "disease_names": disease_names,
            "symptoms": symptoms[:5],
            "test_indicators": test_indicators,
            "treatment_plans": treatments[:5],
            "medication_info": medications,
            "doc_type": "出院小结",
        }

        return text.strip(), annotations

    def generate_lab_report(self) -> Tuple[str, dict]:
        gender, age, name = self._gen_person()
        profile = self._pick_disease()
        test_indicators = self._gen_test_indicators_from_profile(
            profile, n=random.randint(5, 10)
        )

        # Lab reports may mention the clinical diagnosis
        disease_name = profile["name"]

        lab_items = "\n".join(
            f"{ti['name']}: {ti['value']} {ti['unit']}  (参考范围: {ti['normal_range']})"
            for ti in test_indicators
        )

        department_map = {
            "心血管": "心内科", "内分泌": "内分泌科", "呼吸": "呼吸内科",
            "神经": "神经内科", "消化": "消化内科", "肾脏": "肾内科",
            "血液": "血液科", "骨科": "骨科", "免疫": "风湿免疫科",
            "精神": "神经内科", "耳鼻喉": "耳鼻喉科", "泌尿": "泌尿外科",
        }
        department = department_map.get(profile.get("category", ""), "内科")

        template = random.choice(LAB_REPORT_TEMPLATES)
        text = template.format(
            report_id=f"BG{_rand_int(100000, 999999)}",
            name=name, gender=gender, age=age,
            department=department,
            doctor=random.choice(["王医师", "李医师", "张医师", "刘医师"]),
            sample_type=random.choice(["静脉血", "动脉血", "尿液", "血清"]),
            sample_time=f"2024-{_rand_int(1,12):02d}-{_rand_int(1,28):02d} {_rand_int(6,10):02d}:{_rand_int(0,5)*10:02d}",
            report_time=f"2024-{_rand_int(1,12):02d}-{_rand_int(1,28):02d} {_rand_int(9,16):02d}:{_rand_int(0,5)*10:02d}",
            lab_items=lab_items,
            note=random.choice(["", "标本合格", "建议复查", "已审核"]),
            diagnosis=disease_name,
            conclusion=f"综合以上检验结果，{'部分指标异常，建议结合临床进一步评估' if random.random() < 0.6 else '各项指标大致正常，建议定期复查'}。",
        )

        # Lab reports have symptoms from the disease (reason for testing)
        related_symptoms = random.sample(
            profile["symptoms"], min(2, len(profile["symptoms"]))
        )

        annotations = {
            "disease_names": [disease_name],
            "symptoms": related_symptoms,
            "test_indicators": test_indicators,
            "treatment_plans": [],
            "medication_info": [],
            "doc_type": "检验报告描述",
        }

        return text.strip(), annotations

    def generate_dataset(self, n_samples: int = None) -> List[dict]:
        """Generate the full dataset, cycling through all disease profiles."""
        n_samples = n_samples or config.SYNTHETIC_SAMPLES

        self.samples = []
        self._disease_index = 0  # Reset for even coverage

        # Distribute across document types
        doc_types = ["门诊病历摘要", "出院小结", "检验报告描述"]
        generators = {
            "门诊病历摘要": self.generate_outpatient,
            "出院小结": self.generate_discharge,
            "检验报告描述": self.generate_lab_report,
        }
        weights = [130, 110, 80]  # approximate distribution

        # Generate in rounds, ensuring each disease is used multiple times
        generated = 0
        round_num = 0
        while generated < n_samples:
            round_num += 1
            doc_type = doc_types[(round_num - 1) % 3]
            remaining = n_samples - generated
            batch = min(5, remaining)  # Small batches to mix types
            for _ in range(batch):
                if generated >= n_samples:
                    break
                text, annotations = generators[doc_type]()
                sample = {
                    "id": f"{doc_type[:2]}_{generated + 1:04d}",
                    "doc_type": doc_type,
                    "text": text,
                    "annotations": annotations,
                }
                self.samples.append(sample)
                generated += 1

        # Don't shuffle — keep order for reproducibility
        return self.samples

    def save_dataset(self, output_dir: str = None):
        """Save dataset to disk."""
        output_dir = output_dir or config.SYNTHETIC_DIR
        os.makedirs(output_dir, exist_ok=True)
        texts_dir = os.path.join(output_dir, "texts")
        os.makedirs(texts_dir, exist_ok=True)

        # Save individual text files
        for sample in self.samples:
            text_path = os.path.join(texts_dir, f"{sample['id']}.txt")
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(sample["text"])

        # Save annotations
        annotations = []
        for sample in self.samples:
            annotations.append({
                "id": sample["id"],
                "doc_type": sample["doc_type"],
                "annotations": sample["annotations"],
            })
        annotations_path = os.path.join(output_dir, "annotations.json")
        with open(annotations_path, "w", encoding="utf-8") as f:
            json.dump(annotations, f, ensure_ascii=False, indent=2)

        # Save full dataset
        dataset_path = os.path.join(output_dir, "dataset.json")
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(self.samples, f, ensure_ascii=False, indent=2)

        # Stats
        type_counts = {}
        disease_counts = {}
        for s in self.samples:
            t = s["doc_type"]
            type_counts[t] = type_counts.get(t, 0) + 1
            for d in s["annotations"]["disease_names"]:
                disease_counts[d] = disease_counts.get(d, 0) + 1

        print(f"Dataset saved: {len(self.samples)} samples to {output_dir}")
        print(f"  Document types: {type_counts}")
        print(f"  Unique diseases: {len(disease_counts)}")
        print(f"  Coverage: each disease appears {min(disease_counts.values())}-{max(disease_counts.values())} times")


if __name__ == "__main__":
    gen = SyntheticMedicalDataGenerator(seed=42)
    gen.generate_dataset(320)
    gen.save_dataset()
