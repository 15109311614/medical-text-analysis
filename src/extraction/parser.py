"""Parse LLM JSON output into structured MedicalEntities with validation and retry logic."""

import json
import re
from typing import Optional

from src.extraction.entities import MedicalEntities, Medication, TestIndicator
from src.utils.logger import setup_logger

logger = setup_logger("extraction.parser")


def extract_json_from_text(text: str) -> Optional[str]:
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if json_match:
        return json_match.group(1).strip()
    brace_start = text.find('{')
    brace_end = text.rfind('}')
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        return text[brace_start:brace_end + 1]
    return None


def _repair_json(text: str) -> str:
    text = re.sub(r',\s*}', '}', text)
    text = re.sub(r',\s*]', ']', text)
    def _quote_bare(m):
        key = m.group(1)
        val = m.group(2).strip()
        if val.startswith('"') or val.startswith('{') or val.startswith('['):
            return m.group(0)
        if val in ('true', 'false', 'null') or re.match(r'^-?\d+(\.\d+)?$', val):
            return m.group(0)
        return f'{key}: "{val}"'
    text = re.sub(r'(?m)("[^"]*")\s*:\s*(.+?)(?=[,}\n\r])', _quote_bare, text)
    text = re.sub(r"(?<!\\)'", '"', text)
    text = re.sub(r'//[^\n]*', '', text)
    return text


def safe_parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    extracted = extract_json_from_text(text)
    if extracted:
        try:
            return json.loads(extracted)
        except json.JSONDecodeError:
            pass
    if extracted:
        repaired = _repair_json(extracted)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass
    repaired_full = _repair_json(text)
    try:
        return json.loads(repaired_full)
    except json.JSONDecodeError:
        pass
    return regex_fallback_extraction(text)


def regex_fallback_extraction(text: str) -> dict:
    result = {
        "disease_names": [], "symptoms": [],
        "test_indicators": [], "treatment_plans": [], "medication_info": [],
    }
    for field in result:
        m = re.search(rf'"{field}"\s*:\s*\[(.*?)\]', text, re.DOTALL)
        if m:
            items = re.findall(r'"([^"]*)"', m.group(1))
            result[field] = [s for s in items if s]
    return result


# ─── Primary parse ─────────────────────────────────────────────

def parse_entities(raw_response: str) -> MedicalEntities:
    raw_response = _strip_think_tags(raw_response)
    data = safe_parse_json(raw_response)
    entities = _build_entities_from_dict(data)

    # Save model's original disease list for strict filtering
    _model_diseases = set(d.strip() for d in entities.disease_names if d and d.strip())

    if _is_empty(entities):
        entities = _cot_aware_extraction(raw_response)
    else:
        after_think = _strip_think_tags(raw_response)
        json_str = extract_json_from_text(after_think) or extract_json_from_text(raw_response)
        if json_str:
            data = safe_parse_json(json_str)
            _remap_chinese_schema(data, entities)
        _cot_regex_extraction(raw_response, entities)
        # Strict mode: only keep diseases explicitly named by the model
        entities.disease_names = [d for d in entities.disease_names if d.strip() in _model_diseases]
        # Dedup & clean for all entity types
        entities.disease_names = _clean_disease_names(entities.disease_names)
        # Remove symptoms that leaked into diseases
        symptom_set = {s.strip() for s in entities.symptoms if s and len(s.strip()) > 1}
        entities.disease_names = [d for d in entities.disease_names if d.strip() not in symptom_set]
        entities.symptoms = [s for s in dict.fromkeys(entities.symptoms)
                             if s and len(s) > 1
                             and not re.match(r'.*(?:未见|无异常|无|正常)$', s)
                             and not any(s == b or s.startswith(b + ' ') or s.startswith(b + '：') or s.startswith(b + ':')
                                        for b in _SYMPTOM_BLACKLIST)
                             and not _LAB_UNIT.search(s)]
        # Dedup test_indicators by name (normalize value: strip spaces)
        _META_KEYS = {"name", "value", "unit", "normal_range", "dosage", "frequency",
                      "duration", "route"}
        seen_ti = set()
        uniq_ti = []
        for ti in entities.test_indicators:
            name = ti.name.strip()
            if name and name.lower() not in _META_KEYS and name not in seen_ti:
                seen_ti.add(name)
                val_str = str(ti.value) if not isinstance(ti.value, str) else ti.value
                ti.value = re.sub(r'\s+', '', val_str.strip()) or val_str.strip()
                uniq_ti.append(ti)
        entities.test_indicators = uniq_ti
        # Filter medications first — non-drug items get moved to treatments
        seen = set(); uniq = []
        for m in entities.medication_info:
            if not _looks_like_drug_name(m.name) and not (m.dosage or m.frequency):
                if m.name.strip() and len(m.name.strip()) > 1:
                    entities.treatment_plans.append(m.name.strip())
                continue
            k = (m.name.strip(), m.dosage.strip())
            if k not in seen and m.name.strip():
                seen.add(k); uniq.append(m)
        entities.medication_info = uniq
        # Now clean treatments (includes items moved from meds)
        entities.treatment_plans = _clean_treatment_plans(entities.treatment_plans)

    return entities


_FIELD_KEY_BLACKLIST = {
    "name", "value", "unit", "normal_range", "dosage", "frequency",
    "duration", "route", "disease_names", "symptoms", "test_indicators",
    "treatment_plans", "medication_info",
}


def _reconstruct_flat_indicators(items: list) -> list:
    """Handle flat indicator arrays like ['name','AST','value','25',...] or
    single-key dicts [{'name':'AST'},{'value':'25'},...]."""
    flat_strs = []
    for item in items:
        if isinstance(item, str):
            flat_strs.append(item)
        elif isinstance(item, dict):
            for k in ("name", "value", "unit", "normal_range"):
                v = item.get(k, "")
                if isinstance(v, str) and v.strip():
                    flat_strs.append(k)
                    flat_strs.append(v.strip())

    result = []
    i = 0
    while i < len(flat_strs):
        s = flat_strs[i].strip().lower()
        if s in ("name", "value", "unit", "normal_range"):
            if i + 1 < len(flat_strs):
                next_val = flat_strs[i + 1].strip()
                next_lower = next_val.lower()
                if next_lower not in ("name", "value", "unit", "normal_range"):
                    if s == "name" and result and result[-1].name:
                        result.append(TestIndicator(name=""))
                    if not result:
                        result.append(TestIndicator(name=""))
                    setattr(result[-1], s, next_val)
                    i += 2
                    continue
            i += 1
        else:
            if not result or (result[-1].name and result[-1].value and result[-1].unit and result[-1].normal_range):
                result.append(TestIndicator(name=""))
            ti = result[-1]
            if not ti.name:
                ti.name = s
            elif not ti.value:
                ti.value = s
            elif not ti.unit:
                ti.unit = s
            elif not ti.normal_range:
                ti.normal_range = s
            i += 1
    return [ti for ti in result if ti.name and ti.name.lower() not in _FIELD_KEY_BLACKLIST]


def _build_entities_from_dict(data: dict) -> MedicalEntities:
    entities = MedicalEntities()
    entities.disease_names = data.get("disease_names", []) or []
    entities.symptoms = data.get("symptoms", []) or []

    raw_ti = data.get("test_indicators", []) or []
    ti_items = []
    # Handle dict format: {"血压": "160/95 mmHg", ...} → convert to array
    if isinstance(raw_ti, dict) and not isinstance(raw_ti, list):
        converted = []
        for k, v in raw_ti.items():
            if isinstance(v, str):
                converted.append({"name": str(k), "value": str(v)})
            elif isinstance(v, dict):
                converted.append({"name": str(k), **{kk: str(vv) for kk, vv in v.items()}})
        raw_ti = converted
    ti_has_dict_with_name = any(
        isinstance(x, dict) and x.get("name", "").strip()
        for x in raw_ti
    )
    if ti_has_dict_with_name or not raw_ti:
        for ti_data in raw_ti:
            if isinstance(ti_data, dict):
                ti_items.append(TestIndicator(
                    name=str(ti_data.get("name", "")), value=str(ti_data.get("value", "")),
                    unit=str(ti_data.get("unit", "")), normal_range=str(ti_data.get("normal_range", "")),
                ))
            elif isinstance(ti_data, str):
                ti_items.append(TestIndicator(name=ti_data))
    else:
        ti_items = _reconstruct_flat_indicators(raw_ti)
    entities.test_indicators = ti_items
    _med_fields = {"dosage", "frequency", "route", "duration"}
    _meta_keys = {"name", "dosage", "frequency", "duration", "route", "unit"}
    for t in data.get("treatment_plans", []) or []:
        if isinstance(t, str):
            if t.strip().lower() not in _meta_keys:
                entities.treatment_plans.append(t)
        elif isinstance(t, dict):
            name = t.get("name", "").strip() or t.get("treatment", "").strip()
            if any(k in t for k in _med_fields) and name:
                entities.medication_info.append(Medication(
                    name=name, dosage=t.get("dosage", ""), frequency=t.get("frequency", ""),
                    duration=t.get("duration", ""), route=t.get("route", ""),
                ))
            elif name:
                entities.treatment_plans.append(name)
    raw_med = data.get("medication_info", []) or []
    # Handle dict format: {"药名": "100mg qd", ...} → convert to array
    if isinstance(raw_med, dict) and not isinstance(raw_med, list):
        converted = []
        for k, v in raw_med.items():
            if isinstance(v, str):
                # Parse "100mg qd" → dosage + frequency
                med = _parse_med_string(f"{k} {v}")
                if med:
                    converted.append({"name": med.name, "dosage": med.dosage,
                                      "frequency": med.frequency, "route": med.route})
                else:
                    converted.append({"name": str(k), "dosage": str(v)})
            elif isinstance(v, dict):
                converted.append({"name": str(k), **{kk: str(vv) for kk, vv in v.items()}})
        raw_med = converted
    for med_data in raw_med:
        if isinstance(med_data, dict):
            entities.medication_info.append(Medication(
                name=str(med_data.get("name", "")), dosage=str(med_data.get("dosage", "")),
                frequency=str(med_data.get("frequency", "")), duration=str(med_data.get("duration", "")),
                route=str(med_data.get("route", "")),
            ))
        elif isinstance(med_data, str):
            entities.medication_info.append(Medication(name=med_data))
    seen = set(); uniq = []
    for med in entities.medication_info:
        k = (med.name.strip(), med.dosage.strip())
        if k not in seen and med.name.strip():
            seen.add(k); uniq.append(med)
    entities.medication_info = uniq
    # Filter out medications from treatment_plans
    entities.treatment_plans = _clean_treatment_plans(entities.treatment_plans)
    return entities


def _clean_treatment_plans(items: list) -> list:
    """Split combined strings, remove drug-looking items, dedup."""
    clean = set()
    for t in items:
        if not isinstance(t, str) or not t.strip():
            continue
        # Split combined strings
        if '、' in t or '；' in t or '，' in t or '和' in t or len(t) > 25:
            for part in re.split(r'[；;，,。、和]', t):
                part = _clean_treatment_part(part)
                if (_is_valid_treatment(part)):
                    clean.add(part)
        else:
            part = _clean_treatment_part(t)
            if _is_valid_treatment(part):
                clean.add(part)
    # Sort by length, keep all — set already handles exact duplicates
    return sorted(clean, key=len)


def _is_valid_treatment(s: str) -> bool:
    """Check if a string is a valid treatment plan (not a medication, not noise)."""
    if len(s) < 2 or len(s) > 60:
        return False
    if _is_treatment_noise(s):
        return False
    # Reject if it looks like a medication (has dosage pattern)
    med = _parse_med_string(s)
    if med and (med.dosage or med.frequency):
        return False
    if _looks_like_drug_name(s):
        return False
    return True


def _is_empty(entities: MedicalEntities) -> bool:
    return (
        not entities.disease_names and not entities.symptoms
        and not entities.test_indicators and not entities.treatment_plans
        and not entities.medication_info
    )


# ─── COT-aware fallback ────────────────────────────────────────

def _cot_aware_extraction(raw_response: str) -> MedicalEntities:
    entities = MedicalEntities()
    after_think = _strip_think_tags(raw_response)
    json_str = extract_json_from_text(after_think) or extract_json_from_text(raw_response)
    if json_str:
        data = safe_parse_json(json_str)
        _remap_chinese_schema(data, entities)
    _cot_regex_extraction(raw_response, entities)
    if _is_empty(entities):
        _domain_regex_extraction(raw_response, entities)
    entities.disease_names = _clean_disease_names(entities.disease_names)
    entities.symptoms = [s for s in dict.fromkeys(entities.symptoms)
                         if s and len(s) > 1
                         and not re.match(r'.*(?:未见|无异常|无|正常)$', s)
                         and not any(s == b or s.startswith(b + ' ') or s.startswith(b + '：') or s.startswith(b + ':')
                                    for b in _SYMPTOM_BLACKLIST)
                         and not _LAB_UNIT.search(s)]
    # Remove symptoms that leaked into diseases
    symptom_set = {s.strip() for s in entities.symptoms if s and len(s.strip()) > 1}
    entities.disease_names = [d for d in entities.disease_names if d.strip() not in symptom_set]
    seen_ti = set(); uniq_ti = []
    for ti in entities.test_indicators:
        name = ti.name.strip()
        if name and name.lower() not in _META_KEYS and name not in seen_ti:
            seen_ti.add(name)
            val_str = str(ti.value) if not isinstance(ti.value, str) else ti.value
            ti.value = re.sub(r'\s+', '', val_str.strip()) or val_str.strip()
            uniq_ti.append(ti)
    entities.test_indicators = uniq_ti
    # Filter medications first — non-drug items get moved to treatments
    seen = set(); uniq = []
    for m in entities.medication_info:
        if not _looks_like_drug_name(m.name) and not (m.dosage or m.frequency):
            if m.name.strip() and len(m.name.strip()) > 1:
                entities.treatment_plans.append(m.name.strip())
            continue
        k = (m.name.strip(), m.dosage.strip())
        if k not in seen and m.name.strip():
            seen.add(k); uniq.append(m)
    entities.medication_info = uniq
    # Now clean treatments (includes items moved from meds)
    entities.treatment_plans = _clean_treatment_plans(entities.treatment_plans)
    return entities


def _strip_think_tags(text: str) -> str:
    text = re.sub(r'\\u003c/?think\\u003e', '', text)
    text = re.sub(r'</?think>', '', text)
    text = re.sub(r'<\s*/?\s*think\s*>', '', text)
    return text


# ─── Chinese schema remapping ──────────────────────────────────

def _remap_chinese_schema(data: dict, entities: MedicalEntities) -> None:
    flat = _flatten_dict(data)

    # diseases: scan ALL values for disease-like strings
    _seen_diseases = set(entities.disease_names)  # skip already-extracted diseases
    _DISEASE_PATTERN = re.compile(
        r'(?:糖尿病(?:肾病|周围神经病变|视网膜病变|足病)?|'
        r'高血压(?:病)?(?:\s*[123]级)?|'
        r'冠心病|冠状动脉[粥样]*硬化性心脏病|心肌梗[塞死]|心绞痛|心衰|心力衰竭|'
        r'脑梗(?:死)?|脑出血|脑卒[中風]|TIA|短暂性脑缺血|'
        r'慢性阻塞性肺疾病?|COPD|支气管哮喘|哮喘|肺炎(?!杆菌|克雷伯|链球|支原体|衣原体)|'
        r'慢性肾(?:功能不全|臟病|脏病|衰竭|病)|肾病综合征|尿毒症|肾功能不全|糖尿病肾病|'
        r'肝硬化|脂肪肝|肝炎|肝癌|肝细胞癌|'
        r'甲状腺功能(?:亢进|减退)|甲亢|甲减|'
        r'贫[气血]|缺铁性贫血|再生障碍性贫血|'
        r'骨折|骨质疏松|关节炎|类风湿|'
        r'失眠症?|睡眠障碍|焦虑症?|抑郁症?|'
        r'慢性胃炎|急性胃炎|消化道溃疡|胃溃疡|十二指肠溃疡|'
        r'帕金森病|帕金森氏病|阿尔茨海默|痴呆|'
        r'慢性胰腺炎|急性胰腺炎|胆囊炎|胆结石|'
        r'前列腺增生|前列腺炎|尿路感染|肾结石|'
        r'湿疹|荨麻疹|银屑病|带状疱疹|'
        r'颈椎病|腰椎间盘突出|坐骨神经痛|'
        r'白内障|青光眼|黄斑变性|'
        r'[\w一-鿿]+(?:病|症|炎|瘤|癌|瘤|痹|痉|厥|疡|疹|斑|癖|积|胀|满|结|瘕|痈|疽|疖|疔|痨|痿|疝|痫|痉|痃|痁|疫|疹|痘|痳|痶|瘃|瘄|瘇|瘈|瘊|瘌|瘏|瘐|瘑|瘒|瘓|瘕|瘖|瘗|瘚|瘛|瘜|瘝|瘞|瘡|瘢|瘣|瘥|瘦|瘩|瘪|瘫|瘭|瘰|瘱|瘲|瘳|瘴|瘵|瘶|瘷|瘸|瘹|瘺|瘻|瘼|瘽|瘾|瘿|癀|癃|癌|癆|癇|癈|癉|癊|癋|癍|癎|癏|癐|癑|癓|癕|癖|癗|癙|癚|癛|癜|癠|癦|癧|癨|癪|癭|癮|癰|癲|癴|癵|癶|癷))'
    )
    _DISEASE_BLACKLIST = {"疾病", "疾病诊断", "诊断", "症状", "检查", "治疗", "用药", "药物",
                          "心悸", "头痛", "头晕", "胸痛", "腹痛", "发热", "咳嗽",
                          "胸闷", "气短", "恶心", "呕吐", "腹泻", "便秘", "乏力",
                          "水肿", "黄疸", "皮疹", "瘙痒", "失眠", "纳差", "消瘦"}
    def _scan_for_diseases(obj, depth=0):
        if depth > 6:
            return
        if isinstance(obj, str):
            for m in _DISEASE_PATTERN.finditer(obj):
                d = m.group(0)
                if d and len(d) > 1 and d not in _seen_diseases and d not in _DISEASE_BLACKLIST:
                    _seen_diseases.add(d)
                    entities.disease_names.append(d)
        elif isinstance(obj, list):
            for item in obj:
                _scan_for_diseases(item, depth + 1)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                # Check if key itself is a disease name (common in model output)
                if isinstance(k, str) and _DISEASE_PATTERN.fullmatch(k) and k not in _DISEASE_BLACKLIST:
                    if k not in _seen_diseases:
                        _seen_diseases.add(k)
                        entities.disease_names.append(k)
                _scan_for_diseases(v, depth + 1)
    _scan_for_diseases(data)

    # symptoms
    for key in ("入院原因", "主诉", "症状", "临床表现", "入院时间"):
        val = flat.get(key)
        if isinstance(val, str) and val.strip() not in ("", "无", "正常"):
            if not val.replace("年", "").replace("月", "").replace("日", "").isdigit() and val.strip() not in _SYMPTOM_BLACKLIST:
                entities.symptoms.append(val)
        elif isinstance(val, list):
            for s in val:
                if isinstance(s, str) and s.strip():
                    entities.symptoms.append(s)

    _IMAGING_KEYS = {"颈动脉彩超", "颅脑MRI", "彩超", "CT", "MRI", "X线", "B超",
                      "心电图", "超声", "胸片", "PET", "SPECT", "DSA", "血管造影"}
    _NON_SYMPTOM_KEYS = {"神清", "神清意识", "肌力", "意识", "瞳孔", "对光反射",
                          "发育", "营养", "体型", "体位", "步态", "皮肤", "黏膜"}
    _NON_SYMPTOM_VALUES = {"神清", "正常", "无异常", "清", "清晰", "规则", "整齐",
                           "存在", "不齐", "齐"}
    _ROMAN_ONLY = re.compile(r'^[IVX]+级?$')

    for section_key in ("入院检查", "体格检查", "查体", "检查结果"):
        section = flat.get(section_key)
        if isinstance(section, dict):
            for k, v in section.items():
                if k.strip() in _IMAGING_KEYS or k.strip() in _NON_SYMPTOM_KEYS:
                    continue
                if isinstance(v, dict):
                    inner = str(v.get("状态", "") or v.get("描述", "") or next(iter(v.values()), ""))
                    if inner and inner not in ("", "无", "正常"):
                        entities.symptoms.append(inner)
                elif isinstance(v, str) and v.strip() not in ("", "无", "正常", "是"):
                    if v.strip() in _NON_SYMPTOM_VALUES:
                        continue
                    if _ROMAN_ONLY.match(v.strip()):
                        continue
                    if _LAB_UNIT.search(v):
                        continue
                    if not _looks_like_vital(k, v):
                        # Skip imaging findings (they're not symptoms)
                        if _is_imaging_finding(k, v):
                            continue
                        if v.strip() in ("存在", "有", "阳性", "+", "异常"):
                            entities.symptoms.append(k)
                        else:
                            entities.symptoms.append(v)

    # test_indicators
    _NOT_INDICATOR = {"运动疗法", "药物治疗", "物理治疗", "康复训练", "糖尿病教育",
                       "饮食控制", "饮食治疗", "心理治疗", "健康教育", "综合治疗",
                       "血糖监测", "血压监测", "定期复查", "对症支持治疗",
                       "抗感染治疗", "抗凝治疗", "抗血小板治疗",
                       "认知行为疗法", "睡眠卫生教育", "放松训练", "刺激控制疗法",
                       "睡眠限制疗法", "生物反馈疗法", "光照疗法", "行为疗法",
                       "音乐疗法", "正念疗法", "冥想训练", "心理咨询",
                       # Common treatment plans that end up in "检查" sections
                       "胸片复查", "胸部X线检查", "继续口服药物治疗",
                       "定期复查肝肾功能", "低盐低脂饮食",
                       "出院带药", "出院用药", "用药指导"}
    _MED_VALUE = re.compile(r'\d+\.?\d*\s*(?:mg|g|ml|μg|mcg|IU|U)\s*(?:qd|bid|tid|qid|qn)?')
    for sk in ("入院检查", "查体", "体格检查", "检查指标", "检验结果",
               "影像学检查", "实验室检查", "检查结果", "检查",
               "心脏超声检查", "颈动脉彩超", "脑部检查", "颅脑MRI", "影像学"):
        section = flat.get(sk)
        if isinstance(section, dict):
            for k, v in section.items():
                if k.strip() in _NOT_INDICATOR:
                    continue
                if isinstance(v, dict):
                    num = v.get("数值", "") or v.get("值", "") or v.get("结果", "") or ""
                    entities.test_indicators.append(TestIndicator(
                        name=k, value=str(num) if num else str(v),
                        unit=v.get("单位", ""),
                        normal_range=v.get("正常范围", "") or v.get("参考范围", ""),
                    ))
                elif isinstance(v, str) and v.strip():
                    # Skip if value looks like a medication
                    if _MED_VALUE.search(v):
                        continue
                    if _looks_like_vital(k, v):
                        entities.test_indicators.append(TestIndicator(name=k, value=v))

    # treatment_plans + medication_info
    treatment_keys = ("住院治疗", "治疗方案", "治疗建议", "治疗", "出院建议",
                       "康复计划", "康复与管理", "出院医嘱", "治疗措施", "处理意见",
                       "治疗与护理建议", "治疗与建议", "注意事项", "建议",
                       "出院注意事项", "出院带药", "带药",
                       "处理", "干预", "干预措施", "治疗经过", "诊疗经过",
                       "处理措施", "治疗方案建议", "治疗意见",
                       "随访建议", "健康指导", "出院指导", "生活指导",
                       "健康建议", "保健建议")
    for key in treatment_keys:
        section = flat.get(key)
        if isinstance(section, dict):
            for k, v in section.items():
                if isinstance(v, dict):
                    med = _try_extract_med(k, v)
                    if med:
                        entities.medication_info.append(med)
                    else:
                        entities.treatment_plans.append(k)
                elif isinstance(v, str) and v.strip() not in ("", "无", "否", "是"):
                    # Check if v looks like a medication string → extract med, use k as treatment
                    med = _parse_med_string(v)
                    if med and (med.dosage or med.frequency):
                        entities.medication_info.append(med)
                    # k is the treatment name — always add it as treatment plan
                    entities.treatment_plans.append(k)
                    # Only add v as treatment if it doesn't look like a medication
                    if not (med and (med.dosage or med.frequency)):
                        if len(v) > 4 and not v.isascii():
                            entities.treatment_plans.append(v)
        elif isinstance(section, list):
            for item in section:
                if isinstance(item, str) and item.strip():
                    med = _parse_med_string(item)
                    if med and (med.dosage or med.frequency):
                        entities.medication_info.append(med)
                    entities.treatment_plans.append(item)
                elif isinstance(item, dict):
                    drug = item.get("药物", "") or item.get("用药", "")
                    if drug:
                        med = _parse_med_string(drug)
                        if med and (med.dosage or med.frequency):
                            entities.medication_info.append(med)
                    for ik, iv in item.items():
                        if ik in ("药物", "用药"):
                            continue
                        if isinstance(iv, str) and iv.strip():
                            entities.treatment_plans.append(f"{ik}: {iv}")
        elif isinstance(section, str) and section.strip():
            entities.treatment_plans.append(section)

    _parse_meds_from_chinese_schema(flat, entities)

    # Universal scan: recursively find treatment/disease strings in ALL values
    _TREAT_PATTERN = re.compile(
        r'(?:治疗|疗法|训练|锻炼|教育|指导|监测|复查|管理|干预|饮食|运动|'
        r'康复|随访|复诊|戒烟|戒酒|咨询|支持|护理|吸氧|雾化|平喘|抑酸|'
        r'抗血小板|降压|调脂|降脂|降尿酸|抗凝|抗感染|对症|激素替代|'
        r'生活方式|体重控制|控制体重|睡眠|放松|刺激|限制|生物反馈|光照|'
        r'音乐|正念|冥想|心理|行为|认知|规律|压力)'
    )
    _seen_treatments = set(entities.treatment_plans)
    def _scan_treats(obj, depth=0):
        if depth > 6:
            return
        if isinstance(obj, str) and len(obj) < 300:
            for part in re.split(r'[；;，,。、\n]', obj):
                part = part.strip().strip('"\'').rstrip('.')
                part = re.sub(r'^[0-9]+[\.、)\s]+', '', part)
                part = _clean_treatment_part(part)
                for sub in re.split(r'\s*和\s*', part):
                    sub = _clean_treatment_part(sub)
                    if 2 <= len(sub) <= 60 and _TREAT_PATTERN.search(sub) and sub not in _seen_treatments:
                        _seen_treatments.add(sub)
                        entities.treatment_plans.append(sub)
        elif isinstance(obj, list):
            for item in obj:
                _scan_treats(item, depth + 1)
        elif isinstance(obj, dict):
            for v in obj.values():
                _scan_treats(v, depth + 1)
    _scan_treats(data)


# ─── Regex extraction from CoT prose ───────────────────────────

def _cot_regex_extraction(text: str, entities: MedicalEntities) -> None:
    text = _strip_think_tags(text)

    # --- diseases: regex patterns + known disease scan ---
    for pat in [
        r'诊断[为：:是]\s*(.+?)(?:[；;，。,\.\n]|$)',
        r'诊断[：:]\s*[0-9]+[\.、]\s*(.+?)(?:[；;，。,\.\n]|$)',
        r'诊断[：:为是]\s*(.+?)(?:[；;，,。\.\n]|和|与|及)',
    ]:
        for m in re.finditer(pat, text):
            d = m.group(1).strip()
            if d and len(d) < 40 and not d.startswith('{') and not d.startswith('['):
                entities.disease_names.append(d)

    # Also run domain disease patterns on the CoT prose
    _domain_regex_extraction(text, entities)

    # --- symptoms ---
    for pat in [
        r'因[「"](.+?)[」"]入院',
        r'主诉[：:]*\s*(.+?)(?:[；;，,。\.\n])',
        r'主诉[是为：:]\s*(.+?)(?:[；;，,。\.\n])',
    ]:
        for m in re.finditer(pat, text):
            s = m.group(1).strip()
            if s and 1 < len(s) < 60:
                # Split on common delimiters and take individual symptoms
                for part in re.split(r'[、，,;；\s]{2,}', s):
                    part = part.strip().rstrip('。，、')
                    # Remove time suffixes like "X天", "X月", "X年", "X小时"
                    part = re.sub(r'\d+\s*(?:天|日|月|年|周|小时|分钟|余|多)$', '', part).strip()
                    if part and len(part) > 1 and len(part) < 20:
                        entities.symptoms.append(part)

    # --- test_indicators ---
    _INDICATOR_PATTERNS = [
        (r'血压\s*[:：]?\s*(\d+/\d+)\s*(?:mmHg)?', '血压', 'mmHg'),
        (r'血压\s*[:：]?\s*(\d+\.?\d*/\d+\.?\d*)\s*(?:mmHg)?', '血压', 'mmHg'),
        (r'心率\s*[:：]?\s*(\d+)\s*(?:次/分|bpm)?', '心率', '次/分'),
        (r'空腹血糖\s*[:：]?\s*(\d+\.?\d*)\s*(?:mmol/L)?', '空腹血糖', 'mmol/L'),
        (r'餐后\s*2h\s*血糖\s*[:：]?\s*(\d+\.?\d*)\s*(?:mmol/L)?', '餐后2h血糖', 'mmol/L'),
        (r'糖化血红蛋白\s*[:：]?\s*(\d+\.?\d*)\s*%?', '糖化血红蛋白', '%'),
        (r'体温\s*[:：]?\s*(\d+\.?\d*)\s*℃?', '体温', '℃'),
        (r'血氧\s*[:：饱和度]*\s*(\d+\.?\d*)\s*%?', '血氧饱和度', '%'),
    ]
    for pat, name, unit in _INDICATOR_PATTERNS:
        m = re.search(pat, text)
        if m:
            entities.test_indicators.append(TestIndicator(
                name=name, value=m.group(1).strip(), unit=unit,
            ))

    # --- treatment_plans: direct extraction from JSON string values ---
    for m in re.finditer(r'"(?:治疗|处理|方案|措施|建议|医嘱|出院医嘱|出院建议)"\s*:\s*"([^"]*)"', text):
        raw = m.group(1)
        for part in re.split(r'[；;，,。、]', raw):
            part = part.strip().strip('"\'').rstrip('.')
            part = re.sub(r'^[0-9]+[\.、)\s]+', '', part)
            if 3 <= len(part) <= 80 and re.search(r'[一-鿿]', part):
                entities.treatment_plans.append(part)

    # --- treatment_plans: keyword matching ---
    treatment_terms = [
        "抗血小板治疗", "降压治疗", "调脂治疗", "降脂治疗",
        "对症支持治疗", "抗感染治疗", "抗凝治疗",
        "康复训练", "言语康复", "循环治疗", "运动疗法",
        "低盐低脂饮食", "糖尿病饮食", "饮食控制", "合理饮食",
        "血糖监测", "血压监测", "定期复查", "定期复诊",
        "定期复查糖化血红蛋白", "定期复查胸片", "定期复查肝肾功能",
        "门诊复查", "甲功复查", "甲状腺功能复查", "甲功监测",
        "甲状腺激素替代治疗", "激素替代治疗",
        "糖尿病教育", "健康教育",
        "体重控制", "控制体重", "戒烟", "戒酒", "药物治疗",
        "认知行为疗法", "睡眠卫生教育", "放松训练", "刺激控制疗法",
        "睡眠限制疗法", "生物反馈疗法", "光照疗法",
        "心理治疗", "心理咨询", "行为疗法",
        "音乐疗法", "正念疗法", "冥想训练",
        "生活方式干预", "饮食调节", "运动锻炼",
        "规律作息", "睡眠管理", "压力管理",
        "抑酸治疗", "平喘治疗", "吸氧治疗",
    ]
    for term in treatment_terms:
        if term in text:
            entities.treatment_plans.append(term)

    # --- treatment_plans: pattern-based extraction ---
    _cot_text = re.sub(r'```(?:json)?\s*[\s\S]*?```', '', text)
    _TREAT_SECTIONS = [
        r'(?:治疗|处理|方案|措施|建议|医嘱)[：:为是]?\s*(?:包括|含有|包含|有|为)\s*(.+?)(?:[。\n]|$)',
        r'(?:出院|康复|随访|健康|生活|饮食|运动|睡眠|心理|行为)[^。\n]{0,10}?(?:建议|指导|方案|计划|措施)[：:为]?\s*(?:包括|有)?\s*(.+?)(?:[。\n]|$)',
        r'(?:给予|予以|进行|实施|接受|使用)[：:]*\s*(.+?)(?:等\s*)?(?:治疗|处理|疗法)(?:[。\n]|$)',
        r'(?:接受了?\s*|给予了?\s*|进行了?\s*|使用了?\s*)(.+?)(?:等\s*)?(?:治疗|处理|疗法)(?:[。\n]|$)',
    ]
    for pat in _TREAT_SECTIONS:
        for m in re.finditer(pat, _cot_text):
            content = m.group(1).strip()
            if not content or len(content) > 300:
                continue
            for part in re.split(r'[；;，,。、]', content):
                part = part.strip().strip('"\'').rstrip('.')
                part = re.sub(r'^[0-9]+[\.、)\s]+', '', part)
                if 2 <= len(part) <= 60 and re.search(r'[一-鿿]', part):
                    entities.treatment_plans.append(part)

    # Dedup treatments: prefer individual items, remove combined strings
    treatment_set = set(entities.treatment_plans)
    clean = set()
    for t in treatment_set:
        if '、' in t or '；' in t or '，' in t or '和' in t or len(t) > 30:
            for part in re.split(r'[；;，,。、和]', t):
                part = part.strip().strip('"\'').rstrip('.')
                part = re.sub(r'^[0-9]+[\.、)\s]+', '', part)
                part = _clean_treatment_part(part)
                if (2 <= len(part) <= 60 and re.search(r'[一-鿿]', part)
                    and not _looks_like_drug_name(part)
                    and not _is_treatment_noise(part)):
                    clean.add(part)
        else:
            t = _clean_treatment_part(t)
            if len(t) >= 2 and not _looks_like_drug_name(t) and not _is_treatment_noise(t):
                clean.add(t)
    # Remove items that are substrings of longer items (keep the longer one)
    final = sorted(clean, key=len)
    entities.treatment_plans = [
        t for i, t in enumerate(final)
        if not any(t != other and t in other for other in final)
    ]

    # --- medications ---
    _drug_names = [
        "氯吡格雷", "氨氯地平", "硝苯地平", "阿司匹林", "阿托伐他汀钙", "阿托伐他汀",
        "瑞舒伐他汀", "辛伐他汀", "美托洛尔", "卡托普利", "厄贝沙坦", "氯沙坦",
        "氢氯噻嗪", "呋塞米", "螺内酯", "地高辛", "华法林", "利伐沙班", "达比加群",
        "单硝酸异山梨酯", "二甲双胍", "格列美脲", "格列齐特", "阿卡波糖",
        "西格列汀", "恩格列净", "胰岛素", "头孢呋辛", "头孢呋辛酯", "左氧氟沙星",
        "阿莫西林", "克拉霉素", "阿奇霉素", "莫西沙星", "头孢克洛", "头孢曲松",
        "沙美特罗替卡松", "沙美特罗", "布地奈德", "福莫特罗", "噻托溴铵",
        "奥美拉唑", "兰索拉唑", "泮托拉唑", "雷贝拉唑", "左甲状腺素", "左甲状腺素钠",
        "布洛芬", "对乙酰氨基酚", "曲马多", "加巴喷丁", "普瑞巴林",
        "阿米替林", "度洛西汀", "泼尼松", "甲泼尼龙", "地塞米松", "氢化可的松",
        "艾司唑仑", "佐匹克隆", "唑吡坦", "右佐匹克隆", "扎来普隆",
        "雷美替胺", "曲唑酮", "米氮平", "阿戈美拉汀", "褪黑素",
        "地西泮", "劳拉西泮", "奥沙西泮", "替马西泮", "氯硝西泮",
        "舍曲林", "帕罗西汀", "氟西汀", "西酞普兰", "艾司西酞普兰",
        "文拉法辛", "米那普仑", "氟伏沙明", "奥氮平", "喹硫平", "利培酮", "阿立哌唑",
        "丁螺环酮", "坦度螺酮", "羟嗪",
    ]
    _drug_names_re = r'(?:' + '|'.join(re.escape(n) for n in _drug_names) + r')'
    _drug_pattern = (
        _drug_names_re + r'(?:[一-鿿]{0,6})?'
        + r'\s*((?:\d+\.?\d*(?:/\d+\.?\d*)?)\s*(?:mg|g|ml|μg|mcg|IU|U))?\s*'
        + r'(qd|bid|tid|qid|qn|qod|prn|hs|ac|pc|qm|qam|qpm)?'
    )
    for m in re.finditer(_drug_pattern, text, re.IGNORECASE):
        full_match = text[m.start():m.end()]
        med = _parse_med_string(full_match)
        if med and (med.dosage or med.frequency):
            entities.medication_info.append(med)

    # Dedup all
    _JSON_CHARS = re.compile(r'[\[\]{}":,]')
    bad_prefixes = ("和", "与", "及", "或", "的", "了", "是", "也")
    _META_KEYS = {"name", "value", "unit", "normal_range", "dosage", "frequency",
                  "duration", "route", "medication_info", "test_indicators",
                  "disease_names", "symptoms", "treatment_plans", "名称", "剂量",
                  "频次", "给药途径", "疗程", "作用", "用量", "用法", "频率",
                  "给药方式"}
    entities.disease_names = [
        d for d in dict.fromkeys(entities.disease_names)
        if d and len(d) > 1
        and not any(d.startswith(p) and len(d) < 8 for p in bad_prefixes)
        and not _JSON_CHARS.search(d)
        and d.lower() not in _META_KEYS
    ]
    entities.symptoms = [s for s in dict.fromkeys(entities.symptoms) if s and len(s) > 1 and s.lower() not in _META_KEYS]
    seen = set(); uniq = []
    for m in entities.medication_info:
        k = (m.name.strip(), m.dosage.strip())
        if k not in seen and m.name.strip():
            seen.add(k); uniq.append(m)
    entities.medication_info = uniq


def _domain_regex_extraction(text: str, entities: MedicalEntities) -> None:
    _DISEASE_PATTERNS = [
        r'(脑梗(?:死)?|脑出血|脑卒[中風]|TIA|短暂性脑缺血)',
        r'(冠心病|冠状动脉[粥样]*硬化性心脏病|心绞痛|心肌梗[塞死]|心衰|心力衰竭)',
        r'(高血压(?:病)?(?:\s*[123]级)?(?:[（(][^)）]*[)）])?)',
        r'(糖尿病|2型糖尿病|1型糖尿病|糖耐量异常)',
        r'(慢性阻塞性肺疾病?|COPD|哮喘|支气管哮喘|肺炎)',
        r'(慢性肾[臟脏]病|肾功能不全|肾病综合征|尿毒症)',
        r'(肝硬化|脂肪肝|肝炎|肝癌|肝细胞癌)',
        r'(甲状腺功能(?:亢进|减退)|甲亢|甲减)',
        r'(贫[气血]|缺铁性贫血|再生障碍性贫血)',
        r'(骨折|骨质疏松|关节炎|类风湿)',
        r'(失眠症?|睡眠障碍|焦虑症?|抑郁症?)',
    ]
    for pat in _DISEASE_PATTERNS:
        for m in re.finditer(pat, text):
            d = m.group(0).strip()
            if d and d not in entities.disease_names:
                entities.disease_names.append(d)


# ─── Helpers ───────────────────────────────────────────────────

def _flatten_dict(d: dict, prefix: str = "") -> dict:
    result = {}
    for k, v in d.items():
        full_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and not _is_med_like(v):
            result[full_key] = v
            if k not in result:
                result[k] = v
            result.update(_flatten_dict(v, full_key))
        elif isinstance(v, list):
            result[full_key] = v
            if k not in result:
                result[k] = v
        else:
            result[full_key] = v
            if k not in result:
                result[k] = v
    return result


def _is_med_like(d: dict) -> bool:
    keys = set(d.keys())
    return bool(keys & {"剂量", "频次", "用法", "途径", "疗程", "作用", "用量"}) and len(keys) <= 5


def _try_extract_med(name: str, d: dict) -> Optional[Medication]:
    if not _looks_like_drug_name(name):
        return None
    dosage = d.get("剂量", "") or d.get("用量", "") or d.get("剂量/频次", "")
    freq = d.get("频次", "") or d.get("用法", "")
    route = d.get("途径", "") or d.get("给药途径", "")
    duration = d.get("疗程", "")
    if dosage or freq:
        return Medication(name=name, dosage=dosage, frequency=freq, duration=duration, route=route)
    if len(d) == 1:
        med = _parse_med_string(f"{name} {list(d.values())[0]}")
        if med:
            return med
    return None


def _looks_like_vital(key: str, value: str) -> bool:
    vitals = {"血压", "心率", "脉搏", "呼吸", "体温", "血氧", "血糖", "体重", "身高", "BMI"}
    units = {"mmHg", "次/分", "次/分钟", "℃", "°C", "%", "kg", "cm"}
    return any(v in key for v in vitals) or any(u in value for u in units)


def _clean_disease_names(items: list) -> list:
    """Clean disease names: split combined strings, dedup, remove noise."""
    clean = set()
    for d in items:
        if not isinstance(d, str) or not d.strip():
            continue
        # Split combined strings
        if '、' in d or '和' in d or '，' in d or len(d) > 20:
            for part in re.split(r'[、，和]', d):
                part = part.strip().rstrip('。，、')
                if 2 <= len(part) <= 20 and re.search(r'[一-鿿]', part):
                    clean.add(part)
        elif 2 <= len(d) <= 20 and re.search(r'[一-鿿]', d):
            clean.add(d)
    # Dedup: only remove if shorter name is a prefix of a longer name
    # AND the longer name only adds severity/modifier (not a different disease)
    # e.g. keep both "糖尿病" and "糖尿病肾病", remove only exact dupes via set
    return sorted(clean, key=len)


def _clean_treatment_part(s: str) -> str:
    """Clean up a treatment string by removing common prefix/suffix noise."""
    s = re.sub(r'^[的了是\)\)如\s]+', '', s)
    # Strip prefixes like "住院期间给予", "住院期间", "入院后"
    s = re.sub(r'^(?:住院期间|入院后|出院后|术后|一个月后|两个月后|三个月后|半年后|一周后|两周后|数周后|数天后)\s*(?:给予|予以|进行|接受|使用|采用了?)?\s*', '', s)
    s = re.sub(r'等(?:综合|药物|对症|支持|保守|手术)?(?:治疗|处理|疗法)?$', '', s)
    s = re.sub(r'\s*\d+\.?\d*\s*(?:mg|g|ml|μg|mcg|IU|U|次|天|日|周|月)\s*$', '', s)
    return s.strip()


_LAB_UNIT = re.compile(r'\d+\.?\d*\s*(?:mmol/L|μmol/L|U/L|mmHg|次/分|bpm|℃|%|kg|cm|mm|mL|dL|g/L|mg/dL|mEq/L|IU/L|ng/mL|pg/mL)')

_SYMPTOM_BLACKLIST = {
    # Lab test names (not symptoms)
    "血糖", "血红蛋白", "心率", "白细胞", "红细胞", "血小板", "中性粒细胞",
    "淋巴细胞", "单核细胞", "嗜酸性粒细胞", "嗜碱性粒细胞", "C反应蛋白", "CRP",
    "血沉", "降钙素原", "D二聚体", "肌钙蛋白", "肌红蛋白", "CKMB", "BNP",
    "NTproBNP", "肌酐", "尿素氮", "尿酸", "总蛋白", "白蛋白", "球蛋白",
    "总胆红素", "直接胆红素", "间接胆红素", "总胆固醇", "甘油三酯",
    "高密度脂蛋白", "低密度脂蛋白", "电解质", "血钾", "血钠", "血氯", "血钙",
    # Vital sign names (not symptoms - values are indicators)
    "血压", "呼吸频率", "血氧饱和度", "脉搏", "体温", "体重", "身高",
    # Imaging names
    "胸部X线", "胸片", "心电图", "彩超", "B超", "CT", "MRI",
    "颈动脉彩超", "颅脑MRI", "心脏彩超",
    # Non-symptom status descriptions
    "一般情况良好", "生命体征平稳", "饮食睡眠可", "饮食睡眠正常",
    "神清", "精神可", "精神尚可", "二便正常", "大小便正常",
    # Noise fragments from malformed extraction
    "低频", "高频", "频发", "偶发", "正常值和范围", "无给药途径",
    "治疗药物", "给药途径", "每次用量", "使用频率",
}


def _is_treatment_noise(s: str) -> bool:
    """Check if a string is noise that shouldn't be a treatment plan."""
    _noise_words = {"口服", "静脉注射", "皮下注射", "肌内注射", "吸入", "外用", "每日",
                    "综合治疗",  # 描述词非独立治疗
                    "每天", "每次", "每日一次", "每日两次", "每日三次", "每晚", "每天两次",
                    "每天一次", "每次一次", "bid", "tid", "qd", "qn", "qid",
                    # Discharge/visit boilerplate
                    "不适随诊", "如有不适", "随诊", "定期随访", "门诊随诊",
                    "不适时随诊", "不适随时就诊", "定期门诊随访",
                    # CoT meta-instructions
                    "每种药物的剂量", "给药方式都要详细列出", "每种药物", "各种药物",
                    "药物包括", "包括药物", "现将", "现将其整理", "其整理如下",
                    # CoT meta-text fragments
                    "接下来", "我按照", "步骤逐一", "逐一分析", "我按照步骤逐一分析",
                    "按照步骤", "第一步", "第二步", "第三步", "第四步", "第五步",
                    "最后", "现在", "然后", "接着", "首先", "其次", "再次",
                    "好", "好的", "可以", "需要", "应该", "可能", "根据",
                    "下面", "上面", "以下", "以上", "所以", "因此", "总之",
                    "整理成", "确保", "输出", "分析", "提取", "识别",
                    "列出", "给出", "填入", "填入列表",
                    # Drug-related meta words
                    "频次", "剂量", "四种药物", "每种的剂量", "每种药物", "各种药物",
                    "药物包括", "包括药物", "名称", "用法", "用量", "疗程", "途径",
                    # Schema field names (Chinese)
                    "疾病名称", "症状", "检查指标", "治疗方案", "用药信息",
                    "药品名称", "给药途径", "给药方式",
                    # Schema field names (English - leak from bad JSON parsing)
                    "name", "value", "unit", "normal_range", "dosage",
                    "frequency", "duration", "route",
                    # Common noise from flat array parsing
                    "每次用量", "使用频率", "无给药途径", "正常值和范围",
                    "无", "不详", "无异常", "未见异常", "未提供"}
    if s in _noise_words:
        return True
    if re.match(r'^[\d\.\s\-/×x\^]+$', s):
        return True
    if re.match(r'^(?:是|和|与|及|或|的|了|也|就|都|还|这|那|这些|那些'
                r'|接下来|按照|步骤|最后|现在|然后|接着|首先|其次|再次'
                r'|好|可以|需要|应该|可能|根据|下面|上面|以下|以上'
                r'|所以|因此|总之|整理|确保|输出|提取|识别|列出|给出|填入)', s):
        return True
    return False


def _is_imaging_finding(key: str, value: str) -> bool:
    """Check if key/value looks like an imaging/device finding, not a symptom."""
    _imaging_terms = ("彩超", "MRI", "CT", "X线", "胸片", "B超", "超声", "造影",
                      "斑片", "阴影", "结节", "占位", "病变", "密度", "信号",
                      "心电图", "脑电图", "肌电图", "内镜", "血管", "斑块")
    return any(t in key for t in _imaging_terms) or any(t in value for t in _imaging_terms)


def _parse_meds_from_chinese_schema(data: dict, entities: MedicalEntities) -> None:
    for sk in ("住院治疗", "出院建议", "出院带药", "带药", "出院用药", "出院用药指导",
               "用药", "药物治疗", "药物", "治疗", "治疗与护理建议",
               "处方", "用药方案", "用药建议", "药物处方", "出院用药指导"):
        section = data.get(sk)
        if isinstance(section, dict):
            for k, v in section.items():
                if isinstance(v, dict):
                    med = _try_extract_med(k, v)
                    if med:
                        entities.medication_info.append(med)
                else:
                    val_str = str(v).strip() if v else ""
                    if not val_str or val_str == "是":
                        continue
                    med = _parse_med_string(val_str)
                    if med and (med.dosage or med.frequency):
                        entities.medication_info.append(med)
                    elif med and med.name and _looks_like_drug_name(med.name):
                        entities.medication_info.append(med)
        elif isinstance(section, list):
            for item in section:
                if isinstance(item, str) and item.strip():
                    med = _parse_med_string(item)
                    if med and (med.dosage or med.frequency):
                        entities.medication_info.append(med)
                elif isinstance(item, dict):
                    drug = item.get("药物", "") or item.get("用药", "") or item.get("药品", "")
                    if drug:
                        med = _parse_med_string(drug)
                        if med and (med.dosage or med.frequency):
                            entities.medication_info.append(med)


def _parse_med_string(s: str) -> Optional[Medication]:
    if not s or len(s) < 2:
        return None
    s = s.strip()
    _ROUTES = r'口服|静脉注射|静脉滴注|肌内注射|皮下注射|吸入|外用|舌下|直肠|经皮|含服|冲服|吞服|滴眼|滴耳|滴鼻|雾化'
    m = re.match(
        rf'([一-鿿a-zA-Z]+(?:[一-鿿a-zA-Z])?)\s*((?:\d+\.?\d*(?:/\d+\.?\d*)?)\s*(?:mg|g|ml|μg|mcg|IU|U|片|粒|袋|支|滴))?\s*(qd|bid|tid|qid|qn|qod|prn|hs|ac|pc|q[0-9]+h|qm|qam|qpm|qw|biw|tiw|stat)?\s*({_ROUTES})?',
        s
    )
    if m and m.group(1):
        name = m.group(1).strip()
        dosage = (m.group(2) or "").strip()
        frequency = (m.group(3) or "").strip()
        route = (m.group(4) or "").strip()
        if dosage or frequency:
            return Medication(name=name, dosage=dosage, frequency=frequency, route=route)
    return None


def _looks_like_drug_name(s: str) -> bool:
    _drug_suffixes = ("片", "胶囊", "注射液", "颗粒", "口服液", "丸", "散", "膏", "滴丸",
                      "缓释片", "控释片", "肠溶片", "分散片", "素", "霉素", "西林", "沙星",
                      "地平", "普利", "沙坦", "洛尔", "他汀", "贝特", "格列", "双胍", "波糖",
                      "吸入剂", "气雾剂", "喷雾剂", "乳膏", "软膏", "滴眼液", "滴耳液",
                      "洗剂", "搽剂", "栓", "贴片", "膜剂", "凝胶", "混悬液", "糖浆",
                      "合剂", "酊剂", "浸膏", "冲剂", "粉针", "冻干粉", "植入剂")
    _treatment_patterns = ("继续口服", "继续", "定期", "低盐", "低脂", "合理", "控制",
                           "监测", "复查", "随访", "复诊", "康复", "锻炼", "教育",
                           "指导", "戒烟", "戒酒", "饮食", "运动", "手术", "综合治疗",
                           "口服药物治疗", "药物治疗", "抗凝治疗", "降尿酸",
                           "对症支持", "抗感染", "降", "嘱")
    for pat in _treatment_patterns:
        if pat in s:
            return False
    for suf in _drug_suffixes:
        if s.endswith(suf):
            return True
    _drug_compounds = ("他汀", "普利", "沙坦", "洛尔", "地平", "西林", "沙星",
                       "霉素", "格列", "双胍", "波糖", "贝特", "替卡松", "特罗",
                       "福莫", "布地", "异烟", "利福", "头孢", "阿莫", "青霉",
                       "红霉", "克拉", "阿奇", "左氧", "环丙", "莫西", "哌拉",
                       "奥美", "兰索", "泮托", "雷贝", "法莫", "西咪", "多潘",
                       "甲氧", "氯丙", "奋乃", "氟哌", "氯氮", "奥氮", "利培",
                       "喹硫", "阿立", "舍曲", "氟西", "帕罗", "西酞", "艾司",
                       "文拉", "度洛", "米氮", "曲唑", "安非", "哌甲", "莫达",
                       "卡马", "丙戊", "苯妥", "苯巴", "地西", "氯硝", "硝西",
                       "唑吡", "佐匹", "右佐", "坦度", "丁螺", "氟伏", "米那",
                       "普仑", "扎来", "雷美", "阿戈", "咪唑", "甲巯", "茶碱")
    for cp in _drug_compounds:
        if cp in s:
            return True
    return False


def validate_entities(entities: MedicalEntities) -> dict:
    checks = {
        "has_disease": len(entities.disease_names) > 0,
        "has_symptoms": len(entities.symptoms) > 0,
        "has_indicators": len(entities.test_indicators) > 0,
        "has_treatment": len(entities.treatment_plans) > 0,
        "has_medication": len(entities.medication_info) > 0,
    }
    completeness = sum(1 for v in checks.values() if v) / len(checks)
    return {"checks": checks, "completeness": completeness}
