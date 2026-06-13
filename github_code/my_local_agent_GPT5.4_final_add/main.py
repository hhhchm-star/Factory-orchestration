import os
import json
import math
import hashlib
import datetime as dt
import re
from typing import Dict, Any, List, Tuple, Optional

import pandas as pd
try:
    import numpy as np
except Exception:
    np = None
from openai import OpenAI

client = OpenAI(api_key="Input")

MODEL_NAME = "gpt-5.4"
EMBED_MODEL = "text-embedding-3-small"

TOP_K = 10
MAX_CONTEXT_CHARS_PER_CHUNK = 2500
CACHE_DIR_NAME = ".rag_cache"
EMBED_CACHE_FILE = "embedding_cache.json"

MIN_RESULT_DOCS = 5
MIN_KNOWLEDGE_DOCS = 2

ENABLE_TOOL_ROUTING = True
TOOL_OUTPUT_DIR_NAME = "tool_outputs"
TOOL_EVIDENCE_FILE = "last_time_of_use_tariff_evidence.json"
RESCHEDULING_EVIDENCE_FILE = "last_cost_aware_rescheduling_evidence.json"

RAW_DATA_EXPLICIT_PATH = r"C:\Users\user\Desktop\학부연구생\내 논문\CNC\전력 Data 관련\시간대별 요금 비교\DS_1 month_raw.csv"

RAW_DATA_DIR_CANDIDATES = ["raw_data", "data", "inputs"]

AUTO_RETRY_SKIPROWS_FOR_DEVICE_TITLE = True

AUTO_ENERGY_UNIT_MULTIPLIER = False
DEFAULT_ENERGY_UNIT_MULTIPLIER = 1.0

TIMESTAMP_COL_CANDIDATES = [
    "timestamp", "time", "datetime", "date_time", "date", "일시", "시간", "측정시간"
]
CUMULATIVE_ENERGY_COL_CANDIDATES = [
    "cumulative_active_energy", "cumulative energy", "active_energy_cumulative",
    "cum_active_energy", "cum_energy", "energy_cum", "kwh_cum",
    "active energy", "active_energy", "유효전력량", "누적전력량", "누적 유효전력량", "전력량"
]

KEPCO_INDUSTRIAL_B_HVA_OPTION1 = {
    "tariff_name": "KEPCO Industrial Power (B), High-voltage A, Option I",
    "tariff_name_kr": "산업용 전력(을), 고압A, 선택Ⅰ",
    "basic_charge_KRW_per_kW": 6200,
    "seasons": {
        "summer": {"months": [7, 8], "name_kr": "여름철"},
        "spring_fall": {"months": [3, 4, 5, 6, 9, 10], "name_kr": "봄·가을철"},
        "winter": {"months": [11, 12, 1, 2], "name_kr": "겨울철"},
    },
    "rates_KRW_per_kWh": {
        "summer": {"off_peak": 58.40, "mid_load": 83.90, "peak_load": 112.40},
        "spring_fall": {"off_peak": 58.40, "mid_load": 63.10, "peak_load": 78.90},
        "winter": {"off_peak": 65.30, "mid_load": 82.40, "peak_load": 105.70},
    },
    "normalized_weights": {
        "summer": {"off_peak": 1.000, "mid_load": 1.437, "peak_load": 1.925},
        "spring_fall": {"off_peak": 1.000, "mid_load": 1.080, "peak_load": 1.351},
        "winter": {"off_peak": 1.000, "mid_load": 1.262, "peak_load": 1.619},
    }
}

def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_json_serializable(obj: Any) -> Any:
    """Convert pandas/numpy/date objects into JSON-serializable Python objects."""
    if isinstance(obj, dict):
        return {str(make_json_serializable(k)): make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_json_serializable(v) for v in obj]

    if np is not None:
        if isinstance(obj, np.ndarray):
            return [make_json_serializable(v) for v in obj.tolist()]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)

    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(obj, pd.Timedelta):
        return str(obj)

    if isinstance(obj, (dt.datetime, dt.date, dt.time)):
        return obj.isoformat(sep=" ") if isinstance(obj, dt.datetime) else obj.isoformat()

    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass

    return obj


def save_json(path: str, data: Any):
    serializable_data = make_json_serializable(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable_data, f, ensure_ascii=False, indent=2)

def ask_llm(system_prompt: str, user_prompt: str) -> str:
    response = client.responses.create(
        model=MODEL_NAME,
        instructions=system_prompt,
        input=user_prompt,
    )
    return response.output_text

def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return -1.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[TRUNCATED]"


def normalize_col_name(col: str) -> str:
    return str(col).strip().lower().replace(" ", "_").replace("-", "_")


def round_value(value: Any, ndigits: int = 4) -> Any:
    """JSON 출력용 숫자 반올림. float 오차(67.51000000000022 등)를 줄입니다."""
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {k: round_value(v, ndigits) for k, v in value.items()}
    if isinstance(value, list):
        return [round_value(v, ndigits) for v in value]
    return value


def pct(value: float, ndigits: int = 2) -> float:
    return round(float(value) * 100.0, ndigits)

def classify_question(user_question: str) -> str:
    q = user_question.lower()

    if any(k in q for k in [
        "cost", "tariff", "bill", "electricity", "energy cost", "demand charge",
        "time-of-use", "tou", "off-peak", "peak-load", "mid-load",
        "요금", "비용", "전기요금", "전력요금", "에너지 비용", "원가",
        "시간대별", "경부하", "중간부하", "최대부하", "계시별"
    ]):
        return "cost"

    if any(k in q for k in [
        "factory", "plant", "overall", "integrated", "entire system",
        "공장", "전체", "종합", "통합", "전반"
    ]):
        return "factory"

    if any(k in q for k in [
        "cnc", "machining", "milling", "cutting",
        "가공", "절삭", "cnc 공정"
    ]):
        return "cnc"

    if any(k in q for k in [
        "extrusion", "plastic extrusion", "extruder", "polymer",
        "압출", "소성가공", "플라스틱"
    ]):
        return "extrusion"

    if any(k in q for k in [
        "quality", "stability", "defect", "risk", "issue", "problem", "anomaly",
        "품질", "안정성", "불량", "위험", "리스크", "문제", "이상"
    ]):
        return "quality"

    return "general"


def extract_region_from_question(user_question: str) -> Optional[str]:
    q = user_question.lower()
    region_patterns = {
        "korea": ["korea", "korean", "kepco", "대한민국", "한국", "국내", "한전"],
        "us_texas": ["texas", "us texas", "u.s. texas", "미국 텍사스", "텍사스"],
        "india_maharashtra": ["maharashtra", "india maharashtra", "인도 마하라슈트라", "마하라슈트라", "인도"],
    }
    for region_tag, patterns in region_patterns.items():
        if any(p in q for p in patterns):
            return region_tag
    return None


def should_call_time_of_use_tariff_tool(user_question: str, question_type: str) -> bool:

    if not ENABLE_TOOL_ROUTING:
        return False

    q = user_question.lower()
    tool_keywords = [
        "cost", "tariff", "electricity", "bill", "time-of-use", "tou",
        "요금", "전기요금", "전력요금", "시간대별", "계시별",
        "경부하", "중간부하", "최대부하", "누적 전력량", "누적전력량", "전력량계"
    ]
    return question_type == "cost" or any(k in q for k in tool_keywords)


def is_direct_tariff_calculation_question(user_question: str) -> bool:

    q = user_question.lower()
    direct_keywords = [
        "time-of-use", "tou", "tariff", "피크", "peak", "비중", "share", "ratio",
        "경부하", "중간부하", "최대부하", "시간대별", "계시별", "전력량", "계산"
    ]
    broad_keywords = [
        "risk", "리스크", "위험", "quality", "품질", "anomaly", "이상",
        "factory", "공장", "종합", "전체", "솔루션", "management", "관리"
    ]
    return any(k in q for k in direct_keywords) and not any(k in q for k in broad_keywords)


def extract_target_cost_KRW_from_question(user_question: str) -> Optional[float]:

    q = user_question.replace(",", "").replace(" ", "")

    m = re.search(r"(\d+(?:\.\d+)?)만원", q)
    if m:
        return float(m.group(1)) * 10000.0

    m = re.search(r"(\d+(?:\.\d+)?)(?:원|krw|₩)", q.lower())
    if m:
        return float(m.group(1))

    m = re.search(r"(?:target|목표|상한|기준|limit|threshold)[^0-9]*(\d+(?:\.\d+)?)", user_question.lower())
    if m:
        return float(m.group(1))

    return None


def extract_current_date_from_question(user_question: str) -> Optional[pd.Timestamp]:

    patterns = [
        r"(?:오늘|현재|current\s*date|today)[^0-9]{0,20}(20\d{2})[.\-/](\d{1,2})[.\-/](\d{1,2})",
        r"(20\d{2})[.\-/](\d{1,2})[.\-/](\d{1,2})",
    ]
    for pat in patterns:
        m = re.search(pat, user_question, flags=re.IGNORECASE)
        if m:
            y, mo, d = map(int, m.groups())
            try:
                return pd.Timestamp(year=y, month=mo, day=d)
            except Exception:
                return None
    return None


def should_call_cost_aware_rescheduling_tool(user_question: str, question_type: str) -> bool:
    if not ENABLE_TOOL_ROUTING:
        return False

    q = user_question.lower()
    scheduling_keywords = [
        "schedule", "scheduling", "reschedule", "shift", "defer", "intervention",
        "스케줄", "스케쥴", "스케줄링", "스케쥴링", "옮", "미루", "이연", "재배치", "조정", "넘", "초과"
    ]
    target_cost = extract_target_cost_KRW_from_question(user_question)
    return (question_type == "cost" or should_call_time_of_use_tariff_tool(user_question, question_type)) and target_cost is not None and any(k in q for k in scheduling_keywords)

def detect_module_type_from_name(name: str, source_type: str) -> str:
    n = name.lower()

    if source_type == "knowledge":
        if "time_of_use" in n or "time-of-use" in n or "electricity_tariff" in n or "tariff" in n or "전기요금" in n:
            return "tariff_knowledge"
        return "general"

    if source_type == "tool":
        return "tariff_calculation"

    if "power_factor" in n or "pf" in n:
        return "power_factor"
    if "voltage" in n:
        return "voltage"
    if "cumulative_active_energy" in n or "energy" in n:
        return "energy"
    if "power_ap" in n or "power_rp" in n or n.startswith("sj_"):
        return "power"
    if "vit_anomaly" in n:
        return "cnc_anomaly"
    if "extrusion" in n:
        return "extrusion"
    return "general"


def detect_process_tag(file_name: str, module_type: str, source_type: str) -> str:
    n = file_name.lower()

    if source_type == "knowledge":
        if module_type == "tariff_knowledge":
            return "shared_knowledge"
        if "cnc" in n:
            return "cnc"
        if "extrusion" in n or "plastic_extrusion" in n:
            return "extrusion"
        return "shared_knowledge"

    if source_type == "tool":
        return "shared_knowledge"

    if module_type in {"power", "power_factor", "voltage", "energy", "cnc_anomaly"}:
        return "cnc"
    if module_type == "extrusion":
        return "extrusion"
    return "general"


def detect_region_tag(file_name: str, source_type: str) -> str:
    n = file_name.lower()

    if source_type in {"knowledge", "tool"}:
        if "korea" in n or "kepco" in n or "전기요금" in n or "time_of_use" in n or "time-of-use" in n:
            return "korea"
        if "texas" in n:
            return "us_texas"
        if "maharashtra" in n:
            return "india_maharashtra"
        return "general"

    return "general"


def document_allowed_for_question(question_type: str, module_type: str, process_tag: str) -> bool:
    if question_type == "cost":
        return (
            module_type in {"power", "power_factor", "voltage", "energy", "general", "tariff_knowledge", "tariff_calculation"}
            and process_tag in {"cnc", "shared_knowledge", "general"}
        )

    if question_type == "cnc":
        return process_tag in {"cnc", "shared_knowledge", "general"}

    if question_type == "extrusion":
        return (
            process_tag in {"extrusion", "shared_knowledge", "general"}
            and module_type in {"extrusion", "general"}
        )

    if question_type == "quality":
        return (
            process_tag in {"cnc", "extrusion", "shared_knowledge", "general"}
            and module_type in {
                "cnc_anomaly", "extrusion", "power", "power_factor", "voltage", "energy", "general", "tariff_knowledge"
            }
        )

    if question_type == "factory":
        return True

    return True

def chunk_text_by_paragraphs(text: str, max_chars: int = 1800) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks = []
    cur = ""
    for p in paragraphs:
        if len(cur) + len(p) + 2 <= max_chars:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                chunks.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                start = 0
                while start < len(p):
                    chunks.append(p[start:start + max_chars])
                    start += max_chars
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks


def pick_keys(d: Dict[str, Any], keys: List[str]) -> Dict[str, Any]:
    return {k: d[k] for k in keys if k in d}


def compact_result_content(content: dict) -> dict:
    if not isinstance(content, dict):
        return {"raw": content}

    compact = {}
    compact.update(pick_keys(content, [
        "company", "process_name", "module_name", "model_name", "task_name", "target", "source_csv", "saved_at"
    ]))

    for block in [
        "indicator_summary", "metrics", "performance_summary", "best_threshold_result",
        "window_level_metrics_best_thr", "prediction_summary", "evidence", "top_abnormal_intervals",
        "top_abnormal_windows", "top_abnormal_files", "top_error_intervals",
        "signal_context_summary", "llm_evidence_packet",
    ]:
        if block in content:
            compact[block] = content[block]

    return compact if compact else content


def json_block_chunks(file_name: str, content: dict) -> List[Tuple[str, dict]]:
    chunks: List[Tuple[str, dict]] = []
    compact = compact_result_content(content)
    meta = pick_keys(compact, [
        "company", "process_name", "module_name", "model_name", "task_name", "target", "source_csv", "saved_at"
    ])

    important_blocks = [
        "indicator_summary", "prediction_summary", "performance_summary", "evidence",
        "best_threshold_result", "window_level_metrics_best_thr", "top_abnormal_intervals",
        "top_abnormal_windows", "top_abnormal_files", "top_error_intervals",
        "signal_context_summary", "llm_evidence_packet", "metrics",
    ]

    for block_name in important_blocks:
        if block_name in compact:
            payload = {
                "file_name": file_name,
                "block_name": block_name,
                "meta": meta,
                "content": compact[block_name],
            }
            chunks.append((f"{file_name}::{block_name}", payload))

    if not chunks:
        payload = {
            "file_name": file_name,
            "block_name": "full_compact",
            "meta": meta,
            "content": compact,
        }
        chunks.append((f"{file_name}::full_compact", payload))

    return chunks

def load_embedding_cache(cache_path: str) -> Dict[str, Any]:
    if os.path.exists(cache_path):
        try:
            return load_json(cache_path)
        except Exception:
            return {}
    return {}


def save_embedding_cache(cache_path: str, cache: Dict[str, Any]):
    save_json(cache_path, cache)


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]


def build_documents(root_dir: str) -> List[dict]:
    knowledge_dir = os.path.join(root_dir, "knowledge")
    results_dir = os.path.join(root_dir, "results")

    docs: List[dict] = []

    if os.path.exists(knowledge_dir):
        for file_name in sorted(os.listdir(knowledge_dir)):
            if not file_name.lower().endswith(".txt"):
                continue

            file_path = os.path.join(knowledge_dir, file_name)
            text = load_text(file_path)
            chunks = chunk_text_by_paragraphs(text)

            module_type = detect_module_type_from_name(file_name, "knowledge")
            process_tag = detect_process_tag(file_name, module_type, "knowledge")
            region_tag = detect_region_tag(file_name, "knowledge")

            for idx, chunk in enumerate(chunks, start=1):
                docs.append({
                    "doc_id": f"knowledge::{file_name}::chunk_{idx}",
                    "source_type": "knowledge",
                    "file_name": file_name,
                    "module_type": module_type,
                    "process_tag": process_tag,
                    "region_tag": region_tag,
                    "title": f"{file_name} / chunk {idx}",
                    "text": chunk,
                    "metadata": {"chunk_index": idx}
                })

    if os.path.exists(results_dir):
        for file_name in sorted(os.listdir(results_dir)):
            if not file_name.lower().endswith(".json"):
                continue

            file_path = os.path.join(results_dir, file_name)
            content = load_json(file_path)
            blocks = json_block_chunks(file_name, content)

            module_type = detect_module_type_from_name(file_name, "result")
            process_tag = detect_process_tag(file_name, module_type, "result")
            region_tag = detect_region_tag(file_name, "result")

            for idx, (title, payload) in enumerate(blocks, start=1):
                text = json.dumps(payload, ensure_ascii=False, indent=2)
                docs.append({
                    "doc_id": f"result::{file_name}::block_{idx}",
                    "source_type": "result",
                    "file_name": file_name,
                    "module_type": module_type,
                    "process_tag": process_tag,
                    "region_tag": region_tag,
                    "title": title,
                    "text": text,
                    "metadata": {
                        "block_index": idx,
                        "block_name": payload.get("block_name")
                    }
                })

    return docs


def build_or_load_index(root_dir: str) -> List[dict]:
    cache_dir = os.path.join(root_dir, CACHE_DIR_NAME)
    ensure_dir(cache_dir)

    cache_path = os.path.join(cache_dir, EMBED_CACHE_FILE)
    cache = load_embedding_cache(cache_path)

    docs = build_documents(root_dir)

    texts_to_embed = []
    doc_ids_to_embed = []

    for doc in docs:
        text_hash = stable_hash(doc["text"])
        doc["text_hash"] = text_hash
        cached = cache.get(doc["doc_id"])
        if cached and cached.get("text_hash") == text_hash and "embedding" in cached:
            doc["embedding"] = cached["embedding"]
        else:
            texts_to_embed.append(doc["text"])
            doc_ids_to_embed.append(doc["doc_id"])

    if texts_to_embed:
        print(f"[RAG] 새로 임베딩할 chunk 수: {len(texts_to_embed)}")
        embeddings = embed_texts(texts_to_embed)
        emb_map = dict(zip(doc_ids_to_embed, embeddings))

        for doc in docs:
            if "embedding" not in doc:
                emb = emb_map[doc["doc_id"]]
                doc["embedding"] = emb
                cache[doc["doc_id"]] = {
                    "text_hash": doc["text_hash"],
                    "embedding": emb,
                    "file_name": doc["file_name"],
                    "source_type": doc["source_type"],
                    "module_type": doc["module_type"],
                    "process_tag": doc["process_tag"],
                    "region_tag": doc.get("region_tag", "general"),
                    "title": doc["title"],
                }
        save_embedding_cache(cache_path, cache)
    else:
        print("[RAG] 기존 임베딩 캐시 사용")

    return docs

def score_documents(user_question: str, question_type: str, docs: List[dict]) -> List[Tuple[float, dict]]:
    query_embedding = embed_texts([user_question])[0]
    scored_docs = []
    question_region = extract_region_from_question(user_question)

    for doc in docs:
        if not document_allowed_for_question(question_type, doc["module_type"], doc["process_tag"]):
            continue

        base_score = cosine_similarity(query_embedding, doc["embedding"])
        bonus = 0.0

        if question_type == "cnc":
            if doc["source_type"] == "result" and doc["module_type"] == "cnc_anomaly":
                bonus += 0.22
            elif doc["source_type"] == "result" and doc["module_type"] in {"power", "power_factor", "voltage", "energy"}:
                bonus += 0.08
            elif doc["source_type"] == "knowledge" and doc["process_tag"] == "cnc":
                bonus += 0.03

            block_name = doc.get("metadata", {}).get("block_name", "")
            if doc["source_type"] == "result" and doc["module_type"] == "cnc_anomaly":
                if block_name in {"indicator_summary", "evidence", "llm_evidence_packet", "window_level_metrics_best_thr"}:
                    bonus += 0.06

        elif question_type == "extrusion":
            if doc["source_type"] == "result" and doc["module_type"] == "extrusion":
                bonus += 0.15

        elif question_type == "cost":
            direct_tariff_question = is_direct_tariff_calculation_question(user_question)

            if doc["source_type"] == "knowledge" and doc["module_type"] == "tariff_knowledge":
                bonus += 0.30

            if direct_tariff_question:
                if doc["source_type"] == "result" and doc["module_type"] != "energy":
                    bonus -= 0.30
                if doc["source_type"] == "result" and doc["module_type"] == "energy":
                    bonus -= 0.05
            else:
                if doc["source_type"] == "result" and doc["module_type"] in {"power", "power_factor", "voltage", "energy"}:
                    bonus += 0.10

                block_name = doc.get("metadata", {}).get("block_name", "")
                if doc["module_type"] == "power_factor" and block_name in {"indicator_summary", "evidence"}:
                    bonus += 0.05
                if doc["module_type"] == "energy" and block_name in {"indicator_summary", "evidence"}:
                    bonus += 0.08
                if doc["module_type"] == "voltage" and block_name == "evidence":
                    bonus += 0.03

            if question_region:
                if doc["source_type"] == "knowledge" and doc.get("region_tag") == question_region:
                    bonus += 0.18
                elif doc["source_type"] == "knowledge" and doc.get("region_tag") not in {question_region, "general"}:
                    bonus -= 0.05

        elif question_type == "factory":
            block_name = doc.get("metadata", {}).get("block_name", "")
            if doc["source_type"] == "result" and doc["module_type"] == "extrusion":
                if block_name in {"indicator_summary", "evidence", "llm_evidence_packet"}:
                    bonus += 0.08
            if doc["source_type"] == "result" and doc["module_type"] == "power_factor":
                if block_name in {"indicator_summary", "evidence"}:
                    bonus += 0.07
            if doc["source_type"] == "result" and doc["module_type"] == "voltage":
                if block_name == "evidence":
                    bonus += 0.10
                elif block_name == "indicator_summary":
                    bonus += 0.05
            if doc["source_type"] == "result" and doc["module_type"] == "cnc_anomaly":
                if block_name in {"indicator_summary", "evidence", "llm_evidence_packet"}:
                    bonus += 0.04
            if doc["source_type"] == "result" and doc["module_type"] == "energy":
                if block_name in {"indicator_summary", "evidence"}:
                    bonus += 0.03

        final_score = base_score + bonus
        scored_docs.append((final_score, doc))

    scored_docs.sort(key=lambda x: x[0], reverse=True)
    return scored_docs


def select_mandatory_docs(question_type: str, scored_docs: List[Tuple[float, dict]], user_question: str) -> List[dict]:
    selected = []
    selected_ids = set()
    question_region = extract_region_from_question(user_question)

    def add_first_match(predicate):
        for score, doc in scored_docs:
            if doc["doc_id"] in selected_ids:
                continue
            if predicate(doc):
                d = dict(doc)
                d["score"] = score
                selected.append(d)
                selected_ids.add(doc["doc_id"])
                return True
        return False

    if question_type == "cnc":
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "cnc_anomaly")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "power")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "power_factor")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "voltage")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "energy")
        add_first_match(lambda d: d["source_type"] == "knowledge" and d["process_tag"] == "cnc")
        return selected

    if question_type == "extrusion":
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "extrusion")
        add_first_match(lambda d: d["source_type"] == "knowledge" and d["process_tag"] == "extrusion")
        return selected

    if question_type == "cost":
        direct_tariff_question = is_direct_tariff_calculation_question(user_question)

        add_first_match(lambda d: d["source_type"] == "knowledge" and d["module_type"] == "tariff_knowledge")

        if question_region:
            add_first_match(lambda d: d["source_type"] == "knowledge" and d.get("region_tag") == question_region)

        if direct_tariff_question:
            return selected

        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "energy")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "power")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "power_factor")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "voltage")
        return selected

    if question_type == "quality":
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "cnc_anomaly")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "extrusion")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] in {"power", "power_factor", "voltage", "energy"})
        return selected

    if question_type == "factory":
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "extrusion")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "power_factor")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "voltage")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "energy")
        add_first_match(lambda d: d["source_type"] == "result" and d["module_type"] == "cnc_anomaly")
        return selected

    return selected


def retrieve_relevant_chunks(user_question: str, question_type: str, docs: List[dict], top_k: int = TOP_K) -> List[dict]:
    scored_docs = score_documents(user_question, question_type, docs)
    selected = select_mandatory_docs(question_type, scored_docs, user_question)
    selected_ids = {d["doc_id"] for d in selected}

    if question_type == "cnc":
        min_result_docs = 7
        min_knowledge_docs = 1
    elif question_type == "extrusion":
        min_result_docs = 6
        min_knowledge_docs = 2
    elif question_type == "cost":
        if is_direct_tariff_calculation_question(user_question):
            min_result_docs = 0
            min_knowledge_docs = 2
        else:
            min_result_docs = 6
            min_knowledge_docs = 2
    elif question_type == "factory":
        min_result_docs = 7
        min_knowledge_docs = 2
    else:
        min_result_docs = MIN_RESULT_DOCS
        min_knowledge_docs = MIN_KNOWLEDGE_DOCS

    result_count = sum(1 for d in selected if d["source_type"] == "result")
    knowledge_count = sum(1 for d in selected if d["source_type"] == "knowledge")

    for score, doc in scored_docs:
        if doc["doc_id"] in selected_ids:
            continue
        d = dict(doc)
        d["score"] = score

        if doc["source_type"] == "result" and result_count < min_result_docs:
            selected.append(d)
            selected_ids.add(doc["doc_id"])
            result_count += 1
        elif doc["source_type"] == "knowledge" and knowledge_count < min_knowledge_docs:
            selected.append(d)
            selected_ids.add(doc["doc_id"])
            knowledge_count += 1

        if len(selected) >= top_k:
            break

    if len(selected) < top_k:
        for score, doc in scored_docs:
            if doc["doc_id"] in selected_ids:
                continue
            if question_type == "cost" and is_direct_tariff_calculation_question(user_question):
                if not (doc["source_type"] == "knowledge" and doc["module_type"] == "tariff_knowledge"):
                    continue
            d = dict(doc)
            d["score"] = score
            selected.append(d)
            selected_ids.add(doc["doc_id"])
            if len(selected) >= top_k:
                break

    return selected[:top_k]

def get_season_from_timestamp(ts: pd.Timestamp) -> str:
    month = int(ts.month)
    if month in [7, 8]:
        return "summer"
    if month in [3, 4, 5, 6, 9, 10]:
        return "spring_fall"
    return "winter"


def time_to_minutes(ts: pd.Timestamp) -> int:
    return int(ts.hour) * 60 + int(ts.minute)


def in_interval(minutes: int, start_hm: str, end_hm: str) -> bool:
    sh, sm = map(int, start_hm.split(":"))
    eh, em = map(int, end_hm.split(":"))
    start = sh * 60 + sm
    end = eh * 60 + em
    if start < end:
        return start <= minutes < end
    return minutes >= start or minutes < end


def assign_load_period_by_kepco(ts: pd.Timestamp, apply_saturday_rule: bool = True, is_public_holiday: bool = False) -> str:
    if is_public_holiday:
        return "off_peak"

    season = get_season_from_timestamp(ts)
    minutes = time_to_minutes(ts)

    if in_interval(minutes, "23:00", "09:00"):
        period = "off_peak"
    else:
        if season in {"summer", "spring_fall"}:
            if in_interval(minutes, "11:00", "12:00") or in_interval(minutes, "13:00", "17:00"):
                period = "peak_load"
            else:
                period = "mid_load"
        else:
            if (
                in_interval(minutes, "10:00", "12:00")
                or in_interval(minutes, "17:00", "20:00")
                or in_interval(minutes, "22:00", "23:00")
            ):
                period = "peak_load"
            else:
                period = "mid_load"

    if apply_saturday_rule and ts.weekday() == 5 and period == "peak_load":
        period = "mid_load"

    return period


def find_first_existing_data_file(root_dir: str) -> Optional[str]:
    if RAW_DATA_EXPLICIT_PATH and os.path.exists(RAW_DATA_EXPLICIT_PATH):
        return RAW_DATA_EXPLICIT_PATH

    allowed_ext = {".csv", ".xlsx", ".xls", ".json"}
    candidates = []

    for folder in RAW_DATA_DIR_CANDIDATES:
        data_dir = os.path.join(root_dir, folder)
        if not os.path.exists(data_dir):
            continue
        for dirpath, _, filenames in os.walk(data_dir):
            for file_name in filenames:
                ext = os.path.splitext(file_name)[1].lower()
                if ext in allowed_ext:
                    candidates.append(os.path.join(dirpath, file_name))

    def priority(path: str) -> int:
        n = os.path.basename(path).lower()
        if "cumulative_active_energy" in n or "energy" in n or "전력량" in n:
            return 0
        return 1

    candidates.sort(key=lambda p: (priority(p), p))
    return candidates[0] if candidates else None


def load_table_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".csv":
        encodings = ["utf-8-sig", "utf-8", "cp949"]
        last_error = None

        for enc in encodings:
            try:
                df = pd.read_csv(path, encoding=enc)

                if AUTO_RETRY_SKIPROWS_FOR_DEVICE_TITLE:
                    should_retry_skiprows = False

                    if len(df.columns) == 1:
                        should_retry_skiprows = True

                    if any(str(c).lower().startswith("unnamed") for c in df.columns):
                        should_retry_skiprows = True

                    try:
                        with open(path, "r", encoding=enc) as raw_f:
                            first_line = raw_f.readline().strip()
                            second_line = raw_f.readline().strip()
                        if ("," not in first_line) and ("," in second_line) and ("시간" in second_line or "time" in second_line.lower()):
                            should_retry_skiprows = True
                    except Exception:
                        pass

                    if should_retry_skiprows:
                        df2 = pd.read_csv(path, encoding=enc, skiprows=1)
                        if len(df2.columns) >= 2 and not any(str(c).lower().startswith("unnamed") for c in df2.columns[:2]):
                            print(f"[DATA LOADER] CSV 첫 줄 장비명으로 판단되어 skiprows=1로 다시 읽었습니다. columns={list(df2.columns)}")
                            return df2

                return df
            except Exception as e:
                last_error = e

        raise ValueError(f"CSV 파일을 읽지 못했습니다: {last_error}")

    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    if ext == ".json":
        data = load_json(path)
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict):
            for key in ["records", "data", "results", "rows"]:
                if key in data and isinstance(data[key], list):
                    return pd.DataFrame(data[key])
            return pd.json_normalize(data)

    raise ValueError(f"지원하지 않는 파일 형식입니다: {path}")


def infer_energy_unit_multiplier(column_name: str) -> float:
    if not AUTO_ENERGY_UNIT_MULTIPLIER:
        return DEFAULT_ENERGY_UNIT_MULTIPLIER

    n = normalize_col_name(column_name)
    if "0.1kwh" in n or "0.1_kwh" in n or "0.1 kwh" in column_name.lower():
        return 0.1
    return DEFAULT_ENERGY_UNIT_MULTIPLIER


def detect_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    normalized_map = {normalize_col_name(c): c for c in columns}
    normalized_cols = list(normalized_map.keys())

    for cand in candidates:
        nc = normalize_col_name(cand)
        if nc in normalized_map:
            return normalized_map[nc]
        for col_norm in normalized_cols:
            if nc in col_norm:
                return normalized_map[col_norm]
    return None


def calculate_time_of_use_tariff_from_raw_data(
    root_dir: str,
    data_path: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    cumulative_energy_col: Optional[str] = None,
    apply_saturday_rule: bool = True,
    use_normalized_weight: bool = False,
) -> Dict[str, Any]:

    if data_path is None:
        data_path = find_first_existing_data_file(root_dir)

    if data_path is None or not os.path.exists(data_path):
        return {
            "tool_name": "calculate_time_of_use_tariff_from_raw_data",
            "status": "failed",
            "reason": f"No raw data file found. Checked RAW_DATA_EXPLICIT_PATH={RAW_DATA_EXPLICIT_PATH} and root_dir raw_data/, data/, inputs/.",
        }

    try:
        df = load_table_file(data_path)
    except Exception as e:
        return {
            "tool_name": "calculate_time_of_use_tariff_from_raw_data",
            "status": "failed",
            "data_path": data_path,
            "reason": f"Failed to load raw data: {e}",
        }

    if df.empty:
        return {
            "tool_name": "calculate_time_of_use_tariff_from_raw_data",
            "status": "failed",
            "data_path": data_path,
            "reason": "Raw data table is empty.",
        }

    columns = list(df.columns)
    timestamp_col = timestamp_col or detect_column(columns, TIMESTAMP_COL_CANDIDATES)
    cumulative_energy_col = cumulative_energy_col or detect_column(columns, CUMULATIVE_ENERGY_COL_CANDIDATES)

    if timestamp_col is None or cumulative_energy_col is None:
        return {
            "tool_name": "calculate_time_of_use_tariff_from_raw_data",
            "status": "failed",
            "data_path": data_path,
            "available_columns": columns,
            "reason": "Could not detect timestamp column or cumulative energy column. Set timestamp_col and cumulative_energy_col manually.",
        }

    work = df[[timestamp_col, cumulative_energy_col]].copy()
    work.rename(columns={timestamp_col: "timestamp", cumulative_energy_col: "cumulative_active_energy"}, inplace=True)

    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    if work["timestamp"].isna().mean() > 0.5:
        work["timestamp"] = pd.to_datetime(work["timestamp"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    energy_unit_multiplier = infer_energy_unit_multiplier(cumulative_energy_col)
    work["cumulative_active_energy_raw"] = pd.to_numeric(work["cumulative_active_energy"], errors="coerce")
    work["cumulative_active_energy"] = work["cumulative_active_energy_raw"] * energy_unit_multiplier
    work = work.dropna(subset=["timestamp", "cumulative_active_energy"]).sort_values("timestamp").reset_index(drop=True)

    if len(work) < 2:
        return {
            "tool_name": "calculate_time_of_use_tariff_from_raw_data",
            "status": "failed",
            "data_path": data_path,
            "timestamp_col": timestamp_col,
            "cumulative_energy_col": cumulative_energy_col,
            "reason": "Not enough valid rows after parsing timestamp and cumulative energy.",
        }

    work["interval_energy_kWh"] = work["cumulative_active_energy"].diff()
    negative_count = int((work["interval_energy_kWh"] < 0).sum())

    work.loc[work["interval_energy_kWh"] < 0, "interval_energy_kWh"] = pd.NA
    work = work.dropna(subset=["interval_energy_kWh"])
    work = work[work["interval_energy_kWh"] >= 0].copy()

    if work.empty:
        return {
            "tool_name": "calculate_time_of_use_tariff_from_raw_data",
            "status": "failed",
            "data_path": data_path,
            "reason": "No valid positive interval energy after differencing cumulative energy.",
        }

    work["season"] = work["timestamp"].apply(get_season_from_timestamp)
    work["load_period"] = work["timestamp"].apply(lambda x: assign_load_period_by_kepco(x, apply_saturday_rule=apply_saturday_rule))

    def get_rate(row):
        if use_normalized_weight:
            return KEPCO_INDUSTRIAL_B_HVA_OPTION1["normalized_weights"][row["season"]][row["load_period"]]
        return KEPCO_INDUSTRIAL_B_HVA_OPTION1["rates_KRW_per_kWh"][row["season"]][row["load_period"]]

    work["tariff_rate"] = work.apply(get_rate, axis=1)
    work["interval_cost"] = work["interval_energy_kWh"] * work["tariff_rate"]

    total_energy = float(work["interval_energy_kWh"].sum())
    total_cost = float(work["interval_cost"].sum())
    average_energy_charge_rate = (total_cost / total_energy) if total_energy > 0 else 0.0
    first_ts = work["timestamp"].min()
    last_ts = work["timestamp"].max()

    by_season_period = (
        work.groupby(["season", "load_period"], dropna=False)
        .agg(
            interval_count=("interval_energy_kWh", "size"),
            energy_kWh=("interval_energy_kWh", "sum"),
            cost=("interval_cost", "sum"),
        )
        .reset_index()
    )
    by_season_period["energy_ratio"] = by_season_period["energy_kWh"] / total_energy if total_energy > 0 else 0.0
    by_season_period["cost_ratio"] = by_season_period["cost"] / total_cost if total_cost > 0 else 0.0
    by_season_period["energy_share_percent"] = by_season_period["energy_ratio"] * 100.0
    by_season_period["cost_share_percent"] = by_season_period["cost_ratio"] * 100.0

    by_load_period = (
        work.groupby("load_period", dropna=False)
        .agg(
            interval_count=("interval_energy_kWh", "size"),
            energy_kWh=("interval_energy_kWh", "sum"),
            cost=("interval_cost", "sum"),
        )
        .reset_index()
    )
    by_load_period["energy_ratio"] = by_load_period["energy_kWh"] / total_energy if total_energy > 0 else 0.0
    by_load_period["cost_ratio"] = by_load_period["cost"] / total_cost if total_cost > 0 else 0.0
    by_load_period["energy_share_percent"] = by_load_period["energy_ratio"] * 100.0
    by_load_period["cost_share_percent"] = by_load_period["cost_ratio"] * 100.0

    load_period_order = ["off_peak", "mid_load", "peak_load"]
    energy_by_load_period_kWh = {
        period: float(by_load_period.loc[by_load_period["load_period"] == period, "energy_kWh"].sum())
        for period in load_period_order
    }
    cost_by_load_period = {
        period: float(by_load_period.loc[by_load_period["load_period"] == period, "cost"].sum())
        for period in load_period_order
    }
    interval_count_by_load_period = {
        period: int(by_load_period.loc[by_load_period["load_period"] == period, "interval_count"].sum())
        for period in load_period_order
    }
    energy_share_by_load_period_percent = {
        period: pct(energy_by_load_period_kWh[period] / total_energy) if total_energy > 0 else 0.0
        for period in load_period_order
    }
    cost_share_by_load_period_percent = {
        period: pct(cost_by_load_period[period] / total_cost) if total_cost > 0 else 0.0
        for period in load_period_order
    }

    work["month"] = work["timestamp"].dt.to_period("M").astype(str)
    by_month = (
        work.groupby("month", dropna=False)
        .agg(
            energy_kWh=("interval_energy_kWh", "sum"),
            cost=("interval_cost", "sum"),
            interval_count=("interval_energy_kWh", "size"),
        )
        .reset_index()
    )

    evidence = {
        "tool_name": "calculate_time_of_use_tariff_from_raw_data",
        "status": "success",
        "calculation_scope": "original_schedule_only",
        "data_path": data_path,
        "detected_columns": {
            "timestamp_col": timestamp_col,
            "cumulative_energy_col": cumulative_energy_col,
            "energy_unit_multiplier_applied": energy_unit_multiplier,
        },
        "tariff_assumption": KEPCO_INDUSTRIAL_B_HVA_OPTION1,
        "rate_mode": "normalized_weight" if use_normalized_weight else "KRW_per_kWh",
        "apply_saturday_rule": apply_saturday_rule,
        "public_holiday_rule": "not_applied_in_this_test; provide holiday calendar if needed",
        "data_quality": {
            "valid_interval_count": int(len(work)),
            "negative_diff_count_treated_as_reset_or_invalid": negative_count,
            "energy_unit_note": "AUTO_ENERGY_UNIT_MULTIPLIER is set to False. CSV values are treated as already expressed in kWh; no 0.1 multiplier is applied even if the column name contains (0.1kwh).",
            "first_timestamp": str(first_ts),
            "last_timestamp": str(last_ts),
        },
        "summary": {
            "total_interval_energy_kWh": round(total_energy, 4),
            "total_time_of_use_energy_charge_KRW": round(total_cost, 2),
            "total_time_of_use_energy_charge": round(total_cost, 2),
            "average_energy_charge_rate_KRW_per_kWh": round(average_energy_charge_rate, 2),
            "energy_charge_scope_note": "Energy charge only. Basic charge, demand charge, VAT, fund surcharge, and public holiday correction are not included in this first test.",
            "energy_by_load_period_kWh": round_value(energy_by_load_period_kWh, 4),
            "energy_share_by_load_period_percent": energy_share_by_load_period_percent,
            "cost_by_load_period_KRW": round_value(cost_by_load_period, 2),
            "cost_by_load_period": round_value(cost_by_load_period, 2),
            "cost_share_by_load_period_percent": cost_share_by_load_period_percent,
            "interval_count_by_load_period": interval_count_by_load_period,
            "peak_load_energy_kWh": round(energy_by_load_period_kWh["peak_load"], 4),
            "mid_load_energy_kWh": round(energy_by_load_period_kWh["mid_load"], 4),
            "off_peak_energy_kWh": round(energy_by_load_period_kWh["off_peak"], 4),
            "peak_load_energy_ratio": round(energy_by_load_period_kWh["peak_load"] / total_energy, 6) if total_energy > 0 else 0.0,
            "mid_load_energy_ratio": round(energy_by_load_period_kWh["mid_load"] / total_energy, 6) if total_energy > 0 else 0.0,
            "off_peak_energy_ratio": round(energy_by_load_period_kWh["off_peak"] / total_energy, 6) if total_energy > 0 else 0.0,
        },
        "by_load_period": round_value(by_load_period.to_dict(orient="records"), 4),
        "by_season_and_load_period": round_value(by_season_period.to_dict(orient="records"), 4),
        "by_month": round_value(by_month.to_dict(orient="records"), 4),
        "llm_evidence_packet": {
            "direct_evidence": [
                "Interval energy was calculated by differencing cumulative active energy.",
                "Each timestamp was assigned to off-peak, mid-load, or peak-load periods according to KEPCO time-of-use rules.",
                "This tool output represents deterministic numerical evidence for the original schedule only."
            ],
            "interpretation_boundary": [
                "This result does not yet include virtual schedule shifting.",
                "Cost-aware intervention requires a separate rescheduling function that moves selected intervals to lower-tariff periods.",
                "Basic charge and demand charge are not optimized in this first tool test."
            ]
        }
    }

    evidence["concise_tool_summary_for_llm"] = {
        "status": evidence["status"],
        "calculation_scope": evidence["calculation_scope"],
        "tariff_assumption_kr": evidence["tariff_assumption"]["tariff_name_kr"],
        "analysis_period": {
            "first_timestamp": evidence["data_quality"]["first_timestamp"],
            "last_timestamp": evidence["data_quality"]["last_timestamp"],
        },
        "valid_interval_count": evidence["data_quality"]["valid_interval_count"],
        "total_interval_energy_kWh": evidence["summary"]["total_interval_energy_kWh"],
        "total_time_of_use_energy_charge_KRW": evidence["summary"]["total_time_of_use_energy_charge_KRW"],
        "average_energy_charge_rate_KRW_per_kWh": evidence["summary"]["average_energy_charge_rate_KRW_per_kWh"],
        "energy_charge_scope_note": evidence["summary"]["energy_charge_scope_note"],
        "energy_by_load_period_kWh": evidence["summary"]["energy_by_load_period_kWh"],
        "energy_share_by_load_period_percent": evidence["summary"]["energy_share_by_load_period_percent"],
        "cost_by_load_period": evidence["summary"]["cost_by_load_period"],
        "cost_share_by_load_period_percent": evidence["summary"]["cost_share_by_load_period_percent"],
        "public_holiday_rule": evidence["public_holiday_rule"],
        "apply_saturday_rule": evidence["apply_saturday_rule"],
    }

    out_dir = os.path.join(root_dir, TOOL_OUTPUT_DIR_NAME)
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, TOOL_EVIDENCE_FILE)
    save_json(out_path, evidence)
    evidence["saved_evidence_path"] = out_path


    return evidence


def _prepare_time_of_use_work_table(
    root_dir: str,
    data_path: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    cumulative_energy_col: Optional[str] = None,
    apply_saturday_rule: bool = True,
    use_normalized_weight: bool = False,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:

    if data_path is None:
        data_path = find_first_existing_data_file(root_dir)

    if data_path is None or not os.path.exists(data_path):
        return None, {
            "status": "failed",
            "reason": f"No raw data file found. Checked RAW_DATA_EXPLICIT_PATH={RAW_DATA_EXPLICIT_PATH} and root_dir raw_data/, data/, inputs/.",
        }

    try:
        df = load_table_file(data_path)
    except Exception as e:
        return None, {"status": "failed", "data_path": data_path, "reason": f"Failed to load raw data: {e}"}

    if df.empty:
        return None, {"status": "failed", "data_path": data_path, "reason": "Raw data table is empty."}

    columns = list(df.columns)
    timestamp_col = timestamp_col or detect_column(columns, TIMESTAMP_COL_CANDIDATES)
    cumulative_energy_col = cumulative_energy_col or detect_column(columns, CUMULATIVE_ENERGY_COL_CANDIDATES)

    if timestamp_col is None or cumulative_energy_col is None:
        return None, {
            "status": "failed",
            "data_path": data_path,
            "available_columns": columns,
            "reason": "Could not detect timestamp column or cumulative energy column. Set timestamp_col and cumulative_energy_col manually.",
        }

    work = df[[timestamp_col, cumulative_energy_col]].copy()
    work.rename(columns={timestamp_col: "timestamp", cumulative_energy_col: "cumulative_active_energy"}, inplace=True)
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    if work["timestamp"].isna().mean() > 0.5:
        work["timestamp"] = pd.to_datetime(work["timestamp"], format="%Y.%m.%d %H:%M:%S", errors="coerce")

    energy_unit_multiplier = infer_energy_unit_multiplier(cumulative_energy_col)
    work["cumulative_active_energy_raw"] = pd.to_numeric(work["cumulative_active_energy"], errors="coerce")
    work["cumulative_active_energy"] = work["cumulative_active_energy_raw"] * energy_unit_multiplier
    work = work.dropna(subset=["timestamp", "cumulative_active_energy"]).sort_values("timestamp").reset_index(drop=True)

    if len(work) < 2:
        return None, {
            "status": "failed",
            "data_path": data_path,
            "timestamp_col": timestamp_col,
            "cumulative_energy_col": cumulative_energy_col,
            "reason": "Not enough valid rows after parsing timestamp and cumulative energy.",
        }

    work["interval_energy_kWh"] = work["cumulative_active_energy"].diff()
    negative_count = int((work["interval_energy_kWh"] < 0).sum())
    work.loc[work["interval_energy_kWh"] < 0, "interval_energy_kWh"] = pd.NA
    work = work.dropna(subset=["interval_energy_kWh"])
    work = work[work["interval_energy_kWh"] >= 0].copy()

    if work.empty:
        return None, {"status": "failed", "data_path": data_path, "reason": "No valid positive interval energy after differencing cumulative energy."}

    work["season"] = work["timestamp"].apply(get_season_from_timestamp)
    work["load_period"] = work["timestamp"].apply(lambda x: assign_load_period_by_kepco(x, apply_saturday_rule=apply_saturday_rule))

    def get_rate(row):
        if use_normalized_weight:
            return KEPCO_INDUSTRIAL_B_HVA_OPTION1["normalized_weights"][row["season"]][row["load_period"]]
        return KEPCO_INDUSTRIAL_B_HVA_OPTION1["rates_KRW_per_kWh"][row["season"]][row["load_period"]]

    work["tariff_rate"] = work.apply(get_rate, axis=1)
    work["interval_cost"] = work["interval_energy_kWh"] * work["tariff_rate"]

    diffs = work["timestamp"].diff().dt.total_seconds().dropna()
    median_seconds = float(diffs.median()) if not diffs.empty else 0.0
    interval_hours = median_seconds / 3600.0 if median_seconds > 0 else 0.0

    meta = {
        "status": "success",
        "data_path": data_path,
        "detected_columns": {
            "timestamp_col": timestamp_col,
            "cumulative_energy_col": cumulative_energy_col,
            "energy_unit_multiplier_applied": energy_unit_multiplier,
        },
        "negative_diff_count_treated_as_reset_or_invalid": negative_count,
        "estimated_interval_hours": interval_hours,
        "first_timestamp": str(work["timestamp"].min()),
        "last_timestamp": str(work["timestamp"].max()),
    }
    return work, meta


def generate_cost_aware_rescheduling_plan(
    root_dir: str,
    target_cost_KRW: float,
    current_date: Optional[pd.Timestamp] = None,
    data_path: Optional[str] = None,
    apply_saturday_rule: bool = True,
    prefer_next_billing_deferral: bool = True,
) -> Dict[str, Any]:

    if current_date is None:
        evidence = {
            "tool_name": "generate_cost_aware_rescheduling_plan",
            "status": "failed",
            "reason": "current_date is required for realistic scheduling. Ask with a sentence such as '오늘은 2026.04.23이야'.",
            "target_cost_KRW": round(float(target_cost_KRW), 2),
            "required_user_input": "current_date",
            "example_question": "오늘은 2026.04.23이야. Time-of-Use Electricity Tariff 기준으로 전기요금이 40000원이 넘는다면 스케줄링을 어떻게 해야 해?",
        }
        evidence["concise_tool_summary_for_llm"] = evidence.copy()
        out_dir = os.path.join(root_dir, TOOL_OUTPUT_DIR_NAME)
        ensure_dir(out_dir)
        out_path = os.path.join(out_dir, RESCHEDULING_EVIDENCE_FILE)
        save_json(out_path, evidence)
        evidence["saved_evidence_path"] = out_path
        return evidence

    work, meta = _prepare_time_of_use_work_table(
        root_dir=root_dir,
        data_path=data_path,
        apply_saturday_rule=apply_saturday_rule,
        use_normalized_weight=False,
    )

    if work is None:
        return {
            "tool_name": "generate_cost_aware_rescheduling_plan",
            "status": "failed",
            "target_cost_KRW": target_cost_KRW,
            "current_date": str(current_date),
            "reason": "Could not prepare TOU interval table.",
            "detail": meta,
        }

    first_ts = work["timestamp"].min()
    last_ts = work["timestamp"].max()
    interval_hours = float(meta.get("estimated_interval_hours", 0.0) or 0.0)

    current_date = pd.Timestamp(current_date).normalize()

    total_energy = float(work["interval_energy_kWh"].sum())
    original_cost = float(work["interval_cost"].sum())

    fixed_past = work[work["timestamp"] < current_date].copy()
    adjustable_future = work[work["timestamp"] >= current_date].copy()

    fixed_past_cost = float(fixed_past["interval_cost"].sum()) if not fixed_past.empty else 0.0
    adjustable_future_original_cost = float(adjustable_future["interval_cost"].sum()) if not adjustable_future.empty else 0.0
    fixed_past_energy = float(fixed_past["interval_energy_kWh"].sum()) if not fixed_past.empty else 0.0
    adjustable_future_energy = float(adjustable_future["interval_energy_kWh"].sum()) if not adjustable_future.empty else 0.0

    remaining_budget_for_adjustable_future = float(target_cost_KRW - fixed_past_cost)
    effective_future_budget_KRW = max(0.0, remaining_budget_for_adjustable_future)
    required_future_reduction = max(0.0, adjustable_future_original_cost - effective_future_budget_KRW)
    projected_total_cost_without_intervention = fixed_past_cost + adjustable_future_original_cost

    if current_date > last_ts:
        status_note = "current_date is after the available data period; no future adjustable interval exists."
    elif current_date <= first_ts:
        status_note = "current_date is at or before the first data timestamp; all intervals are treated as adjustable future intervals."
    else:
        status_note = "past intervals before current_date are fixed; intervals on/after current_date are adjustable."

    if projected_total_cost_without_intervention <= target_cost_KRW:
        evidence = {
            "tool_name": "generate_cost_aware_rescheduling_plan",
            "status": "success",
            "calculation_scope": "target_cost_rescheduling_with_current_date",
            "target_cost_KRW": round(float(target_cost_KRW), 2),
            "projected_total_cost_without_intervention_KRW": round(projected_total_cost_without_intervention, 2),
            "fixed_past_cost_KRW": round(fixed_past_cost, 2),
            "remaining_budget_for_adjustable_future_KRW": round(remaining_budget_for_adjustable_future, 2),
            "adjustable_future_original_cost_KRW": round(adjustable_future_original_cost, 2),
            "required_future_reduction_KRW": 0.0,
            "current_date": str(current_date),
            "target_met_without_intervention": True,
            "recommendation": "No schedule shift is required because the original TOU energy charge is already below the target cost.",
            "data_quality": meta,
        }
        evidence["concise_tool_summary_for_llm"] = evidence.copy()
        out_dir = os.path.join(root_dir, TOOL_OUTPUT_DIR_NAME)
        ensure_dir(out_dir)
        out_path = os.path.join(out_dir, RESCHEDULING_EVIDENCE_FILE)
        save_json(out_path, evidence)
        evidence["saved_evidence_path"] = out_path
        return evidence

    load_period_order = ["off_peak", "mid_load", "peak_load"]
    by_load = work.groupby("load_period").agg(
        energy_kWh=("interval_energy_kWh", "sum"),
        cost_KRW=("interval_cost", "sum"),
        interval_count=("interval_energy_kWh", "size"),
    ).reset_index()
    original_energy_by_load = {p: float(by_load.loc[by_load["load_period"] == p, "energy_kWh"].sum()) for p in load_period_order}
    original_cost_by_load = {p: float(by_load.loc[by_load["load_period"] == p, "cost_KRW"].sum()) for p in load_period_order}

    future_by_load = adjustable_future.groupby("load_period").agg(
        energy_kWh=("interval_energy_kWh", "sum"),
        cost_KRW=("interval_cost", "sum"),
        interval_count=("interval_energy_kWh", "size"),
    ).reset_index() if not adjustable_future.empty else pd.DataFrame(columns=["load_period", "energy_kWh", "cost_KRW", "interval_count"])
    future_energy_by_load = {p: float(future_by_load.loc[future_by_load["load_period"] == p, "energy_kWh"].sum()) for p in load_period_order}
    future_cost_by_load = {p: float(future_by_load.loc[future_by_load["load_period"] == p, "cost_KRW"].sum()) for p in load_period_order}

    def off_peak_rate_for_season(season: str) -> float:
        return KEPCO_INDUSTRIAL_B_HVA_OPTION1["rates_KRW_per_kWh"][season]["off_peak"]

    def make_shift_candidates(src: pd.DataFrame, periods: List[str]) -> pd.DataFrame:
        c = src[src["load_period"].isin(periods)].copy()
        if c.empty:
            return c
        c["destination_load_period"] = "off_peak"
        c["destination_rate"] = c["season"].apply(off_peak_rate_for_season)
        c["saving_if_shift_to_off_peak_KRW"] = c["interval_energy_kWh"] * (c["tariff_rate"] - c["destination_rate"])
        c = c[c["saving_if_shift_to_off_peak_KRW"] > 0].copy()
        c = c.sort_values(["timestamp", "saving_if_shift_to_off_peak_KRW"], ascending=[False, False]).reset_index(drop=True)
        return c

    def select_until_gap(candidates: pd.DataFrame, gap: float, saving_col: str) -> Tuple[pd.DataFrame, float]:
        if candidates.empty or gap <= 0:
            return candidates.iloc[0:0].copy(), 0.0
        selected_rows = []
        acc = 0.0
        for _, row in candidates.iterrows():
            selected_rows.append(row)
            acc += float(row[saving_col])
            if acc >= gap:
                break
        selected = pd.DataFrame(selected_rows)
        return selected, acc

    peak_candidates = make_shift_candidates(adjustable_future, ["peak_load"])
    urgent_peak_selected, urgent_peak_saving = select_until_gap(peak_candidates, required_future_reduction, "saving_if_shift_to_off_peak_KRW")
    remaining_after_peak = max(0.0, required_future_reduction - urgent_peak_saving)

    mid_candidates = make_shift_candidates(adjustable_future, ["mid_load"])
    urgent_mid_selected, urgent_mid_saving = select_until_gap(mid_candidates, remaining_after_peak, "saving_if_shift_to_off_peak_KRW")

    urgent_selected = pd.concat([urgent_peak_selected, urgent_mid_selected], ignore_index=True) if (not urgent_peak_selected.empty or not urgent_mid_selected.empty) else pd.DataFrame()
    urgent_total_saving = float(urgent_peak_saving + urgent_mid_saving)
    urgent_new_total_cost = fixed_past_cost + adjustable_future_original_cost - urgent_total_saving
    urgent_target_met = urgent_new_total_cost <= target_cost_KRW

    deferral_candidates = adjustable_future.copy()
    deferral_candidates = deferral_candidates[
        (deferral_candidates["interval_energy_kWh"] > 0) &
        (deferral_candidates["interval_cost"] > 0)
    ].copy()
    deferral_candidates = deferral_candidates.sort_values("timestamp", ascending=False).reset_index(drop=True)
    deferral_selected, deferral_saving = select_until_gap(deferral_candidates, required_future_reduction, "interval_cost")
    deferral_new_total_cost = fixed_past_cost + adjustable_future_original_cost - deferral_saving
    deferral_target_met = deferral_new_total_cost <= target_cost_KRW

    remaining_after_urgent = max(0.0, required_future_reduction - urgent_total_saving)
    combined_deferral_selected = pd.DataFrame()
    combined_deferral_saving = 0.0
    if remaining_after_urgent > 0 and prefer_next_billing_deferral and not urgent_selected.empty:
        hybrid_candidates = urgent_selected.copy()
        hybrid_candidates = hybrid_candidates[
            (hybrid_candidates["interval_energy_kWh"] > 0)
        ].copy()

        hybrid_candidates["adjusted_current_period_cost_after_shift_KRW"] = hybrid_candidates.apply(
            lambda row: float(row["interval_energy_kWh"] * off_peak_rate_for_season(row["season"])),
            axis=1
        )

        hybrid_candidates = hybrid_candidates[hybrid_candidates["adjusted_current_period_cost_after_shift_KRW"] > 0].copy()
        hybrid_candidates = hybrid_candidates.sort_values("timestamp", ascending=False).reset_index(drop=True)
        combined_deferral_selected, combined_deferral_saving = select_until_gap(
            hybrid_candidates,
            remaining_after_urgent,
            "adjusted_current_period_cost_after_shift_KRW"
        )
    combined_new_total_cost = urgent_new_total_cost - combined_deferral_saving
    combined_target_met = combined_new_total_cost <= target_cost_KRW

    def make_interval_key(row) -> Tuple[str, float, str]:
        return (str(row["timestamp"]), float(row["interval_energy_kWh"]), str(row["load_period"]))

    deferred_from_urgent_shift = pd.DataFrame()
    if not urgent_selected.empty and not combined_deferral_selected.empty:
        urgent_keys = {make_interval_key(r) for _, r in urgent_selected.iterrows()}
        mask = combined_deferral_selected.apply(lambda r: make_interval_key(r) in urgent_keys, axis=1)
        deferred_from_urgent_shift = combined_deferral_selected[mask].copy()

    deferred_from_urgent_shift_energy = float(deferred_from_urgent_shift["interval_energy_kWh"].sum()) if not deferred_from_urgent_shift.empty else 0.0
    deferred_from_urgent_shift_duration = float(len(deferred_from_urgent_shift) * interval_hours) if (not deferred_from_urgent_shift.empty and interval_hours) else 0.0

    initial_urgent_shift_energy = float(urgent_selected["interval_energy_kWh"].sum()) if not urgent_selected.empty else 0.0
    initial_urgent_shift_duration = float(len(urgent_selected) * interval_hours) if (not urgent_selected.empty and interval_hours) else 0.0
    final_off_peak_shift_energy = max(0.0, initial_urgent_shift_energy - deferred_from_urgent_shift_energy)
    final_off_peak_shift_duration = max(0.0, initial_urgent_shift_duration - deferred_from_urgent_shift_duration)

    split_consistency_check = {
        "initial_shift_candidate_duration_hours": round(initial_urgent_shift_duration, 2),
        "final_off_peak_duration_hours": round(final_off_peak_shift_duration, 2),
        "deferred_from_shift_duration_hours": round(deferred_from_urgent_shift_duration, 2),
        "duration_balance_error_hours": round(initial_urgent_shift_duration - final_off_peak_shift_duration - deferred_from_urgent_shift_duration, 6),
        "initial_shift_candidate_energy_kWh": round(initial_urgent_shift_energy, 4),
        "final_off_peak_energy_kWh": round(final_off_peak_shift_energy, 4),
        "deferred_from_shift_energy_kWh": round(deferred_from_urgent_shift_energy, 4),
        "energy_balance_error_kWh": round(initial_urgent_shift_energy - final_off_peak_shift_energy - deferred_from_urgent_shift_energy, 6),
    }

    def summarize_selected(df: pd.DataFrame, saving_col: str = "saving_if_shift_to_off_peak_KRW") -> Dict[str, Any]:
        if df is None or df.empty:
            return {
                "selected_interval_count": 0,
                "moved_energy_kWh": 0.0,
                "moved_duration_hours": 0.0,
                "estimated_saving_KRW": 0.0,
                "first_selected_timestamp": None,
                "last_selected_timestamp": None,
            }
        saving = float(df[saving_col].sum()) if saving_col in df.columns else float(df["interval_cost"].sum())
        return {
            "selected_interval_count": int(len(df)),
            "moved_energy_kWh": round(float(df["interval_energy_kWh"].sum()), 4),
            "moved_duration_hours": round(float(len(df) * interval_hours), 2) if interval_hours else None,
            "estimated_saving_KRW": round(saving, 2),
            "first_selected_timestamp": str(df["timestamp"].min()),
            "last_selected_timestamp": str(df["timestamp"].max()),
        }

    selected_preview_cols = ["timestamp", "load_period", "season", "interval_energy_kWh", "tariff_rate"]
    urgent_preview = []
    if not urgent_selected.empty:
        tmp = urgent_selected.copy()
        tmp["saving_KRW"] = tmp["saving_if_shift_to_off_peak_KRW"]
        urgent_preview.extend(round_value(tmp[selected_preview_cols + ["destination_load_period", "destination_rate", "saving_KRW"]].head(12).to_dict(orient="records"), 4))

    deferral_preview = []
    if not deferral_selected.empty:
        tmp = deferral_selected.copy()
        tmp["deferred_current_period_cost_reduction_KRW"] = tmp["interval_cost"]
        deferral_preview.extend(round_value(tmp[selected_preview_cols + ["deferred_current_period_cost_reduction_KRW"]].head(12).to_dict(orient="records"), 4))

    combined_deferral_preview = []
    if not combined_deferral_selected.empty:
        tmp = combined_deferral_selected.copy()
        tmp["deferred_current_period_cost_reduction_KRW"] = tmp["interval_cost"]
        combined_deferral_preview.extend(round_value(tmp[selected_preview_cols + ["deferred_current_period_cost_reduction_KRW"]].head(12).to_dict(orient="records"), 4))

    if urgent_target_met:
        recommended_action = "If jobs are urgent, shift the selected future peak/mid-load intervals to off-peak periods within the same billing period; next-month deferral is not required."
    elif deferral_target_met:
        recommended_action = "Within-period time shifting alone is insufficient. For non-urgent jobs, defer the latest future intervals to the next billing period to meet the target."
    elif combined_target_met:
        recommended_action = "Use a hybrid policy: shift urgent future peak/mid-load intervals to off-peak periods, then defer selected remaining non-urgent future intervals to the next billing period."
    else:
        recommended_action = "Even using all adjustable future intervals, the target cannot be fully met under the current assumptions. Reconsider the target, reduce future production load, or revise operational constraints."

    evidence = {
        "tool_name": "generate_cost_aware_rescheduling_plan",
        "status": "success",
        "calculation_scope": "target_cost_rescheduling_with_current_date",
        "tariff_assumption": KEPCO_INDUSTRIAL_B_HVA_OPTION1["tariff_name_kr"],
        "target_cost_KRW": round(float(target_cost_KRW), 2),
        "projected_total_cost_without_intervention_KRW": round(projected_total_cost_without_intervention, 2),
        "original_projected_total_cost_KRW": round(projected_total_cost_without_intervention, 2),
        "original_total_energy_kWh": round(total_energy, 4),
        "fixed_past_cost_KRW": round(fixed_past_cost, 2),
        "remaining_budget_for_adjustable_future_KRW": round(remaining_budget_for_adjustable_future, 2),
        "effective_future_budget_KRW": round(effective_future_budget_KRW, 2),
        "adjustable_future_original_cost_KRW": round(adjustable_future_original_cost, 2),
        "required_future_reduction_KRW": round(required_future_reduction, 2),
        "required_reduction_KRW": round(required_future_reduction, 2),
        "required_reduction_basis": "required_future_reduction = max(0, adjustable_future_original_cost - max(0, target_cost - fixed_past_cost))",
        "analysis_period": {"first_timestamp": str(first_ts), "last_timestamp": str(last_ts)},
        "current_date_assumption": {
            "current_date": str(current_date),
            "interpretation": "Intervals before current_date are fixed past operations; intervals on or after current_date are adjustable future operations.",
            "status_note": status_note,
        },
        "future_budgeting_logic": {
            "fixed_past_cost_is_not_adjustable": True,
            "future_budget_formula": "remaining_budget_for_adjustable_future = target_cost_KRW - fixed_past_cost_KRW",
            "decision_rule": "Do not try to reduce the already fixed past cost. Schedule only future work so that fixed_past_cost + adjusted_future_cost <= target_cost.",
            "remaining_budget_for_adjustable_future_KRW": round(remaining_budget_for_adjustable_future, 2),
            "effective_future_budget_KRW": round(effective_future_budget_KRW, 2),
            "adjustable_future_original_cost_KRW": round(adjustable_future_original_cost, 2),
            "required_future_reduction_KRW": round(required_future_reduction, 2),
            "fixed_past_already_exceeds_target": bool(remaining_budget_for_adjustable_future < 0),
        },
        "billing_status_split": {
            "fixed_past_period": {"start": str(first_ts), "end_before": str(current_date)},
            "adjustable_future_period": {"start": str(current_date), "end": str(last_ts)},
            "fixed_past_cost_KRW": round(fixed_past_cost, 2),
            "adjustable_future_original_cost_KRW": round(adjustable_future_original_cost, 2),
            "fixed_past_energy_kWh": round(fixed_past_energy, 4),
            "adjustable_future_energy_kWh": round(adjustable_future_energy, 4),
            "fixed_past_interval_count": int(len(fixed_past)),
            "adjustable_future_interval_count": int(len(adjustable_future)),
        },
        "original_energy_by_load_period_kWh": round_value(original_energy_by_load, 4),
        "original_cost_by_load_period_KRW": round_value(original_cost_by_load, 2),
        "adjustable_future_energy_by_load_period_kWh": round_value(future_energy_by_load, 4),
        "adjustable_future_cost_by_load_period_KRW": round_value(future_cost_by_load, 2),
        "strategy_A_urgent_jobs_within_billing_period": {
            "description": "For urgent jobs, do not move work to next month. Shift adjustable future peak-load intervals to off-peak periods first; if insufficient, also shift future mid-load intervals to off-peak periods.",
            "peak_to_off_peak": summarize_selected(urgent_peak_selected),
            "mid_to_off_peak_added_if_needed": summarize_selected(urgent_mid_selected),
            "total_shifted_energy_kWh": round(float(urgent_selected["interval_energy_kWh"].sum()), 4) if not urgent_selected.empty else 0.0,
            "total_shifted_duration_hours": round(float(len(urgent_selected) * interval_hours), 2) if (not urgent_selected.empty and interval_hours) else 0.0,
            "estimated_reduction_KRW": round(urgent_total_saving, 2),
            "estimated_new_total_cost_KRW": round(urgent_new_total_cost, 2),
            "remaining_gap_to_target_KRW": round(max(0.0, urgent_new_total_cost - target_cost_KRW), 2),
            "target_met": bool(urgent_target_met),
        },
        "strategy_B_non_urgent_jobs_next_billing_deferral": {
            "description": "For non-urgent jobs, defer the latest adjustable future intervals to the next billing period. This reduces current-period energy charge but does not eliminate energy consumption.",
            "deferral_summary": summarize_selected(deferral_selected, saving_col="interval_cost"),
            "estimated_current_period_reduction_KRW": round(deferral_saving, 2),
            "estimated_new_total_cost_KRW": round(deferral_new_total_cost, 2),
            "remaining_gap_to_target_KRW": round(max(0.0, deferral_new_total_cost - target_cost_KRW), 2),
            "target_met": bool(deferral_target_met),
            "warning": "Deferral is a billing-period load management strategy, not an energy-saving strategy.",
        },
        "strategy_C_hybrid_if_needed": {
            "description": "Apply within-period shifting for urgent-adjustable work first, then defer selected remaining non-urgent future intervals only if needed.",
            "urgent_shift_reduction_KRW": round(urgent_total_saving, 2),
            "additional_deferral_summary": summarize_selected(combined_deferral_selected, saving_col="adjusted_current_period_cost_after_shift_KRW"),
            "additional_deferral_reduction_KRW": round(combined_deferral_saving, 2),
            "deferred_from_initial_off_peak_shift": summarize_selected(deferred_from_urgent_shift, saving_col="adjusted_current_period_cost_after_shift_KRW"),
            "split_consistency_check": split_consistency_check,
            "final_off_peak_shift_after_deferral": {
                "moved_duration_hours": round(final_off_peak_shift_duration, 2),
                "moved_energy_kWh": round(final_off_peak_shift_energy, 4),
                "interpretation": "These are the initially shifted peak/mid-load intervals that remain scheduled in off-peak after removing intervals deferred to the next billing period."
            },
            "estimated_total_reduction_KRW": round(urgent_total_saving + combined_deferral_saving, 2),
            "estimated_new_total_cost_KRW": round(combined_new_total_cost, 2),
            "remaining_gap_to_target_KRW": round(max(0.0, combined_new_total_cost - target_cost_KRW), 2),
            "target_met": bool(combined_target_met),
        },
        "final_recommendation_summary": {
            "target_met_by_urgent_within_period_shift": bool(urgent_target_met),
            "target_met_by_non_urgent_deferral": bool(deferral_target_met),
            "target_met_by_hybrid_strategy": bool(combined_target_met),
            "recommended_action": recommended_action,
            "decision_rule": "Urgent due date -> Strategy A. Non-urgent due date -> Strategy B. Mixed due dates -> Strategy C.",
        },
        "selected_urgent_shift_preview_first_12": urgent_preview,
        "selected_deferral_preview_first_12": deferral_preview,
        "selected_hybrid_deferral_preview_first_12": combined_deferral_preview,
        "data_quality": meta,
    }

    strategy_A = evidence.get("strategy_A_urgent_jobs_within_billing_period", {})
    strategy_B = evidence.get("strategy_B_non_urgent_jobs_next_billing_deferral", {})
    strategy_C = evidence.get("strategy_C_hybrid_if_needed", {})

    def _fmt_num(v, digits=2):
        try:
            return f"{float(v):,.{digits}f}"
        except Exception:
            return "N/A"

    peak_sum = strategy_A.get("peak_to_off_peak", {}) or {}
    mid_sum = strategy_A.get("mid_to_off_peak_added_if_needed", {}) or {}
    def_sum = strategy_B.get("deferral_summary", {}) or {}
    hybrid_def_sum = strategy_C.get("additional_deferral_summary", {}) or {}
    final_off_peak_sum = strategy_C.get("final_off_peak_shift_after_deferral", {}) or {}

    if strategy_A.get("target_met", False):
        clear_conclusion_sentence = (
            f"결론: 오늘 이후 최대부하와 중간부하 작업을 경부하로 옮기는 것만으로 목표 { _fmt_num(target_cost_KRW, 0) }원 이하 달성이 가능합니다."
        )
    else:
        clear_conclusion_sentence = (
            f"결론: 오늘 이후 최대부하와 중간부하 작업을 모두 경부하로 옮겨도 목표 { _fmt_num(target_cost_KRW, 0) }원 이하 달성은 안 됩니다. "
            f"경부하 이동 후 예상 총액은 { _fmt_num(strategy_A.get('estimated_new_total_cost_KRW', 0.0)) }원이고, "
            f"아직 { _fmt_num(strategy_A.get('remaining_gap_to_target_KRW', 0.0)) }원이 부족합니다. "
            f"따라서 경부하 이동에 더해 비긴급 작업 일부를 다음 검침기간으로 이연해야 합니다."
        )

    urgent_action_sentence = (
        f"1차로 오늘 이후 최대부하 작업 { _fmt_num(peak_sum.get('moved_duration_hours', 0.0)) }시간/"
        f"{ _fmt_num(peak_sum.get('moved_energy_kWh', 0.0)) } kWh를 경부하로 옮기고, "
        f"추가로 중간부하 작업 { _fmt_num(mid_sum.get('moved_duration_hours', 0.0)) }시간/"
        f"{ _fmt_num(mid_sum.get('moved_energy_kWh', 0.0)) } kWh를 경부하로 옮기세요. "
        f"즉, 총 { _fmt_num(strategy_A.get('total_shifted_duration_hours', 0.0)) }시간/"
        f"{ _fmt_num(strategy_A.get('total_shifted_energy_kWh', 0.0)) } kWh를 경부하 시간대(23:00~09:00)로 재배치합니다. "
        f"이때 절감액은 약 { _fmt_num(strategy_A.get('estimated_reduction_KRW', 0.0)) }원이고, "
        f"예상 총액은 { _fmt_num(strategy_A.get('estimated_new_total_cost_KRW', 0.0)) }원입니다."
    )

    non_urgent_action_sentence = (
        f"경부하 이동 없이 비긴급 작업 이연만으로 맞추려면, 오늘 이후 가장 늦은 작업부터 "
        f"{ _fmt_num(def_sum.get('moved_duration_hours', 0.0)) }시간/"
        f"{ _fmt_num(def_sum.get('moved_energy_kWh', 0.0)) } kWh를 다음 검침기간으로 넘기세요. "
        f"이 경우 현재 검침기간에서 약 { _fmt_num(strategy_B.get('estimated_current_period_reduction_KRW', 0.0)) }원이 빠지고, "
        f"예상 총액은 { _fmt_num(strategy_B.get('estimated_new_total_cost_KRW', 0.0)) }원입니다."
    )

    hybrid_action_sentence = (
        f"추천 최종안은 혼합 전략입니다. 오늘 이후 작업 중 최종적으로 경부하에서 수행할 작업은 "
        f"{ _fmt_num(final_off_peak_sum.get('moved_duration_hours', strategy_A.get('total_shifted_duration_hours', 0.0))) }시간/"
        f"{ _fmt_num(final_off_peak_sum.get('moved_energy_kWh', strategy_A.get('total_shifted_energy_kWh', 0.0))) } kWh입니다. "
        f"그리고 목표 금액을 맞추기 위해 비긴급 월말 작업 { _fmt_num(hybrid_def_sum.get('moved_duration_hours', 0.0)) }시간/"
        f"{ _fmt_num(hybrid_def_sum.get('moved_energy_kWh', 0.0)) } kWh를 다음 검침기간으로 이연하세요. "
        f"즉, 최종 스케줄은 '경부하 수행 { _fmt_num(final_off_peak_sum.get('moved_duration_hours', strategy_A.get('total_shifted_duration_hours', 0.0))) }시간 + "
        f"다음달 이연 { _fmt_num(hybrid_def_sum.get('moved_duration_hours', 0.0)) }시간'입니다. "
        f"이 혼합 전략의 예상 총액은 { _fmt_num(strategy_C.get('estimated_new_total_cost_KRW', 0.0)) }원이며, "
        f"목표 { _fmt_num(target_cost_KRW, 0) }원에는 "
        f"{'도달합니다.' if strategy_C.get('target_met', False) else '아직 ' + _fmt_num(strategy_C.get('remaining_gap_to_target_KRW', 0.0)) + '원 부족합니다.'}"
    )

    if strategy_A.get("target_met", False):
        final_operation_instruction_kr = (
            f"최종 운영안: 오늘 이후 최대부하 { _fmt_num(peak_sum.get('moved_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(peak_sum.get('moved_energy_kWh', 0.0)) } kWh와 중간부하 "
            f"{ _fmt_num(mid_sum.get('moved_duration_hours', 0.0)) }시간/{ _fmt_num(mid_sum.get('moved_energy_kWh', 0.0)) } kWh를 "
            f"경부하(23:00~09:00)로 옮기면 목표 { _fmt_num(target_cost_KRW, 0) }원 이하를 달성합니다. "
            f"다음 검침기간 이연은 필요 없습니다."
        )
        off_peak_only_conclusion_kr = (
            f"경부하 이동만으로 가능합니다. 예상 총액은 { _fmt_num(strategy_A.get('estimated_new_total_cost_KRW', 0.0)) }원입니다."
        )
        additional_deferral_instruction_kr = "추가 이연 불필요"
    elif strategy_C.get("target_met", False):
        final_operation_instruction_kr = (
            f"최종 운영안: 오늘 이후 급한 작업은 최대부하 { _fmt_num(peak_sum.get('moved_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(peak_sum.get('moved_energy_kWh', 0.0)) } kWh와 중간부하 "
            f"{ _fmt_num(mid_sum.get('moved_duration_hours', 0.0)) }시간/{ _fmt_num(mid_sum.get('moved_energy_kWh', 0.0)) } kWh, "
            f"총 { _fmt_num(strategy_A.get('total_shifted_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(strategy_A.get('total_shifted_energy_kWh', 0.0)) } kWh를 경부하(23:00~09:00)로 옮기세요. "
            f"이것만으로는 예상 총액이 { _fmt_num(strategy_A.get('estimated_new_total_cost_KRW', 0.0)) }원이라 "
            f"목표보다 { _fmt_num(strategy_A.get('remaining_gap_to_target_KRW', 0.0)) }원 높습니다. "
            f"따라서 최종적으로 이번 검침기간 안에서는 경부하 작업 { _fmt_num(final_off_peak_sum.get('moved_duration_hours', strategy_A.get('total_shifted_duration_hours', 0.0))) }시간/"
            f"{ _fmt_num(final_off_peak_sum.get('moved_energy_kWh', strategy_A.get('total_shifted_energy_kWh', 0.0))) } kWh만 수행하고, "
            f"비긴급 월말 작업 { _fmt_num(hybrid_def_sum.get('moved_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(hybrid_def_sum.get('moved_energy_kWh', 0.0)) } kWh는 다음 검침기간으로 이연하세요. "
            f"최종 예상 총액은 { _fmt_num(strategy_C.get('estimated_new_total_cost_KRW', 0.0)) }원입니다."
        )
        off_peak_only_conclusion_kr = (
            f"경부하 이동만으로는 부족합니다. 경부하 이동 후 예상 총액은 "
            f"{ _fmt_num(strategy_A.get('estimated_new_total_cost_KRW', 0.0)) }원이고, "
            f"목표보다 { _fmt_num(strategy_A.get('remaining_gap_to_target_KRW', 0.0)) }원 높습니다."
        )
        additional_deferral_instruction_kr = (
            f"추가로 비긴급 월말 작업 { _fmt_num(hybrid_def_sum.get('moved_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(hybrid_def_sum.get('moved_energy_kWh', 0.0)) } kWh를 다음 검침기간으로 이연해야 합니다."
        )
    else:
        final_operation_instruction_kr = (
            f"최종 운영안: 오늘 이후 가능한 경부하 이동과 비긴급 작업 이연을 모두 적용해도 목표 달성이 어렵습니다. "
            f"경부하 이동 { _fmt_num(strategy_A.get('total_shifted_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(strategy_A.get('total_shifted_energy_kWh', 0.0)) } kWh와 추가 이연 "
            f"{ _fmt_num(hybrid_def_sum.get('moved_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(hybrid_def_sum.get('moved_energy_kWh', 0.0)) } kWh 적용 후에도 예상 총액은 "
            f"{ _fmt_num(strategy_C.get('estimated_new_total_cost_KRW', 0.0)) }원입니다."
        )
        off_peak_only_conclusion_kr = clear_conclusion_sentence
        additional_deferral_instruction_kr = (
            f"추가 이연 후보는 { _fmt_num(hybrid_def_sum.get('moved_duration_hours', 0.0)) }시간/"
            f"{ _fmt_num(hybrid_def_sum.get('moved_energy_kWh', 0.0)) } kWh입니다."
        )

    evidence["direct_scheduling_recommendation"] = {
        "final_operation_instruction_kr": final_operation_instruction_kr,
        "off_peak_only_conclusion_kr": off_peak_only_conclusion_kr,
        "additional_deferral_instruction_kr": additional_deferral_instruction_kr,
        "answer_first_summary_kr": [
            clear_conclusion_sentence,
            urgent_action_sentence,
            hybrid_action_sentence,
            non_urgent_action_sentence,
        ],
        "clear_conclusion_kr": clear_conclusion_sentence,
        "main_message": (
            "Use current_date as the decision boundary. Past cost is fixed; only future intervals are adjustable. "
            "The answer must clearly state whether off-peak shifting alone is enough. Then provide the final split as exact hours/kWh: (1) how much work remains scheduled in off-peak within the current billing period after deferral, and (2) how much non-urgent work is deferred to the next billing period."
        ),
        "urgent_jobs_action": {
            "action_sentence_kr": urgent_action_sentence,
            "instruction": (
                "For urgent jobs, keep production within the current billing period and move selected future peak-load intervals "
                "to off-peak periods first. If the target is still not met, also move selected future mid-load intervals to off-peak periods."
            ),
            "total_shifted_duration_hours": strategy_A.get("total_shifted_duration_hours", 0.0),
            "total_shifted_energy_kWh": strategy_A.get("total_shifted_energy_kWh", 0.0),
            "estimated_reduction_KRW": strategy_A.get("estimated_reduction_KRW", 0.0),
            "estimated_new_total_cost_KRW": strategy_A.get("estimated_new_total_cost_KRW"),
            "remaining_gap_to_target_KRW": strategy_A.get("remaining_gap_to_target_KRW"),
            "target_met": strategy_A.get("target_met", False),
            "off_peak_shifting_alone_is_enough": strategy_A.get("target_met", False),
            "clear_conclusion_kr": clear_conclusion_sentence,
            "peak_to_off_peak": strategy_A.get("peak_to_off_peak", {}),
            "mid_to_off_peak_added_if_needed": strategy_A.get("mid_to_off_peak_added_if_needed", {}),
        },
        "non_urgent_jobs_action": {
            "action_sentence_kr": non_urgent_action_sentence,
            "instruction": (
                "For non-urgent jobs, defer the latest selected future intervals to the next billing period until the current billing-period cost is below the target."
            ),
            "deferral_summary": strategy_B.get("deferral_summary", {}),
            "estimated_current_period_reduction_KRW": strategy_B.get("estimated_current_period_reduction_KRW", 0.0),
            "estimated_new_total_cost_KRW": strategy_B.get("estimated_new_total_cost_KRW"),
            "remaining_gap_to_target_KRW": strategy_B.get("remaining_gap_to_target_KRW"),
            "target_met": strategy_B.get("target_met", False),
        },
        "hybrid_action": {
            "action_sentence_kr": hybrid_action_sentence,
            "instruction": (
                "For mixed urgency, first apply within-period off-peak shifting for urgent work, then defer only the remaining non-urgent intervals required to meet the target."
            ),
            "urgent_shift_reduction_KRW": strategy_C.get("urgent_shift_reduction_KRW", 0.0),
            "final_off_peak_shift_after_deferral": strategy_C.get("final_off_peak_shift_after_deferral", {}),
            "additional_deferral_summary": strategy_C.get("additional_deferral_summary", {}),
            "additional_deferral_reduction_KRW": strategy_C.get("additional_deferral_reduction_KRW", 0.0),
            "estimated_total_reduction_KRW": strategy_C.get("estimated_total_reduction_KRW", 0.0),
            "estimated_new_total_cost_KRW": strategy_C.get("estimated_new_total_cost_KRW"),
            "remaining_gap_to_target_KRW": strategy_C.get("remaining_gap_to_target_KRW"),
            "target_met": strategy_C.get("target_met", False),
        },
    }

    evidence["concise_tool_summary_for_llm"] = {
        "status": evidence["status"],
        "calculation_scope": evidence["calculation_scope"],
        "target_cost_KRW": evidence["target_cost_KRW"],
        "original_projected_total_cost_KRW": evidence["original_projected_total_cost_KRW"],
        "required_reduction_KRW": evidence["required_reduction_KRW"],
        "analysis_period": evidence["analysis_period"],
        "current_date_assumption": evidence["current_date_assumption"],
        "future_budgeting_logic": evidence["future_budgeting_logic"],
        "billing_status_split": evidence["billing_status_split"],
        "direct_scheduling_recommendation": evidence["direct_scheduling_recommendation"],
        "adjustable_future_energy_by_load_period_kWh": evidence["adjustable_future_energy_by_load_period_kWh"],
        "adjustable_future_cost_by_load_period_KRW": evidence["adjustable_future_cost_by_load_period_KRW"],
        "strategy_A_urgent_jobs_within_billing_period": evidence["strategy_A_urgent_jobs_within_billing_period"],
        "strategy_B_non_urgent_jobs_next_billing_deferral": evidence["strategy_B_non_urgent_jobs_next_billing_deferral"],
        "strategy_C_hybrid_if_needed": evidence["strategy_C_hybrid_if_needed"],
        "final_recommendation_summary": evidence["final_recommendation_summary"],
        "selected_urgent_shift_preview_first_12": evidence["selected_urgent_shift_preview_first_12"],
        "selected_deferral_preview_first_12": evidence["selected_deferral_preview_first_12"],
        "data_quality": evidence["data_quality"],
    }

    out_dir = os.path.join(root_dir, TOOL_OUTPUT_DIR_NAME)
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, RESCHEDULING_EVIDENCE_FILE)
    save_json(out_path, evidence)
    evidence["saved_evidence_path"] = out_path
    return evidence


def build_tool_context_doc(tool_evidence: Dict[str, Any]) -> Optional[dict]:
    if not tool_evidence:
        return None

    if tool_evidence.get("status") == "success" and "concise_tool_summary_for_llm" in tool_evidence:
        context_payload = {
            "tool_name": tool_evidence.get("tool_name"),
            "status": tool_evidence.get("status"),
            "concise_tool_summary_for_llm": tool_evidence.get("concise_tool_summary_for_llm"),
            "summary": tool_evidence.get("summary"),
            "by_load_period": tool_evidence.get("by_load_period"),
            "data_quality": tool_evidence.get("data_quality"),
            "detected_columns": tool_evidence.get("detected_columns"),
            "interpretation_boundary": tool_evidence.get("llm_evidence_packet", {}).get("interpretation_boundary", []),
        }
    else:
        context_payload = tool_evidence

    context_payload = make_json_serializable(context_payload)
    text = json.dumps(context_payload, ensure_ascii=False, indent=2)
    return {
        "doc_id": "tool::time_of_use_tariff_calculation::latest",
        "source_type": "tool",
        "file_name": TOOL_EVIDENCE_FILE,
        "module_type": "tariff_calculation",
        "process_tag": "shared_knowledge",
        "region_tag": "korea",
        "title": "Deterministic tool output / KEPCO TOU tariff and cost-aware scheduling",
        "text": text,
        "score": 999.0,
        "metadata": {"tool_name": tool_evidence.get("tool_name"), "status": tool_evidence.get("status")},
    }

def build_retrieved_context(retrieved_docs: List[dict]) -> str:
    parts = []

    for i, doc in enumerate(retrieved_docs, start=1):
        header = (
            f"[CONTEXT {i}]\n"
            f"- source_type: {doc['source_type']}\n"
            f"- file_name: {doc['file_name']}\n"
            f"- module_type: {doc['module_type']}\n"
            f"- process_tag: {doc['process_tag']}\n"
            f"- region_tag: {doc.get('region_tag', 'general')}\n"
            f"- title: {doc['title']}\n"
            f"- similarity_score: {doc.get('score', 0.0):.4f}\n"
        )
        body = truncate_text(doc["text"], MAX_CONTEXT_CHARS_PER_CHUNK)
        parts.append(header + body)

    return "\n\n".join(parts)


def build_user_prompt(user_question: str, question_type: str, retrieved_docs: List[dict], tool_evidence: Optional[Dict[str, Any]] = None) -> str:
    retrieved_context = build_retrieved_context(retrieved_docs)
    question_region = extract_region_from_question(user_question)

    region_policy = "No specific country/region explicitly detected in the question."
    if question_region:
        region_policy = (
            f"Detected target tariff region from question: {question_region}. "
            f"For direct tariff/cost interpretation, prioritize retrieved knowledge matching this region. "
            f"If matching region-specific tariff context is missing, explicitly say: "
            f"'Not confirmed from current data'."
        )

    tool_policy = "No deterministic tool was called."
    if tool_evidence:
        tool_policy = (
            "A deterministic calculation tool was called. Treat [source_type: tool] context as primary numerical evidence. "
            "The LLM must not recalculate interval energy or tariff cost by itself; it should interpret the tool output."
        )

    return f"""
[USER QUESTION]
{user_question}

[QUESTION TYPE]
{question_type}

[QUESTION REGION]
{question_region if question_region else "not_specified"}

[TOOL CALLING POLICY]
{tool_policy}

[IMPORTANT CONTEXT POLICY]
Use ONLY the retrieved context below and deterministic tool output if provided.
If a required module or number is missing in the retrieved context:
- do NOT guess
- do NOT import outside knowledge
- explicitly say:
  "Not confirmed from current data"

[REGION POLICY]
{region_policy}

[RETRIEVED CONTEXT ONLY]
{retrieved_context}

[QUESTION-TYPE REMINDER]
- cost: use tariff knowledge, deterministic tariff tool output, power / PF / voltage / energy
- cnc: use CNC anomaly result FIRST. Electrical signals are supporting evidence only.
- extrusion: use extrusion context only
- quality: use anomaly and electrical signals as supporting quality/stability evidence
- factory: use retrieved cross-process evidence only

[STRICT RULES]
- Do NOT use files or modules that were not retrieved or tool-generated.
- Do NOT assume missing evidence.
- Prefer deterministic tool output and JSON numbers over descriptive labels.
- If the tool status is failed, explicitly explain what input column or file is missing.
- Do NOT manually recompute tariff values inside the answer.
- Voltage can support cost or quality interpretation, but voltage alone is NOT a primary cost driver.
- Electrical data in this system belong to CNC process and MUST NOT be transferred to extrusion-only interpretation.
- For a direct tariff calculation question, do not introduce PF/voltage/anomaly evidence unless the user explicitly asks for broader cost risk interpretation.
- For direct TOU energy-share questions, report all three load periods if available: off_peak, mid_load, peak_load.
- For direct TOU cost/tariff questions, always report the provided-data total energy charge in KRW if total_time_of_use_energy_charge_KRW is present.
- If a rescheduling tool output is provided, report original_cost_KRW, target_cost_KRW, required_reduction_KRW, shifted duration/energy, estimated new cost, and whether the target is met.
- For rescheduling answers, do not merely say "move work to cheaper periods"; specify which late-period intervals should be shifted/deferred based on the tool output.
- Do not say context is truncated if the tool summary contains the requested by-load-period values.
- Round displayed kWh and cost values to 2 decimal places, and percentages to 2 decimal places.
- PF below 95% should be interpreted cautiously as a suboptimal or cautionary operating region, NOT as confirmed inefficiency by itself.
- PF below 90% is a stronger direct cost-risk signal than PF below 95%.
- If the user specifies a country or region, use only the tariff guideline matching that location for direct tariff interpretation.
- If multiple regional tariff documents are retrieved, prioritize the document matching the user question and do not mix tariff rules across different regions.

[OUTPUT FORMAT]
For cost/tariff questions, use this format unless rescheduling tool output is provided:
1. Tool Execution Summary
   - Always report the total_interval_energy_kWh and total_time_of_use_energy_charge_KRW when available.
   - State clearly that this is energy charge only if basic/demand charges are excluded.
2. Time-of-Use Energy and Cost Distribution
   - Provide a compact table with off_peak, mid_load, and peak_load energy, energy share, cost, and cost share if available.
3. Cost Implication
   - Explicitly state how much the provided original data costs under the selected TOU tariff assumption.
4. Calculation Limits
5. Next Step

For target-cost rescheduling questions, use this VERY SHORT operation-first format:
1. 최종 운영안
   - Start by directly using direct_scheduling_recommendation.final_operation_instruction_kr when available.
   - This section must clearly say both: (a) how many hours/kWh to move to off-peak, and (b) if off-peak is insufficient, how many additional hours/kWh to defer to the next billing period.
2. 경부하 이동만으로 충분한가?
   - Use direct_scheduling_recommendation.off_peak_only_conclusion_kr when available.
3. 숫자 근거
   - In at most 4 bullets, report fixed_past_cost_KRW, remaining future budget, original future cost, and required future reduction.

STRICT style for target-cost rescheduling:
- Be concise and action-oriented.
- Do NOT provide long tables unless the user asks.
- Do NOT explain all tariff time bands unless the user asks.
- Do NOT say values are Not confirmed if they are present in direct_scheduling_recommendation or strategy_A/B/C fields.
- Do NOT mix standalone non-urgent deferral with the hybrid plan. The final answer must prioritize the hybrid plan when off-peak shifting alone is insufficient.
- The first sentence must be either “경부하 이동만으로는 부족합니다” or “경부하 이동만으로 목표 달성이 가능합니다”, based on the tool result.
- The answer must contain concrete operation instructions like “○○시간/○○kWh를 경부하로 이동” and, if needed, “추가로 ○○시간/○○kWh를 다음 검침기간으로 이연”.
- Avoid generic wording like “일부 작업” unless the exact hours/kWh are also provided.

For non-cost questions, use this format:
1. Direct Evidence
2. Interpretation
3. Not Confirmed
4. Risk Level
5. Action
""".strip()

def save_outputs(
    root_dir: str,
    user_question: str,
    question_type: str,
    retrieved_docs: List[dict],
    prompt: str,
    answer: str,
    tool_evidence: Optional[Dict[str, Any]] = None,
):
    out_dir = os.path.join(root_dir, "outputs")
    ensure_dir(out_dir)

    with open(os.path.join(out_dir, "last_question.txt"), "w", encoding="utf-8") as f:
        f.write(user_question)

    with open(os.path.join(out_dir, "last_question_type.txt"), "w", encoding="utf-8") as f:
        f.write(question_type)

    retrieved_summary = []
    for doc in retrieved_docs:
        retrieved_summary.append({
            "doc_id": doc["doc_id"],
            "source_type": doc["source_type"],
            "file_name": doc["file_name"],
            "module_type": doc["module_type"],
            "process_tag": doc["process_tag"],
            "region_tag": doc.get("region_tag", "general"),
            "title": doc["title"],
            "score": doc.get("score", 0.0),
            "metadata": doc.get("metadata", {})
        })

    save_json(os.path.join(out_dir, "last_retrieved_docs.json"), retrieved_summary)

    if tool_evidence:
        save_json(os.path.join(out_dir, "last_tool_evidence.json"), tool_evidence)

    with open(os.path.join(out_dir, "last_user_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(prompt)

    with open(os.path.join(out_dir, "last_answer.txt"), "w", encoding="utf-8") as f:
        f.write(answer)

def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    system_prompt_path = os.path.join(root_dir, "prompts", "system.txt")

    if not os.path.exists(system_prompt_path):
        print(f"system prompt 파일이 없습니다: {system_prompt_path}")
        return

    system_prompt = load_text(system_prompt_path)

    print("[RAG] 문서 인덱스 준비 중...")
    docs = build_or_load_index(root_dir)
    print(f"[RAG] 총 chunk 수: {len(docs)}")

    print("\n질문을 입력하세요.")
    print("예시:")
    print("- 한국 시간대별 전기요금 기준으로 가공 전 누적 전력량 데이터의 비용 리스크를 분석해줘")
    print("- Time-of-Use Electricity Tariff 기준으로 원본 데이터의 피크 시간대 전력량 비중을 계산해줘")
    print("- Time-of-Use Electricity Tariff 기준으로 전기요금이 40000원이 넘는다면 스케줄링을 어떻게 해야 해?")
    print("- 전기요금 관점에서 어떤 리스크가 있는지 분석해줘")
    print("- 현재 공장 전체 상태를 종합적으로 판단해줘")
    print()

    user_question = input("Question: ").strip()
    if not user_question:
        print("질문이 비어 있습니다.")
        return

    question_type = classify_question(user_question)

    retrieved_docs = retrieve_relevant_chunks(
        user_question=user_question,
        question_type=question_type,
        docs=docs,
        top_k=TOP_K
    )

    tool_evidence = None
    tool_doc = None

    if should_call_cost_aware_rescheduling_tool(user_question, question_type):
        target_cost = extract_target_cost_KRW_from_question(user_question)
        print("\n[TOOL ROUTER] 목표 전기요금 기반 스케줄링 질문으로 판단되어 cost-aware rescheduling tool을 호출합니다.")
        print(f"[TOOL ROUTER] detected_target_cost_KRW={target_cost}")
        current_date = extract_current_date_from_question(user_question)
        print(f"[TOOL ROUTER] detected_current_date={current_date.strftime('%Y-%m-%d') if current_date is not None else 'not_specified'}")
        tool_evidence = generate_cost_aware_rescheduling_plan(
            root_dir=root_dir,
            target_cost_KRW=float(target_cost),
            current_date=current_date,
        )
        tool_doc = build_tool_context_doc(tool_evidence)
        if tool_doc:
            retrieved_docs = [tool_doc] + retrieved_docs
            retrieved_docs = retrieved_docs[:TOP_K + 1]

        print("[TOOL RESULT]", tool_evidence.get("status"))
        if tool_evidence.get("status") == "success":
            print("[TOOL OUTPUT SAVED]", tool_evidence.get("saved_evidence_path"))
            print("[TOOL SUMMARY]")
            tool_summary_for_print = make_json_serializable(
                tool_evidence.get("concise_tool_summary_for_llm", tool_evidence)
            )
            print(json.dumps(tool_summary_for_print, ensure_ascii=False, indent=2))
        else:
            print("[TOOL FAILED]")
            print(json.dumps(make_json_serializable(tool_evidence), ensure_ascii=False, indent=2))

    elif should_call_time_of_use_tariff_tool(user_question, question_type):
        print("\n[TOOL ROUTER] cost/tariff 질문으로 판단되어 시간대별 전기요금 계산 tool을 호출합니다.")
        tool_evidence = calculate_time_of_use_tariff_from_raw_data(root_dir=root_dir)
        tool_doc = build_tool_context_doc(tool_evidence)
        if tool_doc:
            retrieved_docs = [tool_doc] + retrieved_docs
            retrieved_docs = retrieved_docs[:TOP_K + 1]

        print("[TOOL RESULT]", tool_evidence.get("status"))
        if tool_evidence.get("status") == "success":
            print("[TOOL OUTPUT SAVED]", tool_evidence.get("saved_evidence_path"))
            print("[TOOL SUMMARY]")
            tool_summary_for_print = make_json_serializable(
                tool_evidence.get("concise_tool_summary_for_llm", tool_evidence.get("summary", {}))
            )
            print(json.dumps(tool_summary_for_print, ensure_ascii=False, indent=2))
        else:
            print("[TOOL FAILED]")
            print(json.dumps(make_json_serializable(tool_evidence), ensure_ascii=False, indent=2))

    if not retrieved_docs:
        print("검색된 문서가 없습니다.")
        return

    user_prompt = build_user_prompt(
        user_question=user_question,
        question_type=question_type,
        retrieved_docs=retrieved_docs,
        tool_evidence=tool_evidence,
    )

    answer = ask_llm(system_prompt, user_prompt)

    print("\n===== QUESTION TYPE =====\n")
    print(question_type)

    detected_region = extract_region_from_question(user_question)
    print("\n===== DETECTED REGION =====\n")
    print(detected_region if detected_region else "not_specified")

    print("\n===== RETRIEVED CHUNKS =====\n")
    for doc in retrieved_docs:
        print(
            f"- [{doc['source_type']}] {doc['title']} "
            f"(module={doc['module_type']}, process={doc['process_tag']}, region={doc.get('region_tag', 'general')}, score={doc.get('score', 0.0):.4f})"
        )

    print("\n===== LLM ANSWER =====\n")
    print(answer)

    save_outputs(
        root_dir=root_dir,
        user_question=user_question,
        question_type=question_type,
        retrieved_docs=retrieved_docs,
        prompt=user_prompt,
        answer=answer,
        tool_evidence=tool_evidence,
    )


if __name__ == "__main__":
    main()
