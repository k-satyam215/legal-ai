import os
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()
BASE_DIR           = Path(__file__).resolve().parents[2]
DATA_DIR           = BASE_DIR / "backend" / "data"
FAISS_INDEX_PATH   = str(BASE_DIR / "backend" / "rag" / "faiss_index")
BM25_INDEX_PATH    = str(BASE_DIR / "backend" / "rag" / "bm25_index.pkl")
GROQ_API_KEY: str  = os.getenv("GROQ_API_KEY", "")
LLM_PROVIDER: str  = os.getenv("LLM_PROVIDER", "groq").strip().lower()
LLM_MODEL: str     = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LOCAL_LLM_BASE_URL: str = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
LOCAL_LLM_API_KEY: str = os.getenv("LOCAL_LLM_API_KEY", "ollama")
LLM_TEMPERATURE: float = 0.1
LLM_MAX_TOKENS: int    = 4096
EMBEDDING_MODEL: str   = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_VECTOR: int  = 6
TOP_K_BM25: int    = 6
TOP_K_RERANK: int  = 3
CHUNK_SIZE: int    = 600
CHUNK_OVERLAP: int = 80
CASE_TYPES   = ["rent", "consumer", "criminal", "employment", "general"]
RISK_LEVELS  = ["low", "medium", "high"]
NOTICE_TYPES = ["deposit_refund","eviction","consumer_complaint","employment_termination","general"]

# ML-based prompt-injection scanning (LLM Guard / DeBERTa classifier). Set the
# HF Space "Variable" ENABLE_ML_INJECTION_SCAN=false to disable if the extra
# ~700MB model load causes memory/startup issues on a constrained deployment
# — the regex-based heuristic in backend/core/security.py still applies.
ENABLE_ML_INJECTION_SCAN: bool = os.getenv("ENABLE_ML_INJECTION_SCAN", "true").lower() == "true"
