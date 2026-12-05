"""router_v2.py — Main orchestrator with cache."""
import time, uuid, logging, os
from backend.v2.classifier_v2 import classify_query_v2, _score_rules, _resolve
from backend.v2.legal_advisor_v2 import get_legal_advice_v2, get_deep_analysis
from backend.core.telemetry import observe
from backend.core.cache import cache_get, cache_set
from backend.core.security import redact_sensitive_identifiers
from backend.core.statute_crosswalk import crosswalk_answer
logger = logging.getLogger(__name__)
ENABLE_RESPONSE_CACHE = os.getenv("ENABLE_RESPONSE_CACHE", "false").strip().lower() == "true"

@observe("quick_analysis")
def route_query_v2(query: str, language: str = "en") -> dict:
    query = redact_sensitive_identifiers(query)
    rid = str(uuid.uuid4())[:8]; t0 = time.perf_counter()
    # Do not write legal questions or personal facts to application logs.
    logger.info(f"[Router:{rid}] legal request received")
    crosswalk = crosswalk_answer(query)
    if crosswalk:
        crosswalk["classification"] = {
            "case_type": "criminal",
            "confidence": 1.0,
            "reason": "Deterministic lookup in the cited NCRB section table; legal applicability not assessed.",
        }
        crosswalk["request_id"] = rid
        return dict(crosswalk, _outcome="crosswalk")
    scores = _score_rules(query); quick, _ = _resolve(scores)
    if ENABLE_RESPONSE_CACHE:
        cached = cache_get(query, quick or "unknown")
        if cached:
            cached["request_id"] = rid
            logger.info(f"[Router:{rid}] response cache hit {(time.perf_counter()-t0)*1000:.0f}ms")
            return dict(cached, _outcome=cached.get("_outcome", "cache_hit"))
    clf = classify_query_v2(query); ct = clf["case_type"]
    advice = get_legal_advice_v2(query=query, case_type=ct)
    advice["classification"] = clf; advice["request_id"] = rid
    if ENABLE_RESPONSE_CACHE and "_outcome" not in advice:
        cache_set(query, advice, case_type=ct, ttl=3600)
    logger.info(f"[Router:{rid}] TOTAL {(time.perf_counter()-t0)*1000:.0f}ms")
    return advice

@observe("source_review")
def route_deep_analysis(query: str, extra_context: str = "", language: str = "en") -> dict:
    query = redact_sensitive_identifiers(query)
    extra_context = redact_sensitive_identifiers(extra_context)
    rid = str(uuid.uuid4())[:8]; t0 = time.perf_counter()
    clf = classify_query_v2(query); ct = clf["case_type"]
    result = get_deep_analysis(query=query, case_type=ct, extra_context=extra_context)
    result["classification"] = clf; result["request_id"] = rid
    logger.info(f"[DeepRouter:{rid}] TOTAL {(time.perf_counter()-t0)*1000:.0f}ms")
    return result
