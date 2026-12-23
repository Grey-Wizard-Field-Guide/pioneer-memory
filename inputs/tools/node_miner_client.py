"""node_miner_client.py — the Node Miner's `gliner2-api` call, with the standard library only (no torch, no gliner2
package). The reader gets one of these from `reader.load_reader` when `models.node_miner` names a `gliner2-api`
model service; the local-models add-on's server answers the same call.

The call (the contract, also written in release/README.md):

    POST <url>/gliner-2
    X-API-Key: <the key named by key_env, "" when none>
    Content-Type: application/json
    {"task": "extract_entities" | "schema", "text": <str, or a list of str for a batch>,
     "schema": <["label", ...] for extract_entities; {"relations": ["verb", ...]} for schema>,
     "threshold": 0.5, "include_confidence": bool, "include_spans": bool, "format_results": true}
    -> 200 {"result": <the result, or a list of results for a batch>}   (a body with no "result" is the result)

    extract_entities  result: {"entities": {"<label>": [{"text", "confidence", "start", "end"}, ...]}}
                      (a result without the "entities" key is the entities map itself)
    schema/relations  result: {"relation_extraction": {"<verb>": [{"head": {"text", "confidence", "start", "end"},
                                                                   "tail": {…}}, ...]}}
    errors            401, 400/422, 5xx, other: {"detail": "<why>"}; 429/500/502/503/504 are tried again (3 times)

The three methods the reader calls keep GLiNER2's own signatures and answers: `extract_entities`,
`extract_entities_long` (the text split into overlapping word windows here, sent as batches of 8, each window's
spans moved back to document offsets and merged: overlapping entities resolved to the best-scoring
non-overlapping set) and `extract_relations`.

Every POST goes through `model_bindings.opener`: the host resolved and every address vetted at that moment, the
call pinned to the vetted address, no redirect followed. Every POST (a retry too) is one model call of the job,
counted under its cap (`narrate.count_call`) before it is sent.

Adapted from the gliner2 package 2.0.0 (https://github.com/fastino-ai/GLiNER2), Apache License 2.0: the request
and its error handling (gliner2/api_client.py, GLiNER2API), the word windows and the merge of their results
(gliner2/inference/chunking.py), the overlap resolution (gliner2/inference/overlap.py) and the whitespace word
splitter (gliner2/processing/word_splitter.py). Changes: urllib through our vetted, pinned sender instead of a
requests session; each request counted under the job's cap; only the entity and relation calls; no partial-batch
results on failure. The licence is carried with the release (licences/gliner2-2.0.0/LICENSE).
"""
from __future__ import annotations

import bisect
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import model_bindings
import narrate

NODE_MINER = "node_miner"
PATH = "gliner-2"
TIMEOUT_S = 30.0
RETRIES = 3
RETRY_STATUS = (429, 500, 502, 503, 504)


class NodeMinerError(RuntimeError):
    """The Node Miner's service refused or failed a call (GLiNER2's GLiNER2APIError)."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


# ---- the call ---------------------------------------------------------------------------------------------------

class NodeMiner:
    """The Node Miner at a `gliner2-api` model service: `url` its base address, `key` the key's value ("" for none),
    `model` its name there (for the call record)."""

    def __init__(self, url: str, key: str, model: str = "", timeout: float = TIMEOUT_S, sleep=time.sleep):
        self.url, self.key, self.model, self.timeout, self._sleep = url, key or "", model or "", timeout, sleep
        self.endpoint = url.rstrip("/") + "/" + PATH

    def _post(self, payload: dict) -> Any:
        body = json.dumps(payload).encode()
        for attempt in range(RETRIES + 1):
            narrate.count_call(NODE_MINER, self.model, self.url)       # refuses past the job's cap; nothing sent
            req = urllib.request.Request(self.endpoint, data=body, method="POST",
                                         headers={"X-API-Key": self.key, "Content-Type": "application/json"})
            try:
                opener = model_bindings.opener(self.endpoint)           # vetted and pinned now; no redirect
            except model_bindings.Refused as e:
                raise narrate.NotConnected(f"reader: {e}") from None
            try:
                with opener.open(req, timeout=self.timeout) as r:
                    status, raw = r.status, r.read()
            except urllib.error.HTTPError as e:
                status, raw = e.code, e.read() or b""
                if 300 <= status < 400:
                    raise NodeMinerError(f"the Node Miner answered a redirect ({status}); it is never followed",
                                         status) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if attempt < RETRIES:
                    self._sleep(2 ** attempt)
                    continue
                raise NodeMinerError(f"Connection error: {getattr(e, 'reason', e)}") from None
            if status in RETRY_STATUS and attempt < RETRIES:
                self._sleep(2 ** attempt)
                continue
            return _answer(status, raw)
        raise NodeMinerError("no answer")                              # not reached

    def _task(self, task: str, text, schema, threshold: float, include_confidence: bool, include_spans: bool,
              format_results: bool = True) -> Any:
        return self._post({"task": task, "text": text, "schema": schema, "threshold": threshold,
                           "include_confidence": include_confidence, "include_spans": include_spans,
                           "format_results": format_results})

    # ---- entities ----------------------------------------------------------------------------------------------

    @staticmethod
    def _entity_schema(entity_types):
        return list(entity_types.keys()) if isinstance(entity_types, dict) else entity_types

    def extract_entities(self, text: str, entity_types, threshold: float = 0.5, format_results: bool = True,
                         include_confidence: bool = False, include_spans: bool = False) -> Dict[str, Any]:
        result = self._task("extract_entities", text, self._entity_schema(entity_types), threshold,
                            include_confidence, include_spans, format_results)
        if format_results and isinstance(result, dict) and "entities" not in result:
            return {"entities": result}
        return result

    def batch_extract_entities(self, texts: List[str], entity_types, batch_size: int = 8, threshold: float = 0.5,
                               format_results: bool = True, include_confidence: bool = False,
                               include_spans: bool = False) -> List[Dict[str, Any]]:
        if not texts:
            return []
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be an integer greater than 0")
        out: List[Any] = []
        schema = self._entity_schema(entity_types)
        for start in range(0, len(texts), batch_size):
            part = texts[start:start + batch_size]
            result = self._task("extract_entities", part, schema, threshold, include_confidence, include_spans,
                                format_results)
            out.extend(_coerce_batch(result, len(part)))
        return out

    def extract_entities_long(self, text: str, entity_types, threshold: float = 0.5, chunk_size: int = 384,
                              chunk_overlap: int = 64, batch_size: int = 8, num_workers: int = 0,
                              format_results: bool = True, include_confidence: bool = False,
                              include_spans: bool = False, overlap_policy: Optional[str] = None) -> Dict[str, Any]:
        if not format_results:
            raise ValueError("extract_entities_long currently requires format_results=True")
        chunks = split_text_into_chunks(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        results = self.batch_extract_entities([c.text for c in chunks], entity_types, batch_size=batch_size,
                                              threshold=threshold, format_results=True, include_confidence=True,
                                              include_spans=True)
        results = [_entity_chunk(r) for r in results]
        return merge_chunk_results(text, chunks, results, include_confidence=include_confidence,
                                   include_spans=include_spans, overlap_policy=overlap_policy)

    # ---- relations ---------------------------------------------------------------------------------------------

    def extract_relations(self, text: str, relation_types, threshold: float = 0.5, format_results: bool = True,
                          include_confidence: bool = False, include_spans: bool = False) -> Dict[str, Any]:
        rels = [relation_types] if isinstance(relation_types, str) else relation_types
        return self._task("schema", text, {"relations": rels}, threshold, include_confidence, include_spans,
                          format_results)


def _answer(status: int, raw: bytes) -> Any:
    def detail(default: str) -> str:
        try:
            d = json.loads(raw)
            return d.get("detail", default) if isinstance(d, dict) else default
        except ValueError:
            return default
    if status == 401:
        raise NodeMinerError(detail("Invalid or expired API key"), status)
    if status in (400, 422):
        raise NodeMinerError(detail("Request validation failed"), status)
    if status >= 500:
        raise NodeMinerError(detail("Server error occurred"), status)
    if not 200 <= status < 300:
        raise NodeMinerError(detail(f"Request failed with status {status}"), status)
    if not raw:
        raise NodeMinerError("Empty response body from API", status)
    try:
        data = json.loads(raw)
    except ValueError:
        raise NodeMinerError("Invalid JSON response from API", status) from None
    return data.get("result", data) if isinstance(data, dict) else data


def _coerce_batch(result: Any, expected: int) -> List[Any]:
    if isinstance(result, list):
        if len(result) != expected:
            raise NodeMinerError(f"API returned {len(result)} results for a partition of {expected} texts")
        return result
    if expected == 1:
        return [result]
    raise NodeMinerError(f"API returned a non-list result for a partition of {expected} texts")


def _entity_chunk(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict) and "entities" in result:
        return result
    if isinstance(result, dict):
        return {"entities": result}
    raise NodeMinerError("entity extraction returned a non-object chunk result")


# ---- word windows (gliner2/inference/chunking.py, gliner2/processing/word_splitter.py) ---------------------------

_WORDS = re.compile(
    r"""(?:https?://[^\s]+|www\.[^\s]+)
    |[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}
    |@[a-z0-9_]+
    |\w+(?:[-_]\w+)*
    |\S""",
    re.VERBOSE | re.IGNORECASE,
)


@dataclass(frozen=True)
class TextChunk:
    text: str
    start_char: int
    end_char: int
    start_word: int
    end_word: int


def split_text_into_chunks(text: str, chunk_size: int = 384, chunk_overlap: int = 64) -> List[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    tokens = [(m.group(), m.start(), m.end()) for m in _WORDS.finditer(text)]
    if not tokens:
        return [TextChunk(text=text, start_char=0, end_char=len(text), start_word=0, end_word=0)]
    chunks: List[TextChunk] = []
    step = chunk_size - chunk_overlap
    start_word = 0
    while start_word < len(tokens):
        end_word = min(start_word + chunk_size, len(tokens))
        start_char, end_char = tokens[start_word][1], tokens[end_word - 1][2]
        chunks.append(TextChunk(text=text[start_char:end_char], start_char=start_char, end_char=end_char,
                                start_word=start_word, end_word=end_word))
        if end_word == len(tokens):
            break
        start_word += step
    return chunks


def remap_result_spans(result: Any, original_text: str, chunk: TextChunk) -> Any:
    if isinstance(result, list):
        return [remap_result_spans(item, original_text, chunk) for item in result]
    if isinstance(result, dict):
        remapped = {key: remap_result_spans(value, original_text, chunk) for key, value in result.items()}
        if _is_span_dict(remapped):
            start = int(remapped["start"]) + chunk.start_char
            end = int(remapped["end"]) + chunk.start_char
            remapped["start"], remapped["end"] = start, end
            if 0 <= start <= end <= len(original_text):
                remapped["text"] = original_text[start:end]
        return remapped
    return result


def merge_chunk_results(original_text: str, chunks: List[TextChunk], chunk_results: List[Dict[str, Any]],
                        include_confidence: bool = False, include_spans: bool = False,
                        overlap_policy: Optional[str] = None) -> Dict[str, Any]:
    if len(chunks) != len(chunk_results):
        raise ValueError("chunks and chunk_results must have the same length")
    policy = normalize_overlap_policy(overlap_policy, default="disallow")
    remapped = [remap_result_spans(r, original_text, c) for c, r in zip(chunks, chunk_results)]
    return _strip_span_metadata(_merge_result_dicts(remapped, policy), include_confidence, include_spans)


def _ordered_keys(dicts: Iterable[Any]) -> List[str]:
    keys, seen = [], set()
    for d in dicts:
        if isinstance(d, dict):
            for k in d:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
    return keys


def _merge_result_dicts(results: List[Dict[str, Any]], overlap_policy: str = "disallow") -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for key in _ordered_keys(results):
        values = [r.get(key) for r in results if key in r]
        if key == "entities":
            merged[key] = _merge_label_maps(values, overlap_policy)
        elif key == "relation_extraction":
            merged[key] = _merge_label_maps(values, None)
        else:
            merged[key] = _merge_values(values, overlap_policy)
    return merged


def _merge_label_maps(values: List[Any], overlap_policy: Optional[str]) -> Dict[str, List[Any]]:
    merged: Dict[str, List[Any]] = {}
    for label in _ordered_keys(values):
        items: List[Any] = []
        for v in values:
            if isinstance(v, dict) and label in v:
                items.extend(_as_list(v[label]))
        merged[label] = _dedupe_items(items, overlap_policy)
    return merged


def _merge_values(values: List[Any], overlap_policy: str = "disallow") -> Any:
    non_empty = [v for v in values if v not in (None, {}, [])]
    if not non_empty:
        return values[0] if values else None
    if all(_is_classification_dict(v) for v in non_empty):
        return max(non_empty, key=lambda v: v.get("confidence", 0.0))
    if all(isinstance(v, str) for v in non_empty):
        counts = Counter(non_empty)
        return max(non_empty, key=lambda v: (counts[v], -non_empty.index(v)))
    if all(isinstance(v, list) for v in non_empty):
        return _dedupe_items([i for v in non_empty for i in v], overlap_policy)
    if all(isinstance(v, dict) for v in non_empty):
        return {k: _merge_values([v.get(k) for v in non_empty if k in v], overlap_policy)
                for k in _ordered_keys(non_empty)}
    return non_empty[0]


def _dedupe_items(items: List[Any], overlap_policy: Optional[str] = None) -> List[Any]:
    span_items = [i for i in items if _is_span_dict(i)]
    other_items = [i for i in items if not _is_span_dict(i)]
    deduped: List[Any] = []
    if span_items:
        selected = resolve_overlaps(span_items, overlap_policy, default="allow",
                                    score=lambda i: float(i.get("confidence", 0.0)),
                                    start=lambda i: int(i["start"]), end=lambda i: int(i["end"]))
        deduped.extend(sorted(selected, key=lambda i: (i["start"], i["end"], i.get("text", ""))))
    seen: Dict[str, int] = {}
    others: List[Any] = []
    for item in other_items:
        key = _canonical_key(item)
        if key not in seen:
            seen[key] = len(others)
            others.append(item)
        elif _representative_confidence(item) > _representative_confidence(others[seen[key]]):
            others[seen[key]] = item
    return deduped + others


_SPAN_RESERVED = frozenset({"text", "confidence", "start", "end"})


def _strip_span_metadata(value: Any, include_confidence: bool, include_spans: bool) -> Any:
    if isinstance(value, list):
        return [_strip_span_metadata(i, include_confidence, include_spans) for i in value]
    if isinstance(value, dict):
        if _is_span_dict(value):
            extras = {k: v for k, v in value.items() if k not in _SPAN_RESERVED}
            if not include_confidence and not include_spans and not extras:
                return value.get("text", "")
            out: Dict[str, Any] = {"text": value.get("text", "")}
            if include_confidence and "confidence" in value:
                out["confidence"] = value["confidence"]
            if include_spans:
                out["start"], out["end"] = value["start"], value["end"]
            out.update(extras)
            return out
        if _is_classification_dict(value):
            return {"label": value["label"], "confidence": value["confidence"]} if include_confidence else value["label"]
        if "text" in value and "confidence" in value and "start" not in value and "end" not in value:
            return {"text": value["text"], "confidence": value["confidence"]} if include_confidence else value["text"]
        return {k: _strip_span_metadata(i, include_confidence, include_spans) for k, i in value.items()}
    return value


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _is_span_dict(value: Any) -> bool:
    return (isinstance(value, dict) and "text" in value and "start" in value and "end" in value
            and isinstance(value["start"], int) and isinstance(value["end"], int))


def _is_classification_dict(value: Any) -> bool:
    return isinstance(value, dict) and "label" in value and "confidence" in value


def _canonical_key(value: Any) -> str:
    if isinstance(value, dict):
        return repr(sorted((k, _canonical_key(i)) for k, i in value.items() if k != "confidence"))
    if isinstance(value, list):
        return repr([_canonical_key(i) for i in value])
    return repr(value)


def _representative_confidence(value: Any) -> float:
    if isinstance(value, dict):
        if isinstance(value.get("confidence"), (int, float)):
            return float(value["confidence"])
        nested = [_representative_confidence(v) for v in value.values()]
        return max(nested) if nested else 0.0
    if isinstance(value, list):
        nested = [_representative_confidence(v) for v in value]
        return max(nested) if nested else 0.0
    return 0.0


# ---- overlap resolution (gliner2/inference/overlap.py) ------------------------------------------------------------

_ALIASES = {"allow": "allow", "all": "allow", "none": "allow", "nested": "nested", "allow_nested": "nested",
            "flat": "disallow", "disallow": "disallow", "no_overlap": "disallow", "non_overlapping": "disallow",
            "longest": "longest", "keep_longest": "longest"}


def normalize_overlap_policy(policy: Optional[str], *, default: Optional[str] = None) -> str:
    selected = default if policy is None else policy
    if selected is None:
        raise ValueError("overlap_policy=None requires a default")
    if not isinstance(selected, str):
        raise TypeError("overlap_policy must be a string or None")
    key = selected.strip().lower().replace("-", "_")
    try:
        return _ALIASES[key]
    except KeyError:
        raise ValueError(f"unknown overlap_policy {selected!r}; expected one of: allow, nested, flat/disallow, "
                         f"longest") from None


def resolve_overlaps(items: Sequence[Any], policy: Optional[str], *, score: Callable[[Any], float],
                     start: Callable[[Any], int], end: Callable[[Any], int], default: Optional[str] = None) -> List[Any]:
    canonical = normalize_overlap_policy(policy, default=default)
    if not items:
        return []

    def rank_key(row):
        index, item = row
        return (-float(score(item)), int(start(item)), int(end(item)), index)

    distinct, seen = [], set()
    for row in sorted(enumerate(items), key=rank_key):
        b = (int(start(row[1])), int(end(row[1])))
        if b not in seen:
            seen.add(b)
            distinct.append(row)

    if canonical == "allow":
        return [item for _, item in distinct]

    if canonical == "nested":
        kept = []
        for row in distinct:
            cs, ce = int(start(row[1])), int(end(row[1]))
            crossing = False
            for _, ex in kept:
                es, ee = int(start(ex)), int(end(ex))
                overlaps = cs < ee and es < ce
                contains = (cs <= es and ee <= ce) or (es <= cs and ce <= ee)
                if overlaps and not contains:
                    crossing = True
                    break
            if not crossing:
                kept.append(row)
        return [item for _, item in kept]

    if canonical == "longest":
        kept = []
        for row in distinct:
            cs, ce = int(start(row[1])), int(end(row[1]))
            if not any(int(start(o)) <= cs and ce <= int(end(o)) and (int(start(o)) < cs or ce < int(end(o)))
                       for _, o in distinct):
                kept.append(row)
        return [item for _, item in kept]

    # disallow: weighted interval scheduling, ties preferring the better confidence/start/end ranking
    by_end = sorted(distinct, key=lambda row: (int(end(row[1])), int(start(row[1])), -float(score(row[1])), row[0]))
    ends = [int(end(item)) for _, item in by_end]
    preds = [bisect.bisect_right(ends, int(start(item)), 0, i) - 1 for i, (_, item) in enumerate(by_end)]
    best: List[Tuple[float, Tuple[int, ...]]] = [(0.0, ())]

    def selection_key(selection):
        return tuple(rank_key(r) for r in sorted((by_end[i] for i in selection), key=rank_key))

    for i, (_, item) in enumerate(by_end):
        prev_score, prev_sel = best[preds[i] + 1]
        with_item = (prev_score + float(score(item)), prev_sel + (i,))
        without = best[i]
        if with_item[0] > without[0]:
            best.append(with_item)
        elif with_item[0] < without[0]:
            best.append(without)
        elif len(with_item[1]) > len(without[1]):
            best.append(with_item)
        elif len(with_item[1]) < len(without[1]):
            best.append(without)
        else:
            best.append(with_item if selection_key(with_item[1]) < selection_key(without[1]) else without)

    selected = sorted((by_end[i] for i in best[-1][1]), key=rank_key)
    return [item for _, item in selected]
