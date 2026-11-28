"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return ""

    def cell_text(cell):
        return " ".join(cell.stripped_strings).strip()

    def expand_rows(rows):
        expanded = []
        active = {}

        for row in rows:
            slots = {}
            next_active = {}

            for col, (remaining, value) in active.items():
                slots[col] = value
                if remaining > 1:
                    next_active[col] = (remaining - 1, value)

            cursor = 0
            cells = row.find_all(["th", "td"], recursive=False)

            for cell in cells:
                try:
                    colspan = max(1, int(cell.get("colspan", 1)))
                except (TypeError, ValueError):
                    colspan = 1

                try:
                    rowspan = max(1, int(cell.get("rowspan", 1)))
                except (TypeError, ValueError):
                    rowspan = 1

                while any(
                    col in slots
                    for col in range(cursor, cursor + colspan)
                ):
                    cursor += 1

                value = cell_text(cell)

                for col in range(cursor, cursor + colspan):
                    slots[col] = value
                    if rowspan > 1:
                        next_active[col] = (rowspan - 1, value)

                cursor += colspan

            if slots:
                width = max(slots) + 1
                expanded.append([slots.get(i, "") for i in range(width)])
            else:
                expanded.append([])

            active = next_active

        return expanded

    caption_tag = table.find("caption")
    caption = cell_text(caption_tag) if caption_tag else ""

    all_rows = table.find_all("tr")
    if not all_rows:
        return f"Caption: {caption}" if caption else ""

    thead = table.find("thead")
    if thead:
        header_rows = thead.find_all("tr")
    else:
        # Without <thead>, use the first row as the header.
        header_rows = [all_rows[0]]

    header_grid = expand_rows(header_rows)
    width = max((len(row) for row in header_grid), default=0)

    headers = []
    for col in range(width):
        parts = []
        for row in header_grid:
            value = row[col].strip() if col < len(row) else ""
            if value and value not in parts:
                parts.append(value)
        headers.append(" ".join(parts))

    header_ids = {id(row) for row in header_rows}
    data_rows = [row for row in all_rows if id(row) not in header_ids]
    data_grid = expand_rows(data_rows)

    lines = []
    if caption:
        lines.append(f"Caption: {caption}")

    for row, values in zip(data_rows, data_grid):
        cells = row.find_all(["th", "td"], recursive=False)
        if not cells or not values:
            continue

        # A single cell spanning the table width is treated as a section heading.
        try:
            group_colspan = int(cells[0].get("colspan", 1))
        except (TypeError, ValueError):
            group_colspan = 1

        if len(cells) == 1 and group_colspan > 1:
            heading = cell_text(cells[0])
            if heading:
                lines.append(heading)
            continue

        label_col = next(
            (i for i, value in enumerate(values) if value.strip()),
            None
        )
        if label_col is None:
            continue

        row_label = values[label_col].strip()
        current_line = row_label

        for col, value in enumerate(values):
            if col == label_col or not value.strip():
                continue

            column_header = (
                headers[col]
                if col < len(headers) and headers[col]
                else f"Column {col + 1}"
            )

            part = f"{column_header}: {value.strip()}"
            candidate = f"{current_line} | {part}"

            # Keep each output line within 400 characters where possible.
            # If a single row is too long, split it while repeating its row label.
            if len(candidate) > 400 and current_line != row_label:
                lines.append(current_line)
                current_line = row_label
                candidate = f"{current_line} | {part}"

            current_line = candidate

        if current_line:
            lines.append(current_line)

    return "\n".join(lines)
def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")

    def get_text(tag):
        return tag.get_text(" ", strip=True) if tag else ""

    title = get_text(soup.find("title"))
    h1 = get_text(soup.find("h1"))
    h2 = get_text(soup.find("h2"))
    subtitle = get_text(soup.select_one(".subtitle"))
    broker = get_text(soup.select_one(".broker"))

    identifying_text = " ".join(
        [title, h1, h2, subtitle, broker]
    ).casefold()

    # Determine document type.
    if re.search(r"\bannual\s+report\b", identifying_text):
        doc_type = "annual_report"
    elif re.search(r"\bearnings\s+(?:conference\s+)?call\b", identifying_text):
        doc_type = "earnings_call"
    elif re.search(
        r"\bequity\s+research\b|\bresults\s+review\b",
        identifying_text
    ):
        doc_type = "research_report"
    else:
        raise ValueError(
            f"Cannot determine document type for {file_name}"
        )

    if doc_type not in DOC_TYPES:
        raise ValueError(f"Unsupported document type: {doc_type}")

    # Extract the company under review from the main heading.
    company = re.sub(r"\s*\([^)]*\)\s*$", "", h1).strip()

    if not company:
        raise ValueError(f"Cannot determine company for {file_name}")

    # Extract the fiscal year.
    year_text = " ".join([title, h2, subtitle])

    if doc_type == "annual_report":
        year_match = re.search(
            r"\bannual\s+report\s+(20\d{2})\b",
            year_text,
            flags=re.IGNORECASE
        )
    elif doc_type == "earnings_call":
        year_match = re.search(
            r"\bfull\s+year\s+(20\d{2})\b",
            year_text,
            flags=re.IGNORECASE
        )
        if not year_match:
            year_match = re.search(
                r"\b(20\d{2})\s+earnings\b",
                year_text,
                flags=re.IGNORECASE
            )
    else:
        year_match = re.search(
            r"\bFY\s*[-:]?\s*(20\d{2})\b",
            year_text,
            flags=re.IGNORECASE
        )

    if not year_match:
        raise ValueError(
            f"Cannot determine fiscal year for {file_name}"
        )

    fiscal_year = int(year_match.group(1))

    # Remove non-content elements.
    for tag in soup.find_all(["nav", "script", "style", "noscript"]):
        tag.decompose()

    # Convert tables using Task 1.1.
    for table in list(soup.find_all("table")):
        converted = table_to_text(str(table))
        if converted:
            table.replace_with(converted)
        else:
            table.decompose()

    full_text = soup.get_text(separator="\n", strip=True)

    lines = [
        line.strip()
        for line in full_text.splitlines()
        if line.strip()
    ]

    if not lines:
        raise ValueError(f"No text extracted from {file_name}")

    # Split long lines without discarding content.
    units = []

    for line in lines:
        while len(line) > MAX_CHUNK_CHARS:
            split_at = line.rfind(" ", 0, MAX_CHUNK_CHARS + 1)

            if split_at <= 0:
                split_at = MAX_CHUNK_CHARS

            units.append(line[:split_at].strip())
            line = line[split_at:].strip()

        if line:
            units.append(line)

    metadata = {
        "source": file_name,
        "company": company,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }

    # Combine lines into chunks of at most MAX_CHUNK_CHARS.
    chunks = []
    current_parts = []
    current_length = 0

    for unit in units:
        added_length = len(unit) if not current_parts else len(unit) + 1

        if (
            current_parts
            and current_length + added_length > MAX_CHUNK_CHARS
        ):
            chunks.append(
                Document(
                    page_content="\n".join(current_parts),
                    metadata=metadata.copy()
                )
            )
            current_parts = []
            current_length = 0
            added_length = len(unit)

        current_parts.append(unit)
        current_length += added_length

    if current_parts:
        chunks.append(
            Document(
                page_content="\n".join(current_parts),
                metadata=metadata.copy()
            )
        )

    return chunks



def parse_query(question: str) -> dict:
    """Task 2.2: extract companies, fiscal year and document type."""
    question = str(question or "").strip()

    # Ask the LLM to identify company entities only.
    prompt = (
        "Extract every company explicitly mentioned in the question below.\n"
        "Return ONLY a valid JSON object in this exact format: "
        '{"companies": ["Company A", "Company B"]}\n'
        "Rules:\n"
        "- Include every company mentioned, even if it may not exist in the corpus.\n"
        "- Preserve each company's name as written in the question.\n"
        "- Do not include brokers, investment banks, research firms, auditors, "
        "or other non-company organizations.\n"
        "- Do not invent companies.\n"
        "- If no company is mentioned, return an empty list.\n"
        f"Question: {question}"
    )

    companies = []

    # Exclude organizations that only provide ratings or forecasts.
    excluded_names = set()
    provider_patterns = [
        r"\bdid\s+(.+?)\s+give\s+",
        r"\b(?:forecast|rating|target price|price target)\s+for\s+.+?\s+by\s+(.+?)(?:[?.]|$)",
        r"\b(?:research report|results review)\s+(?:for|on)\s+.+?\s+by\s+(.+?)(?:[?.]|$)",
    ]

    for pattern in provider_patterns:
        for provider in re.findall(pattern, question, flags=re.IGNORECASE):
            provider_key = company_key(provider.strip())
            if provider_key:
                excluded_names.add(provider_key)

    try:
        response = make_llm(
            temperature=0.0,
            thinking=False,
            max_tokens=256
        ).invoke(prompt)

        raw = str(response.content).strip()
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        data = json.loads(match.group(0) if match else raw)

        candidates = data.get("companies", []) if isinstance(data, dict) else []
        if isinstance(candidates, list):
            seen = set()
            for item in candidates:
                if not isinstance(item, str) or not item.strip():
                    continue
                name = item.strip()
                key = company_key(name)
                if key and key not in seen and key not in excluded_names:
                    companies.append(name)
                    seen.add(key)
    except Exception:
        companies = []

    # Extract the year explicitly stated in the question.
    year_match = re.search(
        r"\b(?:FY|fiscal\s+year)\s*[-:]?\s*((?:19|20)\d{2})\b",
        question,
        flags=re.IGNORECASE
    )
    if year_match is None:
        year_match = re.search(
            r"\b(?:31\s+)?(?:December|Dec)\s+\d{1,2},?\s*((?:19|20)\d{2})\b",
            question,
            flags=re.IGNORECASE
        )
    if year_match is None:
        year_match = re.search(
            r"\b(?:19|20)\d{2}\b",
            question
        )

    fiscal_year = int(year_match.group(1) if year_match.lastindex else year_match.group(0)) if year_match else None

    # Classify the requested document type using the question wording.
    q = question.casefold()
    if "earnings call" in q or "conference call" in q:
        doc_type = "earnings_call"
    elif any(term in q for term in (
        "research report", "results review", "target price",
        "price target", "rating", "forecast"
    )):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"

    return {
        "companies": companies,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type
    }


def _expand_token(token: str) -> list[str]:
    """Return the original token and conservative morphological variants."""
    variants = {token}

    if len(token) > 4 and token.endswith("ies"):
        variants.add(token[:-3] + "y")

    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        variants.add(stem)
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            variants.add(stem[:-1])

    if len(token) > 4 and token.endswith("ed"):
        stem = token[:-2]
        variants.add(stem)
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            variants.add(stem[:-1])

    if (
        len(token) > 3
        and token.endswith("s")
        and not token.endswith(("ss", "is", "us"))
    ):
        variants.add(token[:-1])

    return sorted(variants)


def _expand_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", squash(text))
    expanded = []
    for token in tokens:
        expanded.extend(_expand_token(token))
    return expanded


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    from rank_bm25 import BM25Okapi

    chunks = list(chunks)
    tokenized = [_expand_tokens(chunk.page_content) for chunk in chunks]
    bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    return {
        "chunks": chunks,
        "tokenized": tokenized,
        "bm25": bm25
    }


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    chunks = index.get("chunks", [])
    bm25 = index.get("bm25")
    if not chunks or bm25 is None:
        return []

    parsed = parse_query(question)
    companies = parsed.get("companies") or []
    if isinstance(companies, str):
        companies = [companies]

    company_keys = {
        company_key(name)
        for name in companies
        if company_key(name)
    }

    fiscal_year = as_year(parsed.get("fiscal_year"))
    doc_type = parsed.get("doc_type")

    # Company identity remains a strict filter.
    eligible = list(range(len(chunks)))
    if company_keys:
        company_matches = [
            i for i in eligible
            if company_key(chunks[i].metadata.get("company", "")) in company_keys
        ]
        if not company_matches:
            return []
        eligible = company_matches

    # Report year may differ from the financial period asked about.
    # Apply it only when it leaves at least one candidate.
    if fiscal_year is not None:
        year_matches = [
            i for i in eligible
            if as_year(chunks[i].metadata.get("fiscal_year")) == fiscal_year
        ]
        if year_matches:
            eligible = year_matches

    # The inferred document type may be imperfect.
    # Keep the previous candidate set if this filter matches nothing.
    if doc_type in DOC_TYPES:
        type_matches = [
            i for i in eligible
            if chunks[i].metadata.get("doc_type") == doc_type
        ]
        if type_matches:
            eligible = type_matches

    query_tokens = re.findall(r"[a-z0-9]+", squash(question))
    if not query_tokens:
        return []

    # Company names and dates are handled by metadata filters.
    company_tokens = {
        token
        for name in companies
        for token in re.findall(r"[a-z0-9]+", squash(name))
    }

    ranking_stopwords = {
        "which", "what", "who", "when", "where", "why", "how",
        "much", "many", "did", "does", "do", "is", "are",
        "was", "were", "has", "have", "had", "the", "a", "an",
        "of", "in", "on", "at", "by", "for", "from", "to",
        "and", "or", "more", "less", "than", "between", "as",
        "it", "its", "their", "this", "that", "with",
        "company", "companies", "compare", "compared",
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november",
        "december"
    }

    ranking_tokens = [
        token
        for token in query_tokens
        if token not in ranking_stopwords
        and token not in company_tokens
        and not token.isdigit()
        and not re.fullmatch(r"(?:fy)?(?:19|20)\d{2}", token)
    ]

    if not ranking_tokens:
        ranking_tokens = query_tokens

    # Use the same token expansion as the corpus index.
    expanded_query_tokens = [
        variant
        for token in ranking_tokens
        for variant in _expand_token(token)
    ]

    scores = bm25.get_scores(expanded_query_tokens)
    ranked = sorted(
        eligible,
        key=lambda i: scores[i],
        reverse=True
    )
    ranked = [i for i in ranked if scores[i] > 0]

    if not ranked:
        return []

    selected = []

    # For comparison questions, try to include each requested company.
    for company in companies:
        key = company_key(company)
        if not key:
            continue

        best = next(
            (
                i for i in ranked
                if company_key(chunks[i].metadata.get("company", "")) == key
                and i not in selected
            ),
            None
        )

        if best is not None and len(selected) < MAX_RETRIEVED:
            selected.append(best)

    # Fill remaining slots with the highest-scoring chunks.
    for i in ranked:
        if i not in selected:
            selected.append(i)
        if len(selected) >= MAX_RETRIEVED:
            break

    selected_chunks = [chunks[i] for i in selected]

    # Task 3: conservatively verify whether retrieved passages
    # contain direct evidence for the question.
    verification_prompt = f"""You are checking whether retrieved company-report passages
contain sufficient evidence to answer the exact question.

Question:
{question}

Retrieved passages:
{format_context(selected_chunks)}

Check the following:

- The evidence must refer to the exact company or companies in the question.
- The evidence must disclose the exact metric requested, not merely mention
  a related topic or metric.
- The requested fiscal year or reporting date must be explicitly connected
  to the requested metric and its value.
- A requested year's actual figure may appear in a later report's
  comparative columns. This is valid evidence even if the report metadata
  year is later.
- Do not use figures from other years as substitutes for the requested year.
- For questions asking for historical reported results, forecasts or
  estimates cannot substitute for actual reported figures.
- For comparisons, sufficient evidence must be present for every company.

Return SUPPORTED only when the passages contain direct evidence for all
required parts of the question.
Return UNSUPPORTED when the requested metric-year evidence is absent,
the company is wrong, or only an estimate is available.
Return UNCERTAIN only when the evidence is genuinely ambiguous.

Reply with exactly one label:
SUPPORTED
UNSUPPORTED
UNCERTAIN
"""

    try:
        verifier = make_llm(
            temperature=0.0,
            thinking=False,
            max_tokens=16
        )
        verification = verifier.invoke(verification_prompt)
        verdict_text = str(
            getattr(verification, "content", verification)
        ).strip().upper()
        first_line = verdict_text.splitlines()[0].strip() if verdict_text else ""
        verdict = re.sub(r"[^A-Z_]", "", first_line)

        # Reject only a clear UNSUPPORTED verdict.
        if verdict == "UNSUPPORTED":
            return []
    except Exception:
        # Preserve retrieval results if verification fails.
        pass

    return selected_chunks


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
