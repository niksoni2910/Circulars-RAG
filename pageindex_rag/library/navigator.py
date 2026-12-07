"""Choosing folders and circulars by reading the guides with the LLM."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..common.token_budget import char_budget
from ..config import LARGE_CONTEXT_TOKENS, PipelineConfig
from .topics import topic_subtopics
from .prompts import (
    CIRCULAR_PROMPT,
    INDEX_TERMS_PROMPT,
    NAVIGATION_PROMPT,
    PLACEMENT_PROMPT,
    SUBTOPIC_PLACEMENT_PROMPT,
    _QUESTION_TASK,
)
from .guide_format import (
    GUIDE_NAME,
    _CIRCULAR_LINE,
    guide_for_prompt,
    product_topics,
    products_named,
    read_choices,
    topic_guide_parts,
    topic_slug,
)
from .guide_writer import _clip

logger = logging.getLogger(__name__)


# At most this many folders are searched at each step of a question. Filing a circular
# has no limit: it goes in every folder it belongs in.
MAX_PRODUCTS = 2
MAX_TOPICS = 2
MAX_SUBTOPICS = 2
NAVIGATION_REPLY_TOKENS = 150


def _choice_limit(config: PipelineConfig, default: int) -> int:
    return default + 1 if config.llm.context_tokens >= LARGE_CONTEXT_TOKENS else default


MAX_INDEX_TERMS = 5


@dataclass
class Route:
    """Where a question was sent: products, (product, topic, folder) and each step taken."""

    products: List[str] = field(default_factory=list)
    topics: List[Tuple[str, str, str]] = field(default_factory=list)
    steps: List[Dict[str, object]] = field(default_factory=list)


class LibraryNavigator:
    """Reads the agents.md guides with the LLM to choose folders and circulars."""

    def __init__(self, config, llm_client, library_dir: Path):
        self.config = config
        self.llm = llm_client
        self.library_dir = Path(library_dir)

    @property
    def root_guide(self) -> Path:
        return self.library_dir / GUIDE_NAME

    def available(self) -> bool:
        return self.root_guide.exists()

    def topic_guide(self, product: str, folder: str) -> Path:
        return self.library_dir / product / folder / GUIDE_NAME

    def _ask(self, system: str, user: str):
        try:
            return self.llm.chat_json(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                model=self.config.llm.effective_query_model,
                max_tokens=NAVIGATION_REPLY_TOKENS,
            )
        except Exception as exc:
            logger.warning("Navigation call failed (%s)", exc)
            return None

    def _budget(self, *texts: str) -> int:
        return char_budget(self.config.llm.context_tokens, *texts, reply_tokens=NAVIGATION_REPLY_TOKENS)

    def choose(
        self,
        guide: Path,
        subject: str,
        max_choices: Optional[int] = None,
        filing_prompt: str = PLACEMENT_PROMPT,
    ) -> Tuple[List[Tuple[str, str]], str]:
        """(title, folder) of the sub-folders the LLM chose from a guide, and its reason.
        With max_choices, the subject is a question; without it, a circular being filed."""
        choices = read_choices(guide)
        if not choices:
            return [], "guide lists no sub-folders"
        if len(choices) == 1:
            return [(choices[0][1], choices[0][2])], "only one sub-folder"
        if max_choices is None:
            system, max_choices = filing_prompt.format(), len(choices)
        else:
            system = NAVIGATION_PROMPT.format(task=_QUESTION_TASK, max_choices=max_choices)
        budget = self._budget(system, subject)
        user = f"{subject}\n\nGuide ({guide.relative_to(self.library_dir).as_posix()}):\n" + guide_for_prompt(
            guide, max(budget - 40, 500)
        )
        result = self._ask(system, user)
        if result is None:
            return [], "LLM call failed"
        by_number = {n: (title, folder) for n, title, folder in choices}
        names = {}
        for n, title, folder in choices:
            names[title.lower()] = n
            names[folder.lower()] = n
        picked = [by_number[n] for n in parse_numbers(result, set(by_number), max_choices, names)]
        return picked, _reason(result)

    def route(self, question: str) -> Route:
        """Send a question down the root and product guides to at most MAX_TOPICS
        topic folders per product."""
        route = Route()
        if not self.available():
            return route
        subject = f"User question: {question}"
        known = {folder for _, _, folder in read_choices(self.root_guide)}
        named = [p for p in products_named(question) if p in known]
        if named:
            route.products = named
            route.steps.append({"guide": GUIDE_NAME, "chosen": named, "reason": "product named in the question"})
        else:
            picked, reason = self.choose(self.root_guide, subject, MAX_PRODUCTS)
            route.products = [folder for _, folder in picked]
            route.steps.append({"guide": GUIDE_NAME, "chosen": route.products, "reason": reason})

        for product in route.products:
            guide = self.library_dir / product / GUIDE_NAME
            picked, reason = self.choose(guide, subject, _choice_limit(self.config, MAX_TOPICS))
            route.steps.append({"guide": f"{product}/{GUIDE_NAME}", "chosen": [t for t, _ in picked],
                                "reason": reason})
            for topic, folder in picked:
                topic_guide = self.topic_guide(product, folder)
                if not read_choices(topic_guide):
                    route.topics.append((product, topic, folder))
                    continue
                # A split topic: one more level, its subtopics.
                subs, reason = self.choose(
                    topic_guide, subject, _choice_limit(self.config, MAX_SUBTOPICS)
                )
                route.steps.append({"guide": f"{product}/{folder}/{GUIDE_NAME}", "chosen": [s for s, _ in subs],
                                    "reason": reason})
                route.topics += [(product, f"{topic} > {sub}", f"{folder}/{sub_folder}") for sub, sub_folder in subs]
        return route

    def choose_circulars(
        self,
        question: str,
        route: Route,
        max_docs: int,
        index_listing: Optional[Callable[[List[str], int], str]] = None,
    ) -> Tuple[List[str], List[Dict[str, object]]]:
        """doc_ids the LLM chose from the topic guides of a route, best first, and the steps.

        A long topic guide is read in parts. index_listing(chosen, budget_chars) gives
        numbered circular lines from the term index (term_index.py), in the topic
        guides' line format, for circulars not chosen yet; they are read as one more
        part. When
        more than max_docs are chosen overall, one more call picks max_docs from the
        chosen circulars' lines.
        """
        subject = f"User question: {question}"
        system = CIRCULAR_PROMPT.format(max_choices=max_docs)
        budget = self._budget(system, subject)
        chosen: List[str] = []
        line_of: Dict[str, str] = {}
        steps: List[Dict[str, object]] = []

        def read_part(name: str, part: str) -> None:
            in_part = {}
            for line in part.splitlines():
                match = _CIRCULAR_LINE.match(line)
                if match:
                    in_part[int(match.group(1))] = match.group(2)
                    line_of.setdefault(match.group(2), line.split(". ", 1)[-1])
            if not in_part:
                return
            result = self._ask(system, f"{subject}\n\n{name}:\n{part}")
            picked = [in_part[n] for n in parse_numbers(result, set(in_part), max_docs)] if result else []
            steps.append({"guide": name, "chosen": picked, "reason": _reason(result) if result else "LLM call failed"})
            chosen.extend(doc_id for doc_id in picked if doc_id not in chosen)

        for product, topic, folder in route.topics:
            guide = self.topic_guide(product, folder)
            for part in topic_guide_parts(guide, max(budget - 60, 800)):
                read_part(f"Guide ({product}/{folder}/{GUIDE_NAME})", part)
        if index_listing:
            listing = index_listing(list(chosen), max(budget - 120, 800))
            if listing:
                read_part("Index of section titles (circulars not chosen from the topic guides)", listing)

        if len(chosen) > max_docs:
            listing = "\n".join(f"{n}. {line_of.get(doc_id, doc_id)}" for n, doc_id in enumerate(chosen, 1))
            result = self._ask(system, f"{subject}\n\nCirculars chosen from the topic guides:\n{listing}")
            numbers = parse_numbers(result, set(range(1, len(chosen) + 1)), max_docs) if result else []
            final = [chosen[n - 1] for n in numbers] or chosen[:max_docs]
            steps.append({"guide": "final choice", "chosen": final,
                          "reason": _reason(result) if result else "LLM call failed; kept the first"})
            chosen = final
        return chosen, steps

    def index_terms(self, question: str) -> List[str]:
        """Terms to look up in the term index for a question, chosen by the LLM."""
        result = self._ask(INDEX_TERMS_PROMPT, f"User question: {question}")
        raw = result.get("terms") if isinstance(result, dict) else result
        if not isinstance(raw, list):
            return []
        terms = []
        for item in raw:
            term = re.sub(r"\s+", " ", str(item)).strip()
            if term and term.lower() not in {t.lower() for t in terms}:
                terms.append(term)
        return terms[:MAX_INDEX_TERMS]

    def place(self, product: str, circular_number: str, subject: str, description: str) -> List[str]:
        """Topics a new circular belongs in, chosen from its product's guide; [] when
        the guide is missing or the LLM gives no valid topic (keywords decide then)."""
        guide = self.library_dir / product / GUIDE_NAME
        if not guide.exists():
            return []
        text = (
            "New circular:\n"
            f"circular: {circular_number or 'N/A'}\n"
            f"subject: {_clip(subject, 300)}\n"
            f"summary: {_clip(description, 700)}"
        )
        allowed = set(product_topics(product))
        picked, _ = self.choose(guide, text)
        return [topic for topic, _ in picked if topic in allowed]

    def place_subtopics(
        self, product: str, topics: Iterable[str], circular_number: str, subject: str, description: str
    ) -> List[str]:
        """Subtopics of a circular in each of its topics that is split, chosen from the
        topic's guide; [] when none is chosen (keywords decide then)."""
        text = (
            "New circular:\n"
            f"circular: {circular_number or 'N/A'}\n"
            f"subject: {_clip(subject, 300)}\n"
            f"summary: {_clip(description, 700)}"
        )
        found: List[str] = []
        for topic in topics:
            allowed = topic_subtopics(topic)
            guide = self.topic_guide(product, topic_slug(topic))
            if not allowed or not guide.exists():
                continue
            picked, _ = self.choose(guide, text, filing_prompt=SUBTOPIC_PLACEMENT_PROMPT)
            found +=[sub for sub, _ in picked if sub in allowed and sub not in found]
        return found


def _reason(result) -> str:
    return str(result.get("reason", "")) if isinstance(result, dict) else ""


def parse_numbers(
    result, valid: Iterable[int], max_choices: int, names: Optional[Dict[str, int]] = None
) -> List[int]:
    """Valid choice numbers from a reply such as {"choices": [2, "3"]}, in order.

    A number may be written as 2, "2" or "[2]", or inside {"number": 2}; with
    names, a title or folder name also counts. Anything else is ignored.
    """
    valid = set(valid)
    raw = result.get("choices") if isinstance(result, dict) else result
    if not isinstance(raw, list):
        raw = [raw] if raw is not None else []
    picked: List[int] = []
    for item in raw:
        if isinstance(item, dict):
            item = item.get("number", item.get("choice", item.get("title", "")))
        text = str(item).strip().strip("[]") if item is not None else ""
        number: Optional[int] = None
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            number = int(item)
        elif text.isdigit():
            number = int(text)
        elif names and text.lower() in names:
            number = names[text.lower()]
        if number in valid and number not in picked:
            picked.append(number)
        if len(picked) >= max_choices:
            break
    return picked
