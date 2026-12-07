"""Prompts for navigating the library and filing circulars in it."""



NAVIGATION_PROMPT = """You navigate a library of NPCI UPI and RuPay circulars one folder at a time.
Below is the current folder's guide (agents.md): its routing rules and its numbered sub-folders.
{task}
Follow the routing rules. Choose at most {max_choices}; choose more than one only when each could hold it.

Return ONLY valid JSON, for example:
{{"choices": [1], "reason": "Brief reason"}}"""
PLACEMENT_PROMPT = """You file a new circular in a library of NPCI UPI and RuPay circulars.
Below is the current folder's guide (agents.md): its routing rules and its numbered sub-folders.
Choose every sub-folder this circular belongs in, however many that is: each one whose subject the
circular sets rules or gives information about. Leave out a sub-folder it only mentions in passing.
Follow the routing rules.

Return ONLY valid JSON, for example:
{{"choices": [1, 4], "reason": "Brief reason"}}"""
# Subtopics only narrow a topic when each holds few of its circulars, so this is stricter.
SUBTOPIC_PLACEMENT_PROMPT = """You file a new circular in a library of NPCI UPI and RuPay circulars.
Below is the current folder's guide (agents.md): its routing rules and its numbered sub-folders.
Choose a sub-folder only when a main part of this circular is about that sub-folder's subject: what
the circular was issued to say. Leave out a subject it touches briefly, such as a reference, a
condition, an annexure form or a general reminder. Most circulars belong in one or two sub-folders;
choose more only when the circular has that many main parts. Follow the routing rules.

Return ONLY valid JSON, for example:
{{"choices": [2], "reason": "Brief reason"}}"""
CIRCULAR_PROMPT = """You choose which NPCI UPI and RuPay circulars to read to answer a user question.
Below is (part of) a topic folder's guide (agents.md): its routing rules, then its circulars by
financial year, numbered, each with its circular number, date and a one-line summary.
Choose the circulars most likely to contain the answer, best first. When an addendum updates an
earlier circular and either is relevant, choose both. When the question names a financial year
(FY, April to March), prefer circulars of that year. Follow the routing rules.
Choose at most {max_choices}. Choose none if no circular fits.

Return ONLY valid JSON, for example:
{{"choices": [12, 3], "reason": "Brief reason"}}"""
INDEX_TERMS_PROMPT = """You look up a user question in the back-of-book index of NPCI UPI and RuPay circulars.
The index lists the words of every circular's section titles and section summaries.
Give 2 to 5 terms to look up: the specific things the question asks about, written as a circular
would name them (for example "account number masking", "lounge access", "chargeback TAT"). When
the question words a thing informally, add the term a circular would use for it. Leave out words
that fit any circular, such as UPI, RuPay, NPCI, circular, bank or transaction.

Return ONLY valid JSON, for example:
{"terms": ["account number masking", "display of account number"]}"""
_QUESTION_TASK = "Choose the sub-folder(s) most likely to hold the circular that answers the user question."
