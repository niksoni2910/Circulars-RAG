from pageindex_rag.config import PipelineConfig
from pageindex_rag.retrieval import VectorlessRetriever


class _LLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def chat_json(self, **_):
        self.calls += 1
        return self.reply


def _retriever(tmp_path, llm):
    from pageindex_rag.catalog import PageIndexCatalog

    return VectorlessRetriever(PipelineConfig(output_dir=tmp_path), llm, PageIndexCatalog(tmp_path))


def test_a_simple_question_costs_no_split_call(tmp_path):
    llm = _LLM({"questions": ["a", "b"]})
    question = "What are the P2P and P2M limits?"
    assert _retriever(tmp_path, llm)._split_question(question) == [question]
    assert llm.calls == 0


def test_a_compound_question_is_split_when_the_reply_is_usable(tmp_path):
    question = "What is the AutoPay limit, and by what date must MOTO be enabled?"
    assert _retriever(tmp_path, _LLM({"questions": ["x?", "y?"]}))._split_question(question) == ["x?", "y?"]
    for bad in ({"questions": ["only"]}, {"questions": "x"}, [], {"questions": list("abcd")}):
        assert _retriever(tmp_path, _LLM(bad))._split_question(question) == [question]
