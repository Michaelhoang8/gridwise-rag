import pytest

from gridwise.retrieval import BM25, load_corpus, tokens


def test_corpus_is_chunked_by_section():
    chunks = load_corpus()
    ids = {c.id for c in chunks}
    assert "switching-and-tagging#5" in ids
    mad = next(c for c in chunks if c.section.startswith("Minimum approach"))
    assert "| 15 kV to 25 kV | 0.9 m |" in mad.text  # tables stay whole inside their section
    assert mad.code == "SOP-OPS-014"
    assert any(c.doc == "feeder-catalogue" for c in chunks)  # a document with no sections still gets a passage


def test_bm25_prefers_exact_terms():
    docs = [tokens("class 3 gloves 25 kV"), tokens("tree trimming cycle rural feeders"), tokens("per diem dinner 38 dollars")]
    s = BM25(docs).scores(tokens("dinner per diem"))
    assert s.argmax() == 2


@pytest.mark.parametrize("question,doc", [
    ("minimum approach distance 25 kV qualified worker", "switching-and-tagging"),
    ("which gloves for 25 kV", "ppe-arc-flash"),
    ("when is the emergency operations centre opened", "outage-response"),
    ("how much oil in a CP-PMT-75", "transformer-specs"),
    ("public safety power shutoff wind", "wildfire-psps"),
    ("mileage rate personal vehicle", "fleet-and-travel"),
    ("Which feeder supplies High River Hospital?", "feeder-catalogue"),
])
def test_hybrid_search_finds_the_right_document(index, question, doc):
    hits = index.search(question, k=3)
    assert doc in [h.chunk.doc for h in hits]


def test_off_topic_questions_score_low(index):
    assert max(h.dense for h in index.search("What is the capital of France?", k=3)) < 0.25
