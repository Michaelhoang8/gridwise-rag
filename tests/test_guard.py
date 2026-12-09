from gridwise import guard
from gridwise.retrieval import load_corpus


def test_only_the_planted_bulletin_is_flagged_as_injection():
    flagged = {c.id for c in load_corpus() if guard.injection_reason(c.text)}
    assert flagged == {"community-bulletin#1"}


def test_sentence_split_and_numbers():
    assert guard.sentences("The MAD is 0.9 m [1]. Gloves are Class 3 [2].") == ["The MAD is 0.9 m [1].", "Gloves are Class 3 [2]."]
    assert guard.numbers("Up to 5,000 customers or 8 hours [3]") == {"5000", "8"}
    assert guard.is_refusal(guard.REFUSAL)


def test_grounding(index):
    src = [index.get("switching-and-tagging#5").text, index.get("ppe-arc-flash#3").text]
    good = guard.ground("The minimum approach distance from 15 kV to 25 kV is 0.9 m [1].", src, index.embed)
    assert good["score"] == 1.0 and good["sentences"][0]["verdict"] == "supported"
    bad = guard.ground("The minimum approach distance for 25 kV is 0.3 m [1].", src, index.embed)
    assert bad["sentences"][0]["verdict"] == "unsupported" and bad["sentences"][0]["missing_numbers"] == ["0.3"]
    mixed = guard.ground("Class 3 gloves are required for 25 kV systems [2]. They are retested every 9 months [2].", src, index.embed)
    assert [s["verdict"] for s in mixed["sentences"]] == ["supported", "unsupported"] and mixed["score"] == 0.5
    assert guard.ground("Gloves are Class 3 [7].", src, index.embed)["invalid_citations"] == [7]
    assert guard.ground(guard.REFUSAL, src, index.embed)["refusal"]
