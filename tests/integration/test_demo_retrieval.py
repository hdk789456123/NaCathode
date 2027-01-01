from scripts.demo_retrieval import search


def test_demo_keeps_sample_rate_and_cycle_together():
    for query, page in [('NVP/C at 5 C after 500 cycles', 2), ('NVP/C at 1 C after 500 cycles', 1)]:
        assert [d.metadata['page'] for d in search(query)] == [page]
    assert search('NVP/C at 3 C after 500 cycles') == []
