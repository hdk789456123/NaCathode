"""Offline document retrieval with synthetic values, no API calls or trained models."""

import argparse

from langchain_core.documents import Document

from backend.infrastructure.retrieval.structured_search import compatible_context, fuse
from backend.infrastructure.retrieval.text_index import _BM25Index

SAMPLE = (
    'NVP/C delivered 114 mAh/g at 1 C after 500 cycles.',
    'NVP/C delivered 87 mAh/g at 5 C after 500 cycles.',
    'NVP delivered 103 mAh/g at 5 C after 500 cycles.',
    'NVP/C delivered 91 mAh/g at 5 C after 100 cycles.',
)


def search(query: str) -> list[Document]:
    """Fuse full-query and sample-agnostic lexical rankings, then check context."""
    from backend.infrastructure.retrieval.structured_search import sample_name

    docs = [
        Document(page_content=text, metadata={'paper_id': 'DEMO', 'page': i, 'chunk_id': str(i)})
        for i, text in enumerate(SAMPLE, 1)
    ]
    index = _BM25Index(docs, k1=1.5, b=0.75)
    subject = sample_name(query)
    queries = [query]
    if subject and (context := query.replace(subject, '').strip()):
        queries.append(context)
    ranked = fuse([index.search(text, top_k=len(docs)) for text in queries])
    return [doc for doc in ranked if compatible_context(query, doc.page_content)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question', nargs='?', default='NVP/C at 5 C after 500 cycles')
    question = parser.parse_args().question
    print('Synthetic examples only |', question)
    hits = search(question)
    for doc in hits:
        print(f"[DEMO p.{doc.metadata['page']}] {doc.page_content}")
    if not hits:
        print('No compatible context in the sample.')
