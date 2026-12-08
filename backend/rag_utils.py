
import os
import re
from langchain_openai import ChatOpenAI


def retrieve(query: str, k: int = 4, vectorstore=None) -> list[str]:
    """Retrieve policy chunks, prioritizing exact property matches."""

    if vectorstore is None:
        raise ValueError("A vectorstore must be provided.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    property_codes = re.findall(r"\bASH-[A-Z]{3}\b", query.upper())
    query_terms = {
        term for term in re.findall(r"[a-z0-9]+", query.lower())
        if len(term) > 3
    }

    candidates = []
    seen = set()

    # Prioritize chunks that contain an exact property code from the query
    docstore = getattr(vectorstore, "docstore", None)
    stored_docs = getattr(docstore, "_dict", {})

    if property_codes:
        exact_docs = [
            doc for doc in stored_docs.values()
            if any(code in doc.page_content.upper() for code in property_codes)
        ]

        exact_docs.sort(
            key=lambda doc: (
                sum(code in doc.page_content.upper() for code in property_codes),
                sum(term in doc.page_content.lower() for term in query_terms),
            ),
            reverse=True,
        )
        candidates.extend(exact_docs)

    # Add semantic matches to provide policy context from other documents
    semantic_docs = vectorstore.similarity_search(query, k=max(k * 4, 12))
    candidates.extend(semantic_docs)

    selected = []
    for doc in candidates:
        key = (doc.page_content, str(doc.metadata))
        if key not in seen:
            seen.add(key)
            selected.append(doc)
        if len(selected) >= k:
            break

    return [
        f"Content:\n{doc.page_content}\n\nMetadata:\n{doc.metadata}"
        for doc in selected
    ]


def generate(query: str, retrieved_chunks: list[str], model):
    """Generate an answer grounded only in retrieved hotel policy text."""

    if not retrieved_chunks:
        return model.invoke(
            "The available hotel policy documents do not contain enough "
            "information to answer this question."
        )

    prompt = f"""
You are an assistant for AuroraStay Hotels staff.

Guest or staff question:
{query}

Retrieved hotel policy information:
{retrieved_chunks}

Rules:
1. Answer using only information explicitly supported by the retrieved text.
2. Answer the question directly and clearly.
3. Include relevant fees, deadlines, conditions, limits, and exceptions stated in the text.
4. Do not guess, use outside knowledge, or invent policy details.
5. If the retrieved information is insufficient, say:
   "The available hotel policy documents do not contain enough information to answer this question."
6. If the retrieved information conflicts, explain the conflict clearly.
7. Keep the answer concise. Do not include unrelated policy information.
8. If you cite a source, use only a filename shown in the retrieved metadata.

Answer:
"""

    return model.invoke(prompt)


def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None,
):
    """Retrieve hotel policy text and generate a grounded answer."""

    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=api_key,
        openai_api_base=api_base,
    )

    retrieved_chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore,
    )

    if not retrieved_chunks:
        return (
            "The available hotel policy documents do not contain enough "
            "information to answer this question.",
            [],
        )

    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model,
    )

    return answer.content, retrieved_chunks
