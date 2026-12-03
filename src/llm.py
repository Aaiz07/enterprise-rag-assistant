
import json
import urllib.request
import urllib.error

try:
    from .retrieval import RetrievalEngine
except ImportError:
    from retrieval import RetrievalEngine


# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:3b"

# RAG configuration
SIMILARITY_THRESHOLD = 0.30
TOP_K = 3

FALLBACK_ANSWER = (
    "I could not find this information in the provided documents."
)


def generate_answer(question, context):
    """
    Generate an answer using Ollama and retrieved document context.
    """

    system_prompt = """
You are an enterprise document question-answering assistant.

Rules:
1. Answer using ONLY the information provided in the context.
2. Do not use outside knowledge.
3. Do not invent facts, policies, names, dates, or procedures.
4. If the context does not contain enough information to answer,
   respond exactly with:
   I could not find this information in the provided documents.
5. Keep answers clear, accurate, and professional.
6. Do not claim that information exists if it is not supported
   by the context.
"""

    user_prompt = f"""
Context:
{context}

Question:
{question}

Answer:
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=180
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

            return result["message"]["content"].strip()

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Unable to connect to Ollama. "
            "Make sure Ollama is running."
        ) from error

    except (KeyError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "Invalid response received from Ollama."
        ) from error


def answer_question(question, engine):
    """
    Retrieve relevant documents and generate an answer.
    """

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    # Step 1: Retrieve relevant document chunks
    retrieved_results = engine.search(
        query=question,
        top_k=TOP_K
    )

    if not retrieved_results:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "status": "no_context"
        }

    # Step 2: Filter retrieved chunks
    relevant_results = [
        result
        for result in retrieved_results
        if result.get("score", 0) >= SIMILARITY_THRESHOLD
    ]

    if not relevant_results:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "status": "no_context"
        }

    # Step 3: Prepare context for LLM
    context_parts = []

    for index, result in enumerate(relevant_results, start=1):
        context_parts.append(
            f"""
Document {index}
Source: {result.get('source', 'Unknown')}
Page: {result.get('page', 'N/A')}

Content:
{result.get('text', '')}
"""
        )

    context = "\n".join(context_parts)

    # Step 4: Generate answer
    answer = generate_answer(
        question=question,
        context=context
    )

    # Step 5: Prepare source information
    sources = []

    for result in relevant_results:
        sources.append({
            "source": result.get("source", "Unknown"),
            "page": result.get("page"),
            "similarity": round(
                float(result.get("score", 0)),
                4
            )
        })

    # Step 6: Return structured response
    return {
        "answer": answer,
        "sources": sources,
        "status": (
            "no_answer"
            if answer == FALLBACK_ANSWER
            else "success"
        )
    }


def display_result(question, result):
    """
    Display the answer and source documents.
    """

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSTATUS:")
    print(result["status"])

    print("\nSOURCES:")

    if result["sources"]:
        for source in result["sources"]:
            print(
                f"- File: {source['source']} | "
                f"Page: {source['page']} | "
                f"Similarity: {source['similarity']}"
            )
    else:
        print("No relevant sources found.")

    print("=" * 60)


if __name__ == "__main__":

    engine = RetrievalEngine()

    test_questions = [
        "Who approves planned leave?",
        "How should unplanned absences be reported?",
        "What is the company's maternity leave policy?"
    ]

    for question in test_questions:

        result = answer_question(
            question=question,
            engine=engine
        )

        display_result(question, result)
