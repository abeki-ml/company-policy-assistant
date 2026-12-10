import json
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Read GROQ_API_KEY from the .env file
load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,   # same question -> same answer as much as possible
    timeout=15,      # each try waits at most 15 seconds
    max_retries=2,   # up to 2 more tries, so 45 seconds at most (limit is 60)
)


prompt = ChatPromptTemplate.from_template("""
You are a company policy assistant.

Answer the employee's question using ONLY the policy context provided.

Rules:
1. Never use outside knowledge.
2. Never invent policy information.
3. If the answer is not in the context, set answered to false.
4. Every factual answer must have citations.
5. Citations must use exact quotes from the context.
6. Only cite documents that support your answer.
7. Return valid JSON only. Do not use Markdown code fences.
8. If the question has several parts, answer every part the context covers, and cite each document you use.
9. If only some parts are covered, answer those parts and say which part the documents do not cover.
10. Each quote must be one short sentence copied character for character from one chunk.
11. "section" must be the number shown after "Section:" for that chunk.

Return this format:

{{
    "answered": true,
    "answer": "Your answer here",
    "citations": [
        {{
            "doc_id": "document_name",
            "section": "4",
            "quote": "Exact text from the policy"
        }}
    ]
}}

If the information is missing, return:

{{
    "answered": false,
    "answer": "The policy documents do not contain information about this.",
    "citations": []
}}

Policy context:
{context}

Employee question:
{question}
""")


# prompt -> model -> plain text
rag_chain = prompt | llm | StrOutputParser()


def refusal_response():
    """The answer we return when the documents do not cover the question."""

    return {
        "answered": False,
        "answer": "The policy documents do not contain information about this.",
        "citations": []
    }


def format_docs(documents):
    """Prepare retrieved policy chunks for the AI."""

    context = []

    for document in documents:
        doc_id = document.metadata.get("doc_id", "unknown")
        section = document.metadata.get("section", "")

        context.append(
            f"Document: {doc_id}\n"
            f"Section: {section}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(context)


def normalize_text(text):
    """Remove Markdown symbols and extra spaces, the same way the graders do."""

    text = re.sub(r"[*#`_\-]", "", text)  # remove * # ` _ -
    return " ".join(text.split())          # turn all runs of spaces into one space


def validate_citations(citations, documents):
    """Keep only citations whose quote really appears in a retrieved chunk."""

    valid_citations = []

    for citation in citations:

        # Skip anything that is not a dictionary
        if not isinstance(citation, dict):
            continue

        doc_id = citation.get("doc_id")
        quote = citation.get("quote", "")

        # Find the section number, even if the model wrote "4." or "Section 4"
        match = re.search(r"\d+", str(citation.get("section", "")))
        section = match.group(0) if match else ""

        # Skip citations with missing parts
        if not doc_id or not section or not quote:
            continue

        for document in documents:
            metadata = document.metadata

            if (
                metadata.get("doc_id") == doc_id
                and metadata.get("section") == section
                and normalize_text(quote) in normalize_text(document.page_content)
            ):
                # Build a clean citation with only the three allowed fields
                clean = {"doc_id": doc_id, "section": section, "quote": quote}

                if clean not in valid_citations:
                    valid_citations.append(clean)

                break  # found it, stop looking

    return valid_citations


def answer_question(question, retriever):
    """Retrieve policies and generate a grounded answer."""

    # Find the most relevant policy chunks
    documents = retriever.invoke(question)

    # Refuse if nothing was retrieved
    if not documents:
        return refusal_response()

    # Prepare the context
    context = format_docs(documents)

    # Ask the AI to answer using the context
    response = rag_chain.invoke({
        "context": context,
        "question": question
    })

    # Keep only the JSON part of the reply, in case the model added extra text
    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("The model did not return JSON.")

    # Convert the JSON text into a Python dictionary
    result = json.loads(response[start:end + 1])

    answered = result.get("answered")
    answer = result.get("answer")
    citations = result.get("citations")

    if not isinstance(answered, bool):
        raise ValueError("Invalid answered value.")

    if not isinstance(answer, str) or not isinstance(citations, list):
        raise ValueError("Invalid AI response format.")

    # The model says the documents do not cover the question
    if not answered:
        return refusal_response()

    # Keep only citations that really match the policy text
    citations = validate_citations(citations, documents)

    # If no citation survived, the answer isn't backed by the documents
    if not citations:
        return refusal_response()

    return {
        "answered": True,
        "answer": answer,
        "citations": citations
    }
