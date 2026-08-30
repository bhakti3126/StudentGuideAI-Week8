from dotenv import load_dotenv

load_dotenv()

from langchain_chroma import Chroma
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain_core.prompts import ChatPromptTemplate


# ============================================================
# CONFIGURATION
# ============================================================

DB_PATH = "chroma_db"
MAX_HISTORY = 6


# ============================================================
# EMBEDDINGS
# ============================================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# ============================================================
# CHROMA VECTOR DATABASE
# ============================================================

vector_store = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings,
)


# ============================================================
# RETRIEVER
# ============================================================

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


# ============================================================
# GEMINI LLM
# ============================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    timeout=30,
    max_retries=1,
)


# ============================================================
# PROMPT
# ============================================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are Student Guide AI, an AI study assistant.

Answer ONLY using the provided context.

If the context does not contain the answer, reply exactly:

I couldn't find the answer in the uploaded documents.

Do not make up information.

Keep answers clear, accurate and student-friendly.

You can help students with:

- Explaining concepts
- Simplifying difficult topics
- Giving examples
- Summarizing topics
- Generating study questions
- Giving advantages and disadvantages
- Comparing concepts

Use the conversation history to understand
follow-up questions such as:

- Explain it simply.
- Give an example.
- Why?
- What are its advantages?
- What are its disadvantages?
- Summarize it.

Conversation History:
{history}

Context:
{context}
"""
    ),
    (
        "human",
        "{input}"
    ),
])


# ============================================================
# DOCUMENT CHAIN
# ============================================================

document_chain = create_stuff_documents_chain(
    llm,
    prompt,
)


# ============================================================
# CONVERSATION MEMORY
# ============================================================

_history = []


# ============================================================
# BUILD CONTEXT-AWARE RETRIEVAL QUERY
# ============================================================

def build_retrieval_query(question):

    if not _history:
        return question

    recent_user_questions = []

    for item in _history:

        if item.startswith("User:"):

            recent_user_questions.append(
                item.replace("User:", "").strip()
            )

    if not recent_user_questions:
        return question

    previous_question = recent_user_questions[-1]

    follow_up_words = [
        "it",
        "this",
        "that",
        "they",
        "them",
        "its",
        "their",
        "why",
        "how",
        "example",
        "examples",
        "simply",
        "simple",
        "summarize",
        "summary",
        "advantages",
        "disadvantages",
        "benefits",
        "limitations",
    ]

    question_lower = question.lower()

    is_follow_up = (
        len(question.split()) <= 8
        or any(
            word in question_lower
            for word in follow_up_words
        )
    )

    if is_follow_up:

        return (
            f"{previous_question} {question}"
        )

    return question


# ============================================================
# EXTRACT GEMINI RESPONSE TEXT
# ============================================================

def extract_answer(response):

    # Normal string response
    if isinstance(response, str):
        return response.strip()

    # Gemini structured content
    if isinstance(response, list):

        answer_parts = []

        for item in response:

            if isinstance(item, dict):

                if item.get("type") == "text":

                    text = item.get("text", "")

                    if text:
                        answer_parts.append(text)

            elif isinstance(item, str):

                answer_parts.append(item)

        return "\n".join(answer_parts).strip()

    # Fallback
    return str(response).strip()


# ============================================================
# RAG FUNCTION
# ============================================================

def ask_question(question: str):

    global _history

    try:

        # ----------------------------------------------------
        # BUILD RETRIEVAL QUERY
        # ----------------------------------------------------

        retrieval_query = build_retrieval_query(
            question
        )

        print("DEBUG 1: Starting retrieval...")
        print("DEBUG 2: Query =", retrieval_query)


        # ----------------------------------------------------
        # RETRIEVE DOCUMENTS
        # ----------------------------------------------------

        docs = retriever.invoke(
            retrieval_query
        )

        print("DEBUG 3: Retrieval completed!")
        print(
            "DEBUG 4: Documents found =",
            len(docs)
        )
        print("\n========== RETRIEVED DOCUMENTS ==========")

        for i, doc in enumerate(docs, 1):

            print(f"\n--- Document {i} ---")

            print(
        "Source:",
        doc.metadata.get("source", "Unknown")
    )

            print(
        "Page:",
        doc.metadata.get("page", "Unknown")
    )

            print(
        "Content:",
        doc.page_content[:1000]
    )

        print("=========================================\n")

        # ----------------------------------------------------
        # NO DOCUMENTS
        # ----------------------------------------------------

        if not docs:

            return {
                "answer": (
                    "I couldn't find the answer in "
                    "the uploaded documents."
                ),
                "sources": []
            }


        # ----------------------------------------------------
        # CONVERSATION HISTORY
        # ----------------------------------------------------

        history_text = "\n".join(
            _history[-MAX_HISTORY:]
        )


        # ----------------------------------------------------
        # GEMINI ANSWER GENERATION
        # ----------------------------------------------------

        print(
            "DEBUG 5: Starting Gemini "
            "answer generation..."
        )

        response = document_chain.invoke(
            {
                "input": question,
                "context": docs,
                "history": history_text,
            }
        )

        print(
            "DEBUG 6: Gemini answer "
            "generation completed!"
        )


        # ----------------------------------------------------
        # EXTRACT ANSWER
        # ----------------------------------------------------

        answer = extract_answer(
            response
        )

        print(
            "DEBUG 7: Answer =",
            answer
        )


        # ----------------------------------------------------
        # EXTRACT SOURCES
        # ----------------------------------------------------

        sources = []

        for doc in docs:

            source = doc.metadata.get(
                "source",
                "Unknown document"
            )

            page = doc.metadata.get(
                "page",
                None
            )

            # PyPDFLoader pages are zero-based
            if page is not None:

                try:
                    page = int(page) + 1

                except Exception:
                    pass


            source_info = {
                "source": source,
                "page": page
            }


            if source_info not in sources:

                sources.append(
                    source_info
                )


        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        _history.append(
            f"User: {question}"
        )

        _history.append(
            f"Assistant: {answer}"
        )


        # ----------------------------------------------------
        # LIMIT HISTORY
        # ----------------------------------------------------

        if len(_history) > 20:

            _history = _history[-20:]


        # ----------------------------------------------------
        # RETURN RESULT
        # ----------------------------------------------------

        return {
            "answer": answer,
            "sources": sources
        }


    except Exception as e:

        print(
            "\n================ RAG ERROR ================"
        )

        print(
            "ERROR TYPE:",
            type(e).__name__
        )

        print(
            "ERROR:",
            str(e)
        )

        print(
            "============================================\n"
        )


        return {
            "answer": (
                f"RAG ERROR: "
                f"{type(e).__name__}: {str(e)}"
            ),
            "sources": []
        }


# ============================================================
# INTELLIGENT AI AGENT
# ============================================================

def ask_agent(question: str):

    try:

        question_lower = (
            question.lower().strip()
        )


        # ====================================================
        # QUESTION GENERATION
        # ====================================================

        if (
            "generate question" in question_lower
            or "generate questions" in question_lower
            or "create question" in question_lower
            or "create questions" in question_lower
            or "make question" in question_lower
            or "make questions" in question_lower
            or "practice question" in question_lower
            or "practice questions" in question_lower
            or "exam question" in question_lower
            or "exam questions" in question_lower
            or "quiz me" in question_lower
        ):

            task = "question_generation"

            final_query = f"""
Student request:
{question}

The student wants study or exam questions.

Generate useful questions based ONLY on
the uploaded study material.

Include:

1. Definition questions
2. Conceptual questions
3. Comparison questions
4. Application-based questions

Do not use information outside
the uploaded documents.
"""


        # ====================================================
        # SUMMARIZATION
        # ====================================================

        elif (
            "summarize" in question_lower
            or "summarise" in question_lower
            or "summary" in question_lower
            or "short notes" in question_lower
            or "key points" in question_lower
            or "important points" in question_lower
        ):

            task = "summarization"

            final_query = f"""
Student request:
{question}

The student wants a summary.

Summarize the relevant information
from the uploaded study material.

Keep the answer:

- Short
- Clear
- Student-friendly
- Useful for exam revision

Use ONLY the uploaded documents.
"""


        # ====================================================
        # SIMPLE EXPLANATION
        # ====================================================

        elif (
            "explain simply" in question_lower
            or "explain in simple words" in question_lower
            or "explain in simple language" in question_lower
            or "simple explanation" in question_lower
            or "simple words" in question_lower
            or "easy explanation" in question_lower
            or "easy words" in question_lower
            or "beginner" in question_lower
            or "explain like" in question_lower
        ):

            task = "simple_explanation"

            final_query = f"""
Student request:
{question}

The student wants a simple explanation.

Explain the requested topic in very
simple, clear and student-friendly language.

Avoid unnecessary technical complexity.

Use ONLY information available in
the uploaded study material.
"""


        # ====================================================
        # ADVANTAGES / DISADVANTAGES
        # ====================================================

        elif (
            "advantages" in question_lower
            or "disadvantages" in question_lower
            or "benefits" in question_lower
            or "limitations" in question_lower
            or "pros and cons" in question_lower
            or "pros" in question_lower
            or "cons" in question_lower
        ):

            task = "advantages_disadvantages"

            final_query = f"""
Student request:
{question}

The student wants advantages,
disadvantages, benefits or limitations.

Answer using ONLY information
from the uploaded study material.

Use clear bullet points where appropriate.
"""


        # ====================================================
        # NORMAL QUESTION
        # ====================================================

        else:

            task = "question_answering"

            final_query = question


        # ====================================================
        # SEND TO RAG
        # ====================================================

        result = ask_question(
            final_query
        )


        # ====================================================
        # RETURN AGENT RESULT
        # ====================================================

        return {
            "answer": result.get(
                "answer",
                "No answer generated."
            ),

            "sources": result.get(
                "sources",
                []
            ),

            "agent": True,

            "task": task
        }


    except Exception as e:

        print(
            "AGENT ERROR:",
            type(e).__name__,
            str(e)
        )

        return {
            "answer": (
                f"AGENT ERROR: "
                f"{type(e).__name__}: {str(e)}"
            ),

            "sources": [],

            "agent": True,

            "task": "error"
        }


# ============================================================
# DIRECT RAG TEST
# ============================================================

if __name__ == "__main__":

    print(
        "========================================"
    )

    print(
        "Student Guide AI - RAG Test"
    )

    print(
        "========================================"
    )


    question = input(
        "\nEnter your question: "
    )


    print(
        "\nSearching documents..."
    )


    result = ask_question(
        question
    )


    print(
        "\nANSWER:"
    )

    print(
        result.get(
            "answer",
            "No answer generated."
        )
    )


    print(
        "\nSOURCES:"
    )


    for source in result.get(
        "sources",
        []
    ):

        print(
            source
        )


    print(
        "\n========================================"
    )