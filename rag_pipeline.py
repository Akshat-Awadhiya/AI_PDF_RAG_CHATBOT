"""
rag_pipeline.py
Retrieval-Augmented Generation (RAG) pipeline using Groq API + LangChain retriever.
"""

import os
from typing import Dict, Any, List
from groq import Groq
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document


QA_PROMPT_TEMPLATE = """
You are an expert document analyst.

Use ONLY the context below to answer the user's question.
If the answer is not found in the context say:
"I couldn't find information about that in the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""


class RAGPipeline:

    def __init__(
        self,
        retriever: BaseRetriever,
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.0
    ):
        self.retriever = retriever
        self.model = model_name
        self.temperature = temperature

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Please set it before running the app."
            )

        self.client = Groq(api_key=api_key)

    def _retrieve_documents(self, question: str) -> List[Document]:
        docs = self.retriever.invoke(question)
        return docs if docs else []

    def query(self, question: str) -> Dict[str, Any]:

        docs = self._retrieve_documents(question)

        if not docs:
            return {
                "answer": "I couldn't find relevant information in the uploaded document.",
                "sources": []
            }

        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = QA_PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=self.temperature
        )

        answer = response.choices[0].message.content.strip()

        return {
            "answer": answer,
            "sources": [doc.page_content for doc in docs]
        }