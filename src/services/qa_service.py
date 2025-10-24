from src.clients.openai_service import OpenAIService


class QAService:
    """Generates answers using retrieved code chunks and the LLM."""

    def __init__(self, openai_client: OpenAIService):
        self.openai_client = openai_client

    def answer(self, question: str, chunks: list[dict]) -> str:
        """Generate an answer to a question using code chunks as context."""
        try:
            context = "\n\n".join(
                [f"File: {chunk['file']}\n{chunk['content']}" for chunk in chunks]
            )

            system_prompt = (
                "You are a code analyst. Provide concise, accurate answers about the codebase "
                "using the provided code chunks as context. Focus on technical details."
            )
            user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

            return self.openai_client.chat(system_prompt, user_prompt)
        except Exception as e:
            raise Exception(f"Error: Answer: Failed: {e}")
