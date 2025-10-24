class OutputService:
    """Handles formatting and presenting answers for CLI output."""

    @staticmethod
    def format_answer(answer: str) -> str:
        return f"\n=== Answer ===\n{answer}\n"

    @staticmethod
    def format_error(error: str) -> str:
        return f"[ERROR]: {error}\n"
