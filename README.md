# Code Intelligence Platform

This project implements a Python command-line interface (CLI) to answer questions about a local codebase using the OpenAI API. It processes a codebase directory and a user question to provide in-depth analysis about the codebase. This solution uses a Retrieval-Augmented Generation (RAG) pipeline to scan Python files, generate embeddings, retrieve relevant chunks, and query an LLM for answers.

## Instructions:

### Prerequisites:

- **Python**: 3.13 (recommended)
- **OpenAI API Key**: Provided or obtained from OpenAI

### Installation:

1. **Clone the Repository**:
   ```bash
   git clone <repository-url>
   cd code-query
   ```
2. **Create a Virtual Environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   The `requirements.txt` includes:
   - `openai>=1.0.0,<2.0.0`: For API calls to generate embeddings and chat completions
   - `python-dotenv==1.0.1`: For `.env` file parsing
   - `pydantic-settings==2.5.2`: For secure configuration loading
   - `click==8.1.7`: For polished CLI argument parsing
   - `tenacity==8.5.0`: For retry logic in `OpenAIClient`
   - `numpy>=1.26.0,<3.0.0`: For cosine similarity in `RetrievalService`
   - `tqdm>=4.66.0,<5.0.0`: For progress bars in `IndexService`
   - `pytest>=8.0.0,<9.0.0`: For unit testing
   - `pytest-mock>=3.12.0,<4.0.0`: For unit testing
4. **Create an `.env` File**:
   Replace `<YOUR_OPENAI_API_KEY>` with your OpenAI API key
   ```
   OPENAI_API_KEY=<YOUR_OPENAI_API_KEY>
   EMBEDDING_MODEL=text-embedding-3-small
   LLM_MODEL=gpt-4o-mini
   ```

### Running the CLI:

Run the CLI with a codebase directory and a question:

```bash
python main.py /path/to/codebase "How is this code structured?"
```

- **Arguments**:
  - `directory`: Path to the codebase directory (must exist and be a directory)
  - `question`: Question about the codebase
- **Example Output**:
  ```
  === Answer ===
  The code is structured into several service and repository modules, each handling different aspects of a code retrieval and analysis system. Here’s a breakdown ...
  ```

### Tests:

Unit tests are provided in the `tests/` directory to verify functionality:

1. Ensure `pytest` and `pytest-mock` are installed (included in `requirements.txt`).
2. Run tests:
   ```bash
   pytest tests/
   ```
