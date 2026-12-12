"""CLI entrypoint for PRO-RAG."""

from pathlib import Path
from dotenv import load_dotenv

from rag_pipeline import AdvancedRAG
from retrieval.citations import format_citations

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "documents" / "sample.pdf"
DB_PATH = BASE_DIR / "chroma_db"


def main() -> None:
    rag = AdvancedRAG(
        pdf_path=PDF_PATH,
        db_path=DB_PATH,
        collection_name="advanced_rag",
        rebuild_index=False,  # Set True once when you want to rebuild the index.
    )

    print("\nPRO-RAG (Advanced RAG) is ready!")
    print("Enabled: Multi-Query, Step-Back, Query Decomposition, HyDE,")
    print("Hybrid Search, RRF, LLM Reranking, Contextual Compression,")
    print("Score Tracking, Metadata Filtering, Grounded Citations")

    while True:
        question = input("\nAsk something (type exit): ").strip()

        if question.lower() == "exit":
            print("RAG system stopped.")
            break

        if not question:
            continue

        try:
            result = rag.ask(question, debug=False)

            print("\n--- Query Expansion ---")
            for label, values in result["query_expansions"].items():
                print(f"\n{label}:")
                if isinstance(values, list):
                    for value in values:
                        print("-", value)
                else:
                    print("-", values)

            print("\n--- Retrieval Scores ---")
            print(result["debug_scores"])

            print("\n--- Retrieval Stats ---")
            for key, value in result["stats"].items():
                print(f"{key}: {value}")

            print("\n--- Final Answer ---")
            print(result["answer"])

            print("\n--- Sources ---")
            print(format_citations(result["sources"]))

        except Exception as exc:
            print(f"\nAn error occurred: {exc}")
            print("Check your API key, dependencies, PDF, and ChromaDB.")


if __name__ == "__main__":
    main()
