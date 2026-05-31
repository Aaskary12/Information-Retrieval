from src.parser.med_parser import parse_med_collection
from src.preprocessing.tokenizer import tokenize_batch
from src.preprocessing.stopword_filter import load_stopwords, remove_stopwords_batch
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent

MED_PATH = BASE_DIR / "data" / "MED.ALL"
STOPWORDS_PATH = BASE_DIR / "data" / "stopwords.txt"
OUTPUT_DIR = BASE_DIR / "outputs" / "phase1"

# ─── Helpers ──────────────────────────────────────────────────────────────────

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def write_parsed(documents: list[dict]):
    path = OUTPUT_DIR / "parsed_documents.txt"
    with open(path, "w", encoding="utf-8") as f:
        for doc in documents[:10]:
            f.write("---\n\n")
            f.write(f"Document ID: {doc['id']}\n\n")
            f.write(f"Title:\n{doc['title']}\n\n")
            f.write(f"Abstract:\n{doc['abstract']}\n\n")
    return path


def write_tokenized(documents: list[dict]):
    path = OUTPUT_DIR / "tokenized_documents.txt"
    with open(path, "w", encoding="utf-8") as f:
        for doc in documents[:10]:
            f.write("---\n\n")
            f.write(f"Document ID: {doc['id']}\n\n")
            f.write(f"Tokens:\n{' '.join(doc['tokens'])}\n\n")
    return path


def write_filtered(documents: list[dict]):
    path = OUTPUT_DIR / "filtered_documents.txt"
    with open(path, "w", encoding="utf-8") as f:
        for doc in documents[:10]:
            f.write("---\n\n")
            f.write(f"Document ID: {doc['id']}\n\n")
            f.write(f"Tokens:\n{' '.join(doc['tokens'])}\n\n")
    return path


def write_statistics(stats: dict):
    path = OUTPUT_DIR / "statistics.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("PHASE 1 STATISTICS\n")
        f.write("==================\n\n")
        f.write(f"Total Documents:\n{stats['total_documents']}\n\n")
        f.write(f"Stopwords Loaded:\n{stats['stopword_count']}\n\n")
        f.write(f"Unique Terms Before Stopword Removal: {stats['unique_before']}\n\n")
        f.write(f"Unique Terms After Stopword Removal: {stats['unique_after']}\n\n")
        f.write(f"Terms Removed: {stats['terms_removed']}\n\n")
        f.write(f"Reduction Percentage: {stats['reduction_pct']:.2f} %\n")
    return path


def compute_unique_terms(documents: list[dict]) -> set:
    terms = set()
    for doc in documents:
        terms.update(doc["tokens"])
    return terms


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def main():
    print("====================================")
    print("PHASE 1 - PREPROCESSING PIPELINE")
    print("====================================\n")

    # 1. Parse
    print("Loading MED Collection...")
    if not Path(MED_PATH).exists():
        print(f"ERROR: Input file not found: {MED_PATH}")
        return

    documents = parse_med_collection(str(MED_PATH))

    if not documents:
        print("ERROR: No documents were parsed. The collection appears to be empty.")
        return

    print(f"Documents Parsed: {len(documents)}\n")

    # 2. Tokenize
    print("Tokenizing Documents...")
    tokenized = tokenize_batch(documents)
    print("Tokenization Complete\n")

    # 3. Load stopwords
    print("Loading Stopwords...")
    if not Path(STOPWORDS_PATH).exists():
        print(f"ERROR: Stopwords file not found: {STOPWORDS_PATH}")
        return

    stopwords = load_stopwords(STOPWORDS_PATH)
    print(f"Stopwords Loaded: {len(stopwords)}\n")

    # 4. Remove stopwords
    print("Removing Stopwords...")
    filtered = remove_stopwords_batch(tokenized, stopwords)
    print("Stopword Removal Complete\n")

    print("Sample Tokens (Document 1):")
    print(filtered[0]["tokens"][:20])
    print()

    # 5. Compute statistics
    print("Generating Statistics...")

    unique_before = compute_unique_terms(tokenized)
    unique_after  = compute_unique_terms(filtered)
    terms_removed = len(unique_before) - len(unique_after)
    reduction_pct = (terms_removed / len(unique_before) * 100) if unique_before else 0.0

    stats = {
        "total_documents": len(documents),
        "stopword_count":  len(stopwords),
        "unique_before":   len(unique_before),
        "unique_after":    len(unique_after),
        "terms_removed":   terms_removed,
        "reduction_pct":   reduction_pct,
    }

    print("Statistics Complete\n")

    # 6. Write output files
    ensure_output_dir()

    p1 = write_parsed(documents)
    p2 = write_tokenized(tokenized)
    p3 = write_filtered(filtered)
    p4 = write_statistics(stats)

    print("Output Files Generated:\n")
    for p in [p1, p2, p3, p4]:
        print(f"  {p}")

    print("\nPHASE 1 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()