"""Build chunks.json from the demo corpus using the project's own chunker.

Reads ONLY data/corpus-demo/. Fails with a clear error if any path escapes
the corpus-demo directory.
"""
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ingestion import SemanticChunker, CorpusLoader

DEMO_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus-demo"
OUT_CHUNKS = Path(__file__).resolve().parent.parent / "demo-worker" / "chunks.json"


def _check_path_safe(filepath: Path) -> None:
    """Ensure filepath is inside data/corpus-demo; exit if not."""
    try:
        filepath.resolve().relative_to(DEMO_CORPUS.resolve())
    except (AttributeError, ValueError):
        print(f"FAIL: {filepath} is outside {DEMO_CORPUS}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    loader = CorpusLoader(str(DEMO_CORPUS))
    docs = loader.load_all()

    for doc in docs:
        _check_path_safe(DEMO_CORPUS / doc["source"].split("#")[0])

    chunker = SemanticChunker(chunk_size=1024, overlap=100)
    chunks = chunker.chunk_documents(docs)

    out = []
    for c in chunks:
        source = c["source"].split("#")[0]
        _check_path_safe(DEMO_CORPUS / source)
        # The job ads carry HTML, and a cut can leave half a tag at either end.
        text = re.sub(r"<[^<>]*>", " ", c["content"])
        text = html.unescape(re.sub(r"^[^<>]{0,60}>|<[^<>]*$", " ", text))
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            out.append({"content": text, "source": source})

    OUT_CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CHUNKS, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print(f"Wrote {len(out)} chunks to {OUT_CHUNKS}")


if __name__ == "__main__":
    main()