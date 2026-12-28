"""Load corpus from various formats (markdown, PDF, JSON)."""

import json
from pathlib import Path
from typing import Any, Dict, List

class CorpusLoader:
    """Load documents from corpus directory."""
    
    def __init__(self, corpus_path: str = "data/corpus"):
        self.corpus_path = Path(corpus_path)
        
    def load_markdown(self) -> List[Dict[str, Any]]:
        """Load all .md files, including nested subfolders."""
        docs = []
        for md_file in self.corpus_path.rglob("*.md"):
            docs.append({
                "content": md_file.read_text(encoding="utf-8"),
                "source": str(md_file.relative_to(self.corpus_path)).replace("\\", "/"),
                "format": "markdown",
                "metadata": {"modified_at": md_file.stat().st_mtime}
            })
        return docs

    def load_json(self) -> List[Dict[str, Any]]:
        """Load all .json files (expects list of {text, metadata}), including nested subfolders."""
        docs = []
        for json_file in self.corpus_path.rglob("*.json"):
            file_modified_at = json_file.stat().st_mtime
            with open(json_file) as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, list):
                    for index, item in enumerate(data):
                        metadata = dict(item.get("metadata", {}))
                        metadata.setdefault("modified_at", file_modified_at)
                        docs.append({
                            "content": item.get("text", ""),
                            # Indexed per-item, not just the filename -- a JSON file holding many
                            # separate records (job postings, leads) needs per-record citations and
                            # per-record freshness, not one shared identifier for every record in
                            # the file. Real bug found via testing: two records sharing one source
                            # string made the staleness flag (per-source, not per-chunk) resolve to
                            # whichever record's modified_at happened to be newest across the file.
                            "source": f"{json_file.name}#{index}",
                            "format": "json",
                            "metadata": metadata
                        })
        return docs
    
    def load_all(self) -> List[Dict[str, Any]]:
        """Load all supported formats."""
        all_docs = []
        all_docs.extend(self.load_markdown())
        all_docs.extend(self.load_json())
        return all_docs
