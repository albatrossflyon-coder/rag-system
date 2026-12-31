"""Load corpus from various formats (markdown, PDF, JSON)."""

import json
import logging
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
            try:
                content = md_file.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                content = md_file.read_text(encoding="utf-8", errors="replace")
                logging.warning("%s", md_file.name)
            docs.append({
                "content": content,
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
            try:
                raw = json_file.read_text(encoding="utf-8-sig")
            except (UnicodeDecodeError, OSError):
                logging.warning("%s", json_file.name)
                continue
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                logging.warning("%s", json_file.name)
                continue
            if not isinstance(data, list):
                continue
            for index, item in enumerate(data):
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if not text:
                    continue
                metadata = item.get("metadata", {})
                if not isinstance(metadata, dict):
                    metadata = {}
                metadata = dict(metadata)
                metadata.setdefault("modified_at", file_modified_at)
                source = str(json_file.relative_to(self.corpus_path)).replace("\\", "/") + f"#{index}"
                docs.append({
                    "content": text,
                    "source": source,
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
