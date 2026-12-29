"""Card 2103: CitationCheck must keep the flagged list from verify_citations."""
import os
import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_import_stubs():
    """Stub optional runtime imports so api.main's real model can be loaded here."""
    os.environ["PUBLIC_DEPLOYMENT"] = "true"

    if "fastapi" not in sys.modules and importlib.util.find_spec("fastapi") is None:
        fastapi = types.ModuleType("fastapi")

        class FastAPI:
            def __init__(self, *args, **kwargs):
                pass

            def add_middleware(self, *args, **kwargs):
                pass

            def on_event(self, *args, **kwargs):
                return lambda fn: fn

            def post(self, *args, **kwargs):
                return lambda fn: fn

            def get(self, *args, **kwargs):
                return lambda fn: fn

        class HTTPException(Exception):
            def __init__(self, *args, **kwargs):
                pass

        fastapi.FastAPI = FastAPI
        fastapi.HTTPException = HTTPException
        sys.modules["fastapi"] = fastapi

        cors = types.ModuleType("fastapi.middleware.cors")
        cors.CORSMiddleware = type("CORSMiddleware", (), {})
        middleware = types.ModuleType("fastapi.middleware")
        middleware.cors = cors
        sys.modules["fastapi.middleware"] = middleware
        sys.modules["fastapi.middleware.cors"] = cors

    if "chromadb" not in sys.modules and importlib.util.find_spec("chromadb") is None:
        class CollectionStub:
            def upsert(self, *args, **kwargs):
                pass

            def query(self, *args, **kwargs):
                return {"ids": [[]], "documents": [[]], "metas": [[]], "embeddings": [[]]}

            def get(self, *args, **kwargs):
                return {"ids": [[]], "documents": [[]], "metas": [[]], "embeddings": [[]]}

        class ClientStub:
            def get_or_create_collection(self, *args, **kwargs):
                return CollectionStub()

        chromadb = types.ModuleType("chromadb")
        chromadb.PersistentClient = lambda *args, **kwargs: ClientStub()
        sys.modules["chromadb"] = chromadb

    if "fastembed" not in sys.modules and importlib.util.find_spec("fastembed") is None:
        class TextEmbedding:
            def __init__(self, *args, **kwargs):
                pass

            def embed(self, texts, batch_size=8):
                return [[0.1, 0.2, 0.3] for _ in texts]

        fastembed = types.ModuleType("fastembed")
        fastembed.TextEmbedding = TextEmbedding
        sys.modules["fastembed"] = fastembed


def _load_main():
    _install_import_stubs()
    from config import settings
    settings.settings.public_deployment = True
    from api import main
    return main


def _citation():
    return {
        "claim": "An invented claim.",
        "source": "invented.md",
        "exists": False,
        "supported": False,
        "similarity": 0.0,
        "stale": False,
        "heading": None,
        "page_number": None,
    }


def test_flagged_goes_in_and_comes_out():
    main = _load_main()
    bad = _citation()
    result = {
        "checked": 1,
        "supported": 0,
        "flagged": [bad],
        "citations": [dict(bad)],
    }
    dumped = main.CitationCheck(**result).model_dump()
    assert dumped["flagged"] == [bad]
    assert dumped["checked"] == 1
    assert dumped["supported"] == 0
    assert dumped["citations"] == [bad]


def test_dict_without_flagged_still_works():
    main = _load_main()
    dumped = main.CitationCheck(**{"checked": 0, "supported": 0, "citations": []}).model_dump()
    assert dumped["checked"] == 0
    assert dumped["supported"] == 0
    assert dumped["citations"] == []
    assert dumped["flagged"] == []
