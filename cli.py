#!/usr/bin/env python3
"""rag-system CLI adapter.

A thin, uniform entry point so an agent (or the herdr roster) can drive this
RAG system without the MCP server being wired into a Claude config and without
the FastAPI app running. Nothing here reimplements retrieval, ranking, or
generation: each subcommand calls code that already exists.

    ask     -> mcp_server.py's already-built LangGraph agent (agent.invoke)
    status  -> query_local.build_pipeline() (bootstrap the local corpus, report counts)
    ingest  -> ingest_job_hunter_leads.py / ingest_vault_notes.py (spawned)

Run with the repo venv:
    venv313/Scripts/python.exe cli.py <command> [options]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def cmd_ask(args) -> int:
    # ponytail: import mcp_server rather than re-wiring loader/chunker/retriever/
    # reranker/agent here. Importing it bootstraps the corpus and builds the
    # agent exactly as the MCP tool does; we then call the same agent.invoke().
    import mcp_server as rag

    state = rag._agent.invoke(
        {"query": args.question, "intent": "", "retrieved": [], "answer": "", "sources": []}
    )
    if args.json:
        print(json.dumps(
            {
                "query": args.question,
                "intent": state.get("intent", ""),
                "answer": state.get("answer", ""),
                "sources": state.get("sources", []),
            },
            indent=2,
        ))
    else:
        print(state.get("answer", ""))
        print(f"\n[intent: {state.get('intent', '')} | sources: {', '.join(state.get('sources') or [])}]")
    return 0


def cmd_status(args) -> int:
    from config.settings import settings
    from query_local import build_pipeline

    _, _, pipeline_state = build_pipeline()
    if not isinstance(pipeline_state, dict):
        pipeline_state = {}

    raw_sources = pipeline_state.get("sources") or []
    if isinstance(raw_sources, str):
        raw_sources = [raw_sources]
    elif not isinstance(raw_sources, (list, tuple, set)):
        raw_sources = []
    sources = [source for source in raw_sources if isinstance(source, str)]

    info = {
        "corpus_path": str(settings.corpus_path),
        "deployment_env": settings.deployment_env,
        "public_deployment": settings.public_deployment,
        "api_port": settings.api_port,
        "anthropic_api_key_set": bool(settings.anthropic_api_key),
        "cohere_api_key_set": bool(settings.cohere_api_key),
        "ready": pipeline_state.get("ready", False),
        "documents": pipeline_state.get("documents", 0),
        "chunks": pipeline_state.get("chunks", 0),
        "sources": sources,
    }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        for k, v in info.items():
            if k == "sources":
                # collapse the per-chunk "file.json#N" entries to distinct files
                files = sorted({s.split("#", 1)[0] for s in v})
                print(f"{k:22} : {len(v)} chunks across {len(files)} files ({', '.join(files)})")
            else:
                print(f"{k:22} : {v}")
    return 0


def cmd_ingest(args) -> int:
    if args.target == "leads":
        cmd = [sys.executable, str(HERE / "ingest_job_hunter_leads.py")]
        if args.min_score is not None:
            cmd += ["--min-score", str(args.min_score)]
        if args.source is not None:
            cmd += ["--source", args.source]
    else:  # vault
        cmd = [sys.executable, str(HERE / "ingest_vault_notes.py")]
    return subprocess.run(cmd).returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-system", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("ask", help="ask the RAG agent (answer / rank leads / draft cover letter)")
    pa.add_argument("question", help="the question, ranking request, or drafting request")
    pa.add_argument("--json", action="store_true", help="emit answer + intent + sources as JSON")
    pa.set_defaults(func=cmd_ask)

    pst = sub.add_parser("status", help="bootstrap the local corpus and report index stats")
    pst.add_argument("--json", action="store_true", help="emit as JSON")
    pst.set_defaults(func=cmd_status)

    pin = sub.add_parser("ingest", help="run an ingest script to refresh the corpus")
    pin_sub = pin.add_subparsers(dest="target", required=True)
    pin_leads = pin_sub.add_parser("leads", help="ingest job-hunter's scored leads")
    pin_leads.add_argument("--min-score", type=int, default=None, help="minimum lead score (script default 70)")
    pin_leads.add_argument("--source", default=None, help="path to job-hunter's pipeline_log.jsonl")
    pin_sub.add_parser("vault", help="copy the curated Obsidian career notes into the corpus")
    pin.set_defaults(func=cmd_ingest)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
