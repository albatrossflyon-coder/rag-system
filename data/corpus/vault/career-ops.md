# career-ops
**Status:** 🟡 MERGED INTO job-hunter — needs first dry run
**Repo:** `C:\Repos\career-ops` (also at `C:\Repos\job-hunter\career-ops\`)
**Last updated:** 2026-05-15

---

## What It Does
Node.js ATS scanner. Hits Greenhouse/Ashby/Lever APIs directly for 25+ target companies — zero LLM cost. A-F scoring, tailored CV PDF generation, dedup tracking.

## Target Companies
Anthropic, OpenAI, ElevenLabs, Zapier, n8n, Vercel, Retool, Cohere, Mistral, Vapi, Deepgram + others. Remote only. No data annotation, no Alignerr.

## Run (from regular terminal — NOT inside Claude Code)
```bash
cd C:\Repos\job-hunter
npm install
node career-ops/scan.mjs --dry-run

# Or via Archon workflow:
archon workflow run run-career-ops
```

## Key Files
| File | Purpose |
|------|---------|
| `scan.mjs` | Main scanner |
| `portals.yml` | 25+ target companies with ATS endpoints |
| `cv.md` | Chris Brown CV (markdown source) |
| `generate-pdf.mjs` | Tailored CV PDF per application |
| `dedup-tracker.mjs` | Prevents re-applying to same job |

## Pending
- [ ] `npm install` + `node scan.mjs --dry-run` — has never been run since merge
- [ ] Wire output into job-hunter unified digest
