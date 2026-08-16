# job-hunter

**Status:** Active — 44 sources, deployed to GitHub Actions in review-only mode. 2026-08-10: `ANTHROPIC_API_KEY` ran out of credits (broke the live cron) — scoring/cover-letter calls moved to NVIDIA's free NIM API, live-verified, not yet pushed. 2026-08-09: two more real dedup gaps fixed, tested, and pushed to origin/master (commit `2649c29`) — window too short + URL-only identity. 2026-08-05's dedup-window + title-mismatch fixes also committed and pushed.
**Repo:** `C:\Repos\job-hunter`
**Last updated:** 2026-08-10
**2026-08-10:** `ANTHROPIC_API_KEY` ran out of credits 2026-08-09, breaking the live GitHub Actions cron. Routed `score_lead()`/`tailor_cover_letter()` in `pipeline.py` onto NVIDIA's own free NIM API (`nvidia/nemotron-3-ultra-550b-a55b`, `openai` SDK) — deliberately a separate key/account (`NVIDIA_API_KEY`) from nanobot's OpenRouter setup (which also uses a nemotron model, but through OpenRouter's shared ~50 req/day account quota) so the two don't compete. Real bug found live: this reasoning model's "thinking" tokens were exhausting the 350-token budget before any JSON came out (empty response) — fixed with `enable_thinking: False`. Re-verified live after the fix: real score (95), correct schema. All 33 tests pass. `NVIDIA_API_KEY` set as a GitHub Actions secret. Not yet pushed. job-hunter's cron runs independently of any Claude Code session (own GitHub Actions schedule) — Chris wants nanobot to eventually take over as its scheduler/runner too, per the consolidation vision in `nanobot.md`, not started. Full detail in BUILDLOG.md.
**2026-08-09:** Chris reported the same jobs still resurfacing over 4-5 days despite the 2026-08-05 72h fix. Verified directly against `pipeline.py` (not speculated): (1) 72h window was shorter than the observed 4-5 day repeat interval — bumped default to 336h (14 days). (2) Cross-run dedup only matched exact URL, missing the same posting mirrored under a different URL across sources — a gap already logged 2026-07-27 but never closed; fixed by reusing `_dedupe()`'s existing fuzzy title/company normalization for cross-run matching too. All 33 tests pass (7 in the updated `test_digest_dedup.py`, including 2 new ones). Committed and pushed 2026-08-09 (`2649c29`), confirmed local HEAD matches origin/master. Full detail in BUILDLOG.md.
**2026-08-05 (not yet committed):** Fixed two real bugs Chris directly complained about, found by comparing against a different open-source job-search framework (`MadsLorentzen/ai-job-search`, ~30K stars). (1) The cross-run digest dedup window: `DIGEST_DEDUP_HOURS=20` correctly covered the same-day 7am->2pm gap (7h) but not the day-to-day gap at the same slot (24h > 20h), so a still-listed lead legitimately resurfaced every single day -- matches his exact complaint of "same resumes over the last two or 3 days." Bumped default to 72h; still expires eventually by design (doesn't hide a lead forever), just actually covers the multi-day case now. New test locks in the exact bug (24h-old entry survives 20h, correctly suppressed by 72h). (2) Added a `title_seniority_mismatch`/`title_note` flag to `score_lead`'s output -- same additive, non-blocking pattern already used for `remote_contradiction` -- for postings whose Title implies broader/more senior scope than the resume persona routed to (matches his "front-end posting labeled senior full-stack" complaint). Flags, doesn't reject, per his explicit "let borderline stuff through, just tell me" instruction. Investigated whether experience-years needed the same graduated-scoring treatment `ai-job-search` uses -- turned out `score_lead`'s prompt already handles this well (3-5 years != auto-reject, only 7+/senior-only is a real mismatch), no change needed. Also discovered `career-ops/` -- a whole separate, fairly mature job-search framework (interview-prep, Go TUI dashboard, follow-up cadence) vendored into this repo but never wired into the active pipeline -- explicitly staged for a dedicated future session rather than rushed in. Full detail in BUILDLOG.md.
**2026-08-05 (career-ops plan, research only, not built):** Read career-ops's actual architecture before planning anything — it's a self-contained skill-driven tool (own `.claude/skills`, `modes/*.md`) with its own data model, not a Python library job-hunter can import. Found the one real integration point: the Go dashboard (`career-ops/dashboard/internal/data/career.go`) and the follow-up-cadence tracker (`followup-cadence.mjs`) both read the exact same file, `data/applications.md` (pipe-delimited markdown table, 5-point score scale, some Spanish field names) — one bridge script from job-hunter's `pipeline_log.jsonl`/`applications_sent.log` lights up both features at once, not two separate integrations. `career-ops/DATA_CONTRACT.md` defines a user-layer/system-layer split — the Go dashboard and all `modes/*.md` are system-layer, meant to be safely overwritten by future upstream updates, so integration code must live outside those files. `job_search_tracker.csv` referenced in older docs doesn't currently exist in the repo — don't assume it's live without rechecking. Full execution-order plan in BUILDLOG.md's Pending section, ready to pick up cold. **Correction found via archon** (checked the same session): career-ops's scanning is already invocable, not something to build — `archon workflow list` shows real pre-registered `run-career-ops` (career-ops's own ATS scanner, 25+ target companies, direct-apply), `run-pipeline` (job-hunter's own), and `run-all` (both in sequence, already exists). The actual gap is unchanged by this: `run-all` runs both scanners but their results still land in two disconnected places (job-hunter's JSONL/digest vs. career-ops's own applications.md/dashboard) — the bridge-script plan is still the right next step, just not "how do we even run this."
**2026-08-02 (not yet committed):** Real production hang in `fetch_ats_scrapers` root-caused and fixed — not a stalled connection as first diagnosed, but a missing parquet engine silently falling back to multi-GB CSV downloads (greenhouse alone is 1.1GB) that no timeout value could have finished in time; `pyarrow` + `prefer_parquet=True` cuts every platform 5-9x, verified live at 22.5s/336 leads vs. previous multi-minute hangs. Also fixed a NaN-location crash (`_is_remote_location` assumed `location` was always a string; pandas `NaN` is a `float`, and `nan or "Remote"` evaluates to `nan`) that crashed the whole pipeline the first time ats-scrapers returned real rows. Added `posted_date`/`workplace_type` fields to `make_lead()` — neither existed before, for any source, so staleness/hybrid-detection was structurally impossible; threaded real extraction into Ashby/Greenhouse/Lever/ats-scrapers. New `REMOTE_MODE` toggle (flexible/remote_only, deliberately no city allowlist — Chris's explicit call after 3 different AIs each proposed one). New pre-LLM hard-disqualify filter (clearance/visa-sponsorship/agency-spam — skips the API call entirely, real cost savings) and cross-run dedup (`pipeline_log.jsonl`-backed, verified against real data: found exactly 93 URLs, matching the real digest count). Removed a hardcoded, inaccurate `"remote-only, no relocation"` constraint that was silently fed into every scoring call — Chris is actually open to NYC/SF relocation for a strong offer. Real bug found live in production: Anthropic API credits ran out mid-scoring during a live full-pipeline run (failed at lead 286/457), silently zeroing every subsequent lead's score instead of a real evaluation — key was also accidentally shown in the session transcript and rotated. Full detail in BUILDLOG.md.
**2026-07-31 (committed + pushed):** Third occurrence of the "remote" mislabeling bug class (Poland leak → AgentPhone hardcode → now a Turkey residency requirement) — root cause: the location filter never checked body text, because body text was never captured for ~40 of 44 sources. Fixed: `score_lead()` now extracts `residency_required`/`work_authorization_required`/`remote_contradiction` from body text where available, gated deterministically (same pattern as the salary-ceiling penalty); verified live catching 9 different countries' residency requirements across a real 219-lead run. Body text now captured for RemoteOK/Remotive/Greenhouse/Lever (found and fixed a real Greenhouse HTML-double-escaping bug along the way). **Ashby found broken in production** (401 Unauthorized) while verifying an AI-proposed claim — **fixed**: a different, correct public endpoint found and verified live (real leads + full description text now flowing for 3 of 4 tracked companies); also fixed a second bug the switch surfaced where the location filter was dropping genuinely-remote Ashby leads whose location field showed an office city instead of "Remote". `mistral`'s tracked slug still needs updating (stale, same issue class as the already-known Cohere slug). Fixed a real regression from this session's own prompt change (missing body text was making the LLM withhold scores). Closed the known company-name-dedup gap (see 2026-07-28 discover_companies entry re: stale Cohere slug — different bug, same normalization gap). New: source-health summary table (contextvars-based per-task attribution, not fragile text parsing) + `career-ops/source_manifest.md` + remote-ratio anomaly monitor + 17-test regression suite (`tests/`, `pytest` newly added) + CI workflow. Also fixed the existing job-hunter.yml's commit step, which would have silently dropped the new snapshot files on every ephemeral GitHub Actions run. Full detail in BUILDLOG.md.
**2026-07-31 (part 2, committed + pushed):** Investigated a Grok suggestion to add Jobicy/Himalayas/Arbeitnow as new sources — all three already existed and were already registered. Live-testing them anyway (to verify before recommending) surfaced two real, pre-existing production bugs: `fetch_jobicy` crashed every single call (`jobType` field is a list, code called `.lower()` on it directly); `fetch_himalayas` silently returned 0 leads on every run (wrong search endpoint — `search=` param is ignored on `/jobs/api`, real endpoint is `/jobs/api/search?q=`; wrong freshness field — checked `createdAt`/`updatedAt` which don't exist, real field is `pubDate` as a Unix epoch; wrong company field — read a `company{}` dict that doesn't exist, real field is flat `companyName`). Verified live after fixes: jobicy 0→6 leads, himalayas 0→17 leads with correct company names. Also added `description=` passthrough to arbeitnow/jobicy/himalayas (matching remoteok/remotive/ats-portals) so the geo-eligibility gate can see residency/work-auth text in these sources too; Arbeitnow needed the same `html.unescape()` fix as Greenhouse. Also security-cleared 4 international-source candidate repos (`noble-ronin/ats-job-apis`, `Feashliaa/job-board-aggregator`, `kalil0321/ats-scrapers`, `ever-jobs/ever-jobs`) via vuln-hunter — all clean (only low-risk defusedxml/false-positive-secret findings); `ever-jobs`'s skills folders checked by hand for prompt injection, clean. Real next-add: 6 more ATS patterns (SmartRecruiters/Recruitee/Breezy/BambooHR/Personio/Workday) and possibly the `ats-scrapers` pip package (4.2M-job hosted dataset) as a supplement. 19/19 tests passing.
**2026-07-28:** added `career-ops/hiring_velocity.py` — snapshots open-role counts per tracked company, diffs against last-seen ("Company: 42 -> 47"). Same idea as fikaventures/jobscout, scoped down (no Slack, no department breakdown).
**2026-07-28:** investigated python-jobspy for a real Indeed fix (their own docs: "best scraper, no rate limiting," uses Indeed's real GraphQL API) — ruled out for now, PyPI's published wheel hard-pins numpy==1.26.3 which conflicts with the existing scipy/crawl4ai stack (numpy>=2.0.0). Broke and restored the venv during testing. Real fix (isolated venv + subprocess bridge) exists but wasn't built — added complexity for one source, needs a decision first.
**2026-07-28:** major bug fixed — `scrape_work_at_a_startup()` was hardcoding every lead's location to "Remote" regardless of the real value, completely bypassing the remote filter for that whole source. Found because Chris clicked into AgentPhone (scored 92) and got asked to relocate. Fixed with real location parsing, verified live: only 1 of 20 leads from this source was genuinely remote — the rest (AgentPhone, CharacterQuilt, Ardent, KelAI) were all onsite roles silently passing as remote this whole session.
**2026-07-28:** connector framework Phase 1 shipped — `scrape_all_sources()`'s hardcoded 60-line gather() call replaced with `build_source_registry()`, a plain appendable list. Deliberately skipped the full BaseConnector ABC both ChatGPT and Gemini proposed (job-hunter already normalizes via make_lead(), no need for a class hierarchy). Phase 2 (external YAML registry) and Phase 3 (hiring-intent signals) not started — testing Phase 1 in production first.
**2026-07-28:** added `career-ops/discover_companies.py` — give it company names, it auto-detects Greenhouse/Ashby/Lever and generates the portals.yml entry (reuses real scraper.py fetchers, not guessed URLs). Also found Cohere's existing portals.yml entry is stale (Lever slug 404s now) — needs a fix separately.
**2026-07-28:** added a $150K salary-ceiling scoring penalty (Chris-set) — roles posted above that read as senior/staff mismatches now lose 25 points instead of just getting a mention in passing, so they stop crowding out real fits at the top of the digest.
**2026-07-28:** fixed the "suggested ask" salary logic — it always showed a flat $90K regardless of the posted range (e.g. showed "$90,000" for a $250K-$350K posting, contradicting its own "stay in their range" advice). Now clamps into the real posted range. Also fixed a separate bug where the salary floor accidentally read the lead-scoring threshold env var instead of a real dollar value.

---

## What It Does

Python async pipeline: scrapes 44 job sources → scores leads with Claude Haiku (persona-specific scoring profile) → picks the right resume for the role → auto-sends resume + cover letter to employers (score ≥ `AUTO_SEND_THRESHOLD`) → emails digest → queues platform-locked jobs for manual apply.

Business model: personal job search + placement service ($500 success fee when client gets hired).

---

## Deployment

**GitHub Actions** (`.github/workflows/job-hunter.yml`, repo `albatrossflyon-coder/job-hunter`) — not Fly.io (real ongoing cost was the dealbreaker; GitHub Actions is free within the existing private-repo minutes allowance).

- Cron: 7am + 2pm Central, plus manual `workflow_dispatch`
- Currently **review-only**: `AUTO_SEND_THRESHOLD=999` — nothing auto-sends regardless of score, digest email only
- Secrets (`ANTHROPIC_API_KEY`, `GMAIL_APP_PASSWORD`) set via `gh secret set`
- Job needs `permissions: contents: write` — the default `GITHUB_TOKEN` is read-only, found live via a 403 on the first test run
- Live-tested twice (2026-07-27): pipeline runs clean end-to-end in the hosted environment (fresh Playwright install, real SMTP send confirmed)

---

## Sources (44 total)

**Full-time — free APIs/RSS (no key):**
RemoteOK, Remotive, WeWorkRemotely, WorkingNomads, YC Jobs, Work at a Startup, Arc.dev, Anthropic Careers, HN Who's Hiring, The Muse, Arbeitnow, Jobicy, Himalayas, Wellfound, Remote.co, Jobspresso, NoDesk, Findwork.dev, Torre.ai, Dynamite Jobs, JustRemote, Built In, ReactJobs.io, JavaScript.jobs, Remote Rocketship

**Full-time — API keys registered:**
- Jooble (`JOOBLE_API_KEY`) — 300+ boards aggregated in one call
- Adzuna (`ADZUNA_APP_ID` + `ADZUNA_APP_KEY`) — 50M listings, salary data
- USAJOBS (`USAJOBS_API_KEY`) — federal remote, auto-skips clearance roles

**Full-time — ATS direct (per-company public APIs):**
Greenhouse / Ashby / Lever / Workday / BambooHR (60+ tracked companies, `portals.yml`; Workday + BambooHR both added 2026-07-28, no auth needed, both verified live against real tenants) · SmartRecruiters (18 enterprise companies) · Workable · Recruitee · Personio

**Full-time — MCP-based:**
ZipRecruiter (`api.ziprecruiter.com/mcp`, official server, no public REST API exists) — added 2026-07-27, 8-query rate limit confirmed safe 2026-07-28 (clean run after a real 12hr+ cooldown, zero errors)

**Platform-locked (manual apply queue):**
LinkedIn (via smart-job-cli — confirmed actively blocked, login wall), Indeed (RSS confirmed dead, 403), Upwork, ZipRecruiter, Freelancer, Guru, PeoplePerHour, Contra, Work at a Startup

**Freelance:**
Upwork RSS, Contra, WWR Contract, Freelancer.com RSS, Guru.com RSS, PeoplePerHour, Hubstaff Talent, Lemon.io

**Confirmed dead ends (don't re-investigate without a genuinely new angle):**
LinkedIn (login wall), ZipRecruiter's old REST API + RSS (Cloudflare-blocked, dev portal doesn't resolve), Hiring Cafe (client-rendered, no discoverable API/CLI/MCP), Teamtailor (public API needs a per-company key we don't have), Dice (no confirmed public no-auth API)

**Known real gap:** none left from the original 3 — Workday shipped 2026-07-28

---

## Resumes (5) — persona system

`RESUME_FILTER` env var picks the active persona; each has its own resume, scoring profile (`CANDIDATE_PROFILES` dict in `pipeline.py`), and cover-letter tone.

| File | Target |
|------|--------|
| `resume-ai-engineer.pdf` | Full-time AI automation — current (fixed 2026-07-27, verified live 2026-07-28) |
| `resume-mcp-platform.pdf` | MCP/platform infra — current (fixed 2026-07-27, verified live 2026-07-28) |
| `resume-claude-code-specialist.pdf` | Anthropic/Claude Code — current |
| `resume-freelance-automation.pdf` | Freelance contract — current |
| `resume-frontend-developer.pdf` | Frontend/React — **new 2026-07-27**, current |

Don't lower `AUTO_SEND_THRESHOLD` below 999 for the ai-engineer/mcp-platform personas until those two resumes are updated.

---

## Key Files

| File | Purpose |
|------|---------|
| `pipeline.py` | Main orchestrator, scoring, resume routing |
| `scraper.py` | All 44 sources |
| `email_enricher.py` | Find employer email from domain |
| `smtp_sender.py` | Gmail App Password sender |
| `generate_resumes.py` | Regenerate PDFs via reportlab |
| `client_runner.py` | Multi-tenant runner |
| `career-ops/portals.yml` | Tracked companies for ATS-direct sources |
| `.github/workflows/job-hunter.yml` | GitHub Actions deploy |
| `.env` | All API keys (local only, mirrored to GH secrets) |

---

## Environment (.env)

```
ANTHROPIC_API_KEY
GMAIL_APP_PASSWORD
SCORE_THRESHOLD=70
AUTO_SEND_THRESHOLD=999   # review-only until trusted
JOOBLE_API_KEY
ADZUNA_APP_ID
ADZUNA_APP_KEY
USAJOBS_API_KEY
RESUME_FILTER              # optional: restrict to one persona
GENERATE_COVER_LETTERS=false  # 2026-08-02: off by default, real API cost per above-threshold lead
REMOTE_MODE=flexible          # 2026-08-02: "remote_only" hard-drops hybrid/on-site, no city allowlist
DIGEST_TOP_N=100              # 2026-08-02: was hardcoded to 15
DIGEST_DEDUP_HOURS=20         # 2026-08-02: cross-run dedup window
```

---

## Run

```powershell
cd C:\Repos\job-hunter
.\venv\Scripts\python.exe pipeline.py --dry-run   # no emails, no sends
.\venv\Scripts\python.exe pipeline.py              # live (still review-only at AUTO_SEND_THRESHOLD=999)
```

Or trigger the deployed workflow manually: `gh workflow run job-hunter.yml` (repo `albatrossflyon-coder/job-hunter`).

---

## Known Issues

1. **Content-dedup gap** — the same job can appear twice under different URLs when mirrored across boards (e.g. Jooble + JobCopilot). Cosmetic, low priority, not fixed.
2. **Google Cloud AI Skills Badges count mismatch** — `pipeline.py`'s `CANDIDATE_PROFILE` scoring text says "15x," the actual resume lists 12. Found 2026-07-28, needs Chris to confirm the real current count and fix whichever side is wrong. Same open question for a possible new Anthropic Academy cert not yet reflected anywhere.
3. **Anthropic careers scraper bug (fixed 2026-07-28)** — was skipping the shared `_passes_filter()` check every other source uses, so a generic "Explore open roles" nav link (not a real posting) scored as a top match. Fixed, committed (`c17ef32`), pushed — not yet confirmed clean on a live cron run that started after the push.

## Pending

*(Resume update task RESOLVED 2026-07-27, verified 2026-07-28 — both PDFs already contain all 3 previously-missing projects and the skills additions. `RESUME_UPDATE_NOTES.md` renamed to `.RESOLVED` in the repo, kept as a record.)*

*(`C:\Repos\job-hunter-deploy\` abandoned-Fly.io folder deleted 2026-07-28 — verified zero unique content first.)*
- [ ] Clean up `C:\Repos\job-hunter-deploy\` (abandoned Fly.io folder)
- [ ] Find 2-3 free placement clients
