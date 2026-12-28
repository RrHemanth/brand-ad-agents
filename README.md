# BrandCast: Grounded Multimodal Agents for Website-to-TV Ad Generation

**A multi-agent LangGraph pipeline that uses multimodal models to turn any brand's website into a finished 15-second TV ad, grounded in facts from the brand's own site.**

Give it a brand URL and an optional brief (like "holiday sale"). It crawls the site, extracts the products and offers, builds a knowledge graph, and retrieves the facts that matter for the brief. Then a Copywriter agent and a Critic agent go back and forth on the script until every claim is supported. The final ad comes with real product images, a voiceover, music and an end card, in under 3 minutes for about 3¢.

<p align="center">
  <img src="docs/ad_krispykreme.gif" width="560" alt="Krispy Kreme ad generated from krispykreme.com">
</p>

## Problem

Small and mid-size brands want to run ads on connected TV, but even a short spot needs a copywriter, an editor and a few rounds of review. Most of that work is repetitive: read the brand's site, find what it's promoting right now, pick on-brand images, write a tight script, time it to 15 seconds.

LLMs can write ad copy, but out of the box they make things up. When I asked a model to describe brands from memory, **42% of the products it listed didn't exist on the brand's site**. An ad that advertises a product the brand doesn't sell, or a sale that isn't running, is worse than no ad at all.

So the goal of this project was to automate the whole process while making sure **every claim in the ad comes from the brand's own website**.

## Why it matters

- **Cost and speed.** One ad goes from a URL to an MP4 in under 3 minutes for a few cents, instead of days of agency time.
- **Brand safety.** Ads are grounded in retrieved facts and checked by a reviewer agent before rendering, so false claims drop from 13% to 1%.
- **Measured, not eyeballed.** Every stage (extraction, retrieval, image selection, scripts) has its own labeled eval set and metric, and a quality gate runs in CI.

## Demo

| Krispy Kreme (no brief) | Starbucks (with brief) | LEGO (run inside Docker) |
|---|---|---|
| <img src="docs/ad_krispykreme.gif" width="260"> | <img src="docs/ad_starbucks_brief.gif" width="260"> | <img src="docs/ad_lego.gif" width="260"> |

## Architecture

The pipeline is a LangGraph state graph. Each node is either an LLM agent or a plain tool step, and state is checkpointed to SQLite so a run can pause and resume.

```mermaid
flowchart LR
    A[Brand URL + brief] --> B[Crawl<br/>Playwright]
    B --> C[Extract<br/>BrandProfile]
    C --> D[Knowledge<br/>graph + image funnel]
    D --> E[Context<br/>hybrid retrieval]
    E --> F[Copywriter]
    F --> G[Critic]
    G -- revise, max 2 --> F
    G --> H[Voiceover<br/>Piper TTS]
    H -- too long --> H
    H --> I[Approve<br/>human-in-the-loop]
    I --> J[Render<br/>Pillow + ffmpeg]
    J --> K[15s MP4]
```

| Stage | What it does |
|---|---|
| **Crawl** | Playwright loads the homepage and a few linked pages, respects robots.txt, dismisses cookie banners, scrolls to load lazy content, extracts visible text and downloads images. |
| **Extract** | Claude Haiku reads the page text and a screenshot and returns a `BrandProfile` (products, offers, slogan, tone, colors) through tool-use structured outputs, validated with Pydantic. Slogans pass a grounding guard that checks them against the page text. |
| **Knowledge** | Builds a knowledge graph (brand → product → passage / image) in NetworkX, also loadable into Neo4j. Images go through a funnel: dHash dedupe → CLIP zero-shot → Claude vision only for the uncertain ones. |
| **Context** | Hybrid search (BM25 + bge-small embeddings, merged with reciprocal rank fusion) pulls the passages most relevant to the brief. |
| **Copywriter ⇄ Critic** | The Copywriter writes a script (≤30 spoken words, ≤8 words on screen per scene) using only the retrieved facts. The Critic checks for unsupported claims and missed brief items and sends it back with notes, at most twice. |
| **Voiceover** | Piper TTS with a pronunciation lexicon. If the audio runs long, it speeds up slightly (up to 1.25×) or asks for a shorter script. Whisper transcribes the result to check the voice said the right words. |
| **Approve** | A LangGraph `interrupt` so a person can review the script before render. |
| **Render** | Picks one of 6 templates by matching the brand's tone words, animates text over images, adds a music bed that ducks under the voice, and encodes the MP4. |

<p align="center">
  <img src="docs/neo4j_graph.png" width="640" alt="Starbucks knowledge graph in Neo4j">
  <br><em>Starbucks in Neo4j: products, the passages that mention them, and the images that show them.</em>
</p>

The full graph for 15 brands has 2,827 nodes and 3,234 relationships.

## Results

All evals run on a frozen crawl of 15 brands (Nike, Apple, Crocs, IKEA, LEGO, Red Bull, Coca-Cola, Dyson, Starbucks, Domino's, Chick-fil-A, Chipotle, Panera, Krispy Kreme, Wendy's) with hand-reviewed labels.

**Script quality** (LLM judge, 15 brands × with and without brief)

| System | Unsupported claims ↓ | Fully faithful ads ↑ | Brief coverage ↑ |
|---|---|---|---|
| Baseline (no retrieval) | 13% | 43% | 27% |
| Grounded (retrieval) | 3% | 87% | 71% |
| **Grounded + Copywriter–Critic loop** | **1%** | **93%** | **84%** |

I checked the judge against a second model judge on a separate labeling task and got 97% agreement (Cohen's κ = 0.89).

**Brand extraction**

| Input to the model | Product recall | Invented products |
|---|---|---|
| Model memory only | 0.29 | 42% |
| Page text | 0.62 | 0% |
| **Page text + screenshot** | **0.82** | **0%** |

Slogan accuracy is 0.93 with the grounding guard.

**Retrieval:** hybrid search reaches recall@3 of **0.78**, against 0.69 for BM25 alone.

**Image selection:** Claude vision gets 77% category accuracy against CLIP's 67%, and raises usable-image recall from 83% to 93%. Because CLIP handles the confident cases, only **21% of images (342 of 1,632)** are sent to the vision model.

**Cost and latency**

| Run | Time | Cost |
|---|---|---|
| New brand, cold start (crawl + everything) | 171 s | $0.030 |
| Cached brand through the API | 37 s | $0.035 |

Per-node cost and latency are traced on every run and saved to `results/traces/`.

## Design choices and tradeoffs

**LangGraph over a plain script.** The pipeline has two loops (Critic revisions, voiceover length) and a human approval step. A state graph with checkpoints makes those explicit and lets a run stop at approval and resume later, which a linear script can't do cleanly.

**Grounding over prompting.** Telling the model "don't make things up" barely moved the numbers. What worked was giving it only retrieved passages and having a second agent check each claim against them. The tradeoff is an extra model call or two per ad.

**Hybrid retrieval.** BM25 is good at exact product names ("Cranberry Bliss Bar") and embeddings are good at loose brief wording ("something festive"). RRF combines them without tuning weights. I also tried adding graph neighbors to the results, but it didn't help enough to keep, so the graph is used for structured lookups (products, their images) instead.

**Image funnel: cheap first, expensive only when needed.** Sending all 1,632 images to a vision model would work but costs about 5× more. CLIP sorts the easy ones for free and the vision model only sees the uncertain fifth.

**Writer picks the images, MMR only removes duplicates.** I tested MMR for picking diverse images, but the writer's own picks fit the script better (39 wins vs 17). So MMR is only used to drop near-duplicates.

**Templates instead of generative video.** Text and motion over the brand's real photos always shows the real product, renders in seconds and never warps a logo. The cost is less visual variety than a video model.

**Code owns the timing, not the LLM.** The model writes words and the code decides seconds: the end card is 2 s, scenes split the rest, and the voice is fitted to the slot. LLMs are bad at counting time, and the ad has to be exactly 15 s.

**Local TTS.** Piper runs offline and costs nothing, which keeps the per-ad cost at cents. It sounds less natural than paid voices, so I added a pronunciation lexicon and a Whisper check.

**Frozen snapshot.** Brand sites change daily. All evals run on one saved crawl so numbers are comparable across experiments.

## Challenges

- **Sites fight crawlers.** Cookie walls, lazy-loaded images and bot pages. I added banner dismissal, scrolling and blocked-page detection, and skip any site whose robots.txt disallows it.
- **Hallucinated products and slogans.** Extracting from memory invented 42% of products. Switching to page text plus a screenshot brought that to 0%, and a grounding guard catches slogans that aren't on the page.
- **The Critic made scripts worse at first.** On Domino's it kept adding "missing" details until the script was too long to speak in 15 s. Fixed with hard word limits in its notes and a max of two revisions.
- **Truncated outputs.** Long structured outputs sometimes hit `max_tokens` and came back as broken JSON. Now the code checks `stop_reason`, raises clear limits, and retries with the validation error sent back as a `tool_result`.
- **Brand names mispronounced.** "IKEA", "Chipotle" and "Asiago" came out wrong. A small YAML lexicon maps them to phonetic spellings, and Whisper word error rate flags anything still off.
- **The voice said the CTA twice.** When the script's last line was already the call to action, the spoken CTA repeated it. The fix skips the CTA when word overlap with the last line is above 0.5.
- **Docker.** Fonts, `libatomic` for Piper and model downloads all had to be baked into the image so the container runs offline. On Linux it falls back to DejaVu Sans instead of the macOS template fonts.

## Run it

**Docker (API)**

```bash
docker build -t brand-ad-agents .
docker run -p 8000:8000 --env-file .env brand-ad-agents
```

```bash
curl -X POST localhost:8000/ads -H "Content-Type: application/json" \
     -d '{"url": "https://www.lego.com", "brief": "holiday sale"}'
# -> {"job_id": "..."}
curl localhost:8000/ads/<job_id>              # status
curl -o ad.mp4 localhost:8000/ads/<job_id>/video
```

| Endpoint | |
|---|---|
| `POST /ads` | Start a job, returns `202` with a `job_id` |
| `GET /ads/{id}` | Job status and script |
| `GET /ads/{id}/video` | The finished MP4 |

**Local (CLI)**

```bash
uv sync
cp .env.example .env   # add ANTHROPIC_API_KEY
uv run playwright install chromium
uv run python scripts/make_ad.py https://www.starbucks.com --brief "holiday drinks"
```

**MCP server**

The brand knowledge is also exposed as an MCP server with 5 tools (`list_brands`, `get_brand_profile`, `search_passages`, `find_images`, `get_product`), so any MCP client like Claude Desktop can query it directly:

```json
{
  "mcpServers": {
    "brand-knowledge": {
      "command": "uv",
      "args": ["--directory", "/path/to/brand-ad-agents", "run", "python", "-m", "brandads.mcp_server"]
    }
  }
}
```

**Tests and evals**

```bash
uv run pytest              # 28 tests
uv run python scripts/quality_gate.py
```

CI runs ruff, pytest and the quality gate on every push.

## Tech stack

LangGraph · Claude API (Haiku, Sonnet) · Playwright · Pydantic · BM25 + bge-small embeddings · CLIP · NetworkX · Neo4j · Piper TTS · faster-whisper · Pillow · ffmpeg · FastAPI · MCP · Docker · GitHub Actions · uv

## Project structure

```
src/brandads/
  crawl.py, snapshot.py        crawling and the frozen snapshot
  extract.py, schemas.py       BrandProfile extraction
  grounding.py                 checks text against the crawled pages
  graph.py, retrieval.py       knowledge graph and hybrid search
  images.py, clip_sort.py,
  vlm.py                       image funnel
  script.py, agent_graph.py    Copywriter and Critic
  claim_judge.py, judge.py     LLM judges for evals
  templates.py, timing.py      template matching and 15 s timing
  voice.py, audio.py, asr.py   TTS, voiceover and Whisper check
  music.py, render.py          audio mix and video render
  pipeline.py                  the full LangGraph pipeline
  api.py                       FastAPI job API
  mcp_server.py                MCP server
  tracing.py                   per-node cost and latency
scripts/                       crawling, labeling, evals, demos
evals/labels/                  hand-reviewed labels
tests/                         unit tests
```
