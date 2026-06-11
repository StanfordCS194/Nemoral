# Nemoral Final Documentation Packet

Stanford CS194 · Spring 2026 · Team 26

This page is the final documentation index for the quarter. It is designed to be the one reviewable source that connects the final product, PRD, wiki, technical docs, issue tracking, and implementation evidence.

## Assignment Checklist

| Requirement | Where to review |
| --- | --- |
| Wiki organization and utility | GitHub Wiki, plus the recommended structure below |
| Learnings, research, and deliverables indexed | This page, plus linked repo docs below |
| Latest PRD iteration | [`CS194W Final PRD.pdf`](../CS194W%20Final%20PRD.pdf) |
| Issue tracking and/or projects | GitHub Issues and PRs, summarized below |

## Recommended Wiki Structure

- Home: project summary, final demo links, latest PRD, and this documentation packet.
- Research and learnings: AutoResearch notes, DataGen notes, curation setup, and user-testing notes.
- Implementation docs: README, technical spec site, frontend README, and run instructions.
- Project tracking: GitHub Issues and Pull Requests.

## Final Product Scope

Nemoral is a budget-aware, human-approved training agent for chat-style supervised fine-tuning on Tinker. A user provides a plain-English objective, a budget, and optionally a local or Hugging Face dataset. The system stages the run through data acquisition, data curation, model planning, Tinker LoRA SFT, AutoResearch candidate evaluation, artifact export, and final sampler inference.

The final V1 scope is text/chat SFT on Tinker. Image classification, RL/GRPO, and full pretraining remain out of scope for the final execution path.

## Final Product Flow

1. User enters prompt, budget, task type, and optional dataset path.
2. Manager builds an orchestration config.
3. DataGen chooses a data path:
   - Mode A: local user data
   - Mode B: explicit Hugging Face dataset
   - Mode C: web/Tavily acquisition and teacher-backed structuring
4. Dashboard pauses for Data Preview approval.
5. DataCuration writes finalized `train.jsonl`, `val.jsonl`, and `test.jsonl`.
6. DecisionEngine emits the Tinker SFT plan.
7. AutoResearch runs baseline and candidate LoRA experiments.
8. Tinker runner records train CE/token, real validation CE/token, best validation score/step, cost ledger, checkpoints, and sample output.
9. Dashboard exposes artifacts, Activity Log, AutoResearch curves, finalized data, cost state, and final sampler inference.

## Canonical Implementation Map

| Area | Canonical files |
| --- | --- |
| Product overview and run instructions | [`README.md`](../README.md) |
| FastAPI run API and dashboard bridge | [`src/server/app.py`](../src/server/app.py), [`src/server/schemas.py`](../src/server/schemas.py) |
| Manager orchestration | [`src/manager/manager.py`](../src/manager/manager.py) |
| Data acquisition | [`src/data_generator/`](../src/data_generator/) |
| Data curation and finalized splits | [`src/data_curation/`](../src/data_curation/) |
| Decision engine | [`src/decision_engine/`](../src/decision_engine/) |
| AutoResearch loop | [`src/autoresearch/`](../src/autoresearch/) |
| Tinker SFT runner and live/dry-run backend | [`src/tinker_api/`](../src/tinker_api/) |
| Frontend dashboard | [`ml-agent-frontend/`](../ml-agent-frontend/) |
| Technical spec site | [`spec-site/`](../spec-site/) |

## Deliverables Index

| Deliverable | Location | Notes |
| --- | --- | --- |
| Latest PRD | [`CS194W Final PRD.pdf`](../CS194W%20Final%20PRD.pdf) | Final product requirements artifact |
| Repo README | [`README.md`](../README.md) | Current implementation overview, run instructions, artifacts, and inference behavior |
| GitHub Wiki | [Repository Wiki](https://github.com/StanfordCS194/spr26-Team-26/wiki) | Public documentation landing area |
| Technical spec site | [`spec-site/`](../spec-site/) | Function-level and architecture-oriented documentation |
| AutoResearch reference notes | [`autoresearch-deep-dive.md`](../autoresearch-deep-dive.md), [`autoresearch-loop-trace.md`](../autoresearch-loop-trace.md), [`autoresearch-punch-list.md`](../autoresearch-punch-list.md) | Historical learning docs plus implementation context |
| Data generator docs | [`src/data_generator/README.md`](../src/data_generator/README.md) | Modes, artifacts, and handoff contract |
| Modal/Qwen curation setup | [`docs/modal_qwen_setup.md`](./modal_qwen_setup.md) | Live data-curation model setup notes |
| Frontend README | [`ml-agent-frontend/README.md`](../ml-agent-frontend/README.md) | Frontend local development |
| Demo video | [`Team 26 Demo.mp4`](../Team%2026%20Demo.mp4) | Final demo asset in repository |

## What The Final System Demonstrates

- End-to-end prompt-to-training workflow.
- Human approval checkpoint before training.
- Local structured JSONL curation without a live curation model when data is already structured.
- Train/validation/test split separation.
- Real validation-driven AutoResearch decisions.
- Token-normalized CE/token metrics.
- Published-price token-ledger cost estimates.
- Live and dry-run Tinker execution modes.
- Downloadable run artifacts and artifact bundle export.
- Final sampler inference through `POST /api/runs/{run_id}/infer`.

## GitHub Tracking Evidence

The GitHub Issues and Pull Requests pages are the source of truth for project tracking. At final review time, the repo shows 26 issues and 117 pull requests, including 33 merged PRs. The history spans customer discovery and wiki setup, frontend/dashboard work, DataGen modes, AutoResearch, orchestration, Tinker integration, live inference, final integration, and documentation polish.

## Current Limitations

- V1 focuses on chat/SFT, not arbitrary ML tasks.
- Live Tinker runs require credentials and budget.
- The live cost UI is a deterministic published-price token ledger, not official billing data.
- Dry-run mode is a demo/smoke path, not a substitute for live Tinker validation.
- Some older research notes remain in the repo for learning history; this page and `README.md` are the canonical final-product documentation.

## Recommended Submission

For the Canvas final documentation assignment, submit:

1. GitHub Wiki link.
2. This final documentation packet: `docs/final-documentation.md`.
3. Latest PRD: `CS194W Final PRD.pdf`.
4. GitHub Issues and Pull Requests pages as evidence of project tracking.
