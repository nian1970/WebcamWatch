# WebcamWatch — Project State

> **Purpose of this file**: Hand this to Claude (or any assistant) at the start of a future session to get instant context on the project without re-explaining anything. Keep it updated as the project evolves.

**Last updated**: 2026-04-18
**Owner**: Nandersson
**Status**: Phase 1 complete — core service designed and documented, awaiting first deployment

---

## 1. One-Line Summary

Local, self-hosted webcam presence detection service that uses a three-stage pipeline (motion → YOLO person detection → vision LLM description) and logs structured events to SQLite. LLM runs on a separate box over the LAN.

---

## 2. Hardware & Network

| Component | Details |
|---|---|
| LLM server | `192.168.1.11:1234` — RTX 4060 Ti 16GB, runs LM Studio |
| Webcam host | Windows machine (user's daily driver) with USB webcam |
| Network | LAN — bandwidth and latency are non-issues |
| Other homelab context | Pi-hole pair at `192.168.1.8` (plexxur) and `192.168.1.9` (pihole2025), Plex, ComfyUI workloads on the same GPU |

---

## 3. Software Stack Decisions

### Chosen
- **Vision LLM**: Qwen2.5-VL 7B Instruct, **Q6_K** quant (bartowski GGUF)
  - ~6 GB download, ~8–9 GB VRAM total in use
  - OpenAI-compatible REST endpoint via LM Studio
  - Structured JSON output via prompt (not tool-calling, to keep it simple)
- **Person detector**: YOLOv8n via Ultralytics (CPU on webcam host; upgrade to GPU if needed)
- **Motion filter**: OpenCV MOG2 background subtractor (near-zero CPU)
- **Storage**: SQLite (`events.db`) — can migrate to SQL Server later if integration with other tooling becomes useful
- **Service wrapper**: NSSM on Windows
- **Language**: Python 3.11/3.12 with venv

### Considered and Rejected (for now)
- **Gemma 4 E2B Q6_K**: Released only ~2 weeks before project start (early April 2026). Excellent on paper (multimodal, efficient, 3–4 GB VRAM), but runtime support in LM Studio / llama.cpp still stabilizing. **Revisit in 1–2 months** — likely becomes the default recommendation then, especially if user wants to free up VRAM on the 4060 Ti for concurrent ComfyUI work.
- **MiniCPM-V 2.6**: Good backup option if Qwen2.5-VL underperforms on real footage.
- **Face recognition (InsightFace)**: Out of scope for Phase 1. Candidate for Phase 3.
- **C# Worker Service with Emgu.CV**: User prefers VB/C# generally, but Python chosen for faster iteration and mature Ultralytics/OpenCV bindings. Port to .NET is an option later if long-term maintenance favors it.

### Key Architectural Decisions
1. **Split webcam and LLM onto separate boxes** — matches user's existing homelab pattern (Pi-hole split, NetWatch on Pi), avoids VRAM contention with ComfyUI.
2. **Three-stage pipeline** — motion is nearly free, YOLO is cheap, LLM is expensive. Only call the LLM on confirmed persons, with a cooldown.
3. **30-second cooldown** between LLM calls — prevents event spam when someone lingers in frame.
4. **JSON schema via prompt**, not function calling — simpler, works with any OpenAI-compatible server, less fragile across model swaps.

---

## 4. File Layout

```
C:\MyFolder\Projects\WebcamWatch\
├── venv\                       (Python virtual environment)
├── snapshots\                  (captured frames, created on first detection)
├── test_camera.py              (webcam sanity check)
├── test_llm.py                 (LLM endpoint + vision sanity check)
├── webcam_watch.py             (main service — config block at top)
├── run_service.cmd             (NSSM wrapper that activates venv + starts script)
├── yolov8n.pt                  (auto-downloaded on first run, ~6 MB)
├── events.db                   (SQLite event log)
└── webcam_watch.log            (application log, UTF-8)
```

### events.db schema
```sql
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    person_count INTEGER,
    description TEXT,
    unusual_activity INTEGER,        -- 0 or 1 (SQLite has no BOOL)
    confidence REAL,
    snapshot_path TEXT,
    raw_response TEXT                -- full LLM JSON for debugging / re-analysis
);
```

---

## 5. Config Block (top of webcam_watch.py)

```python
CAMERA_INDEX = 0
LLM_URL = "http://192.168.1.11:1234/v1/chat/completions"
LLM_MODEL = "qwen2.5-vl-7b-instruct"   # must match LM Studio model id exactly
DB_PATH = "events.db"
SNAPSHOT_DIR = Path("snapshots")
COOLDOWN_SECONDS = 30
MOTION_THRESHOLD = 5000
YOLO_CONFIDENCE = 0.5
FPS_TARGET = 3
```

---

## 6. Current Status / What Works

- [x] Architecture designed and documented
- [x] Full Python service code written (webcam_watch.py)
- [x] Test scripts written (test_camera.py, test_llm.py)
- [x] Technical user guide produced as .docx
- [x] `test_camera.py` verified working on user's machine (confirmed 2026-04-18)
- [ ] `test_llm.py` — not yet run (next step in user's session)
- [ ] `webcam_watch.py` first foreground run
- [ ] NSSM service install
- [ ] Tuning pass after first 24h of real traffic

**User hit one issue so far**: venv not activated before running test_camera.py → `ModuleNotFoundError: No module named 'cv2'`. Resolved. Worth remembering that the user is working in both cmd and PowerShell; the guide explicitly labels which shell is required for each command.

---

## 7. Phase Roadmap

### Phase 1 — Core service (CURRENT)
Get the basic pipeline working end-to-end, logging to SQLite, running as a Windows service.

### Phase 2 — Observability
- Small Flask (or ASP.NET Core — user's preference is .NET, worth asking) dashboard showing recent events with thumbnails
- Matches user's existing NetWatch pattern (Flask/SQLite/dark-mode vanilla JS)
- Optional: daily summary query

### Phase 3 — Notifications
- Fire on `unusual_activity=true` or on first detection after a quiet period
- Options to offer: ntfy.sh (simplest), Slack webhook, msmtp (user already has this configured for Adult_monitor Pi-hole alerts)
- Add debounce at the notification layer — different from the LLM cooldown

### Phase 4 — Known persons (optional)
- InsightFace on webcam host for face embedding
- SQLite table of known identities
- LLM prompt becomes: "A person matching identity X was detected" vs "An unknown person was detected"
- Significantly more privacy-sensitive — discuss retention and storage before building

### Phase 5 — Integrations (optional)
- Migrate `events.db` to user's existing SQL Server instance for unified querying alongside contact center data
- Home Assistant integration via MQTT or REST sensor
- Multi-camera support (threading per camera, or per-camera service instances)

---

## 8. Things to Remember About the User

- **Homelab pattern**: split services across machines, systemd/service-based, SQLite or SQL Server for state, dark-mode vanilla-JS frontends (see NetWatch).
- **Language preferences**: VB and C# primary, Python and PowerShell for tooling. We went Python here for speed of iteration; a C# port is a viable later move.
- **GPU is shared with ComfyUI / Flux / WAN2.2 / Qwen image gen workloads** — don't assume the full 16 GB VRAM is always available for the LLM. Q6_K on 7B was chosen partly for this reason.
- **Uses LM Studio** for local LLM hosting. Familiar with its server mode.
- **Works in Swedish-language professional environment** — if UI is ever added, Swedish localization fits the user's pattern (see SchedulerWeb project with `Stängtmeddelande` / `Vidarekoppla` fields).
- **Already has msmtp set up** on the Pi-hole boxes for email alerts. Same pattern could be reused for notifications.

---

## 9. Known Gotchas / Things That Bit Us

| Gotcha | Resolution |
|---|---|
| venv activation is per-session | Every new PowerShell/cmd window needs re-activation. The `run_service.cmd` wrapper handles this for the service. |
| LM Studio binds to 127.0.0.1 by default | Must enable "Serve on Local Network" explicitly. |
| Windows services under LocalSystem often can't access USB webcams | Reconfigure NSSM to run under user account if `Cannot open camera` appears after service install. |
| `LLM_MODEL` string must match LM Studio's exact `id` | Always fetch from `/v1/models` first; don't guess. |
| YOLOv8n weights download on first run | ~6 MB from Ultralytics. Needs internet on first launch only. |
| LLM may wrap JSON in ` ```json ` fences despite instruction | The `call_llm()` function strips these defensively. |

---

## 10. Open Questions for Next Session

- Has `test_llm.py` been run? What was the response quality like on real webcam output?
- Did the model id from `/v1/models` match `qwen2.5-vl-7b-instruct`, or does `LLM_MODEL` need updating?
- Is the user planning to keep ComfyUI running concurrently, or dedicate the 4060 Ti to the LLM during service uptime?
- Phase 2 dashboard — Flask (Python, reuse the venv) or ASP.NET Core (matches user's daily stack)?
- Notification channel preference: ntfy / Slack / msmtp email?

---

## 11. Reference Links

- LM Studio: https://lmstudio.ai
- Qwen2.5-VL on Hugging Face (bartowski quants): search `bartowski Qwen2.5-VL-7B-Instruct GGUF`
- Ultralytics YOLOv8 docs: https://docs.ultralytics.com
- NSSM: https://nssm.cc/download
- OpenAI Chat Completions spec (LM Studio mimics this): https://platform.openai.com/docs/api-reference/chat

---

## 12. How to Use This File in a Future Session

Paste the whole thing (or upload it) into a fresh Claude conversation with a message like:

> "Here's the state of my WebcamWatch project. I want to continue with [Phase 2 dashboard / fixing issue X / tuning thresholds]."

Claude should then have enough context to skip the whole re-discovery phase and work directly on the next thing.
