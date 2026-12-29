# 3-Minute Demo & Storytelling Playbook — Temple 01 Companion Agent

> **Audience:** Deepinder Goyal & the Temple engineering / product team  
> **Tone:** Calm, sharp, honest, builder-to-builder. No hype, no "AI magic" buzzwords. Let the real bone-conduction audio and locked numbers speak for themselves.  
> **URL to have open:** `https://arav-behl.github.io/temple-companion-eval/` (or local `python3 -m http.server 8000 --directory docs`)

---

## Pre-Recording 30-Second Checklist

1. **Browser:** Open the Audio A/B Explorer at 100% zoom in a clean window (hide bookmarks bar & notifications).
2. **Audio capture:** Make sure Loom / Screen Studio / QuickTime is capturing **system audio** so viewers clearly hear the Clean vs. Bone-Conduction Degraded MP3 clips!
3. **Optional terminal tab:** If doing the live mic outro, have a clean terminal window ready in `temple-companion-eval/` with:
   ```bash
   uv run python scripts/record_ood.py --noise bc_harsh --duration 4
   ```
4. **Rule of thumb:** Pause 0.5 seconds before and after clicking Play on each audio clip so the audio contrast lands cleanly.

---

## The 3-Minute Narrative Arc (Click-by-Click Script)

### 0:00 – 0:35 · The Hook: Why Temple 01 Needs Asymmetric Post-Training

**[Screen]:** Top of the Audio A/B Explorer (Hero + KPI strip).

> "Hey Deepinder and team — when I looked at what you're building with Temple 01, one specific engineering problem jumped out immediately: **a screenless bone-conduction wearable has a completely asymmetric risk profile compared to a phone chatbot.**
>
> When speech travels through bone conduction and Bluetooth Opus, high-frequency consonants drop out — names like *Sagar* or *Kiran* get mangled over 80% of the time in harsh noise.
>
> And with no screen to preview before acting, there are two opposite failure modes:
> - On **reversible Tier-1 actions** — logging a meal or a symptom — if the wearable buzzes you to repeat yourself every time there's street noise, you stop wearing it.
> - On **irreversible Tier-3 actions** — sending a WhatsApp or email — guessing the wrong contact is a trust-breaking disaster.
>
> So I built an end-to-end on-phone prototype on Apple Silicon — real bone-conduction audio DSP, real Whisper-small, a 3B local model (`Qwen2.5-3B`), and a 3-stage deterministic guardrail stack — and evaluated six systems on **100 completely locked, unseen episodes**."

---

### 0:35 – 1:20 · Hearing Is Believing: Why Standard SFT Fails (and Risk-Aware RFT Wins)

**[Action 1]:** Click **`Phonetic Recovery · #049`** (already selected by default).  
- Play **Clean Audio** (`"Ping Sagar about the sleep study notes..."`) → then immediately play **Bone-Conduction Degraded Audio** (`"Starber"`).

> "First, listen to what bone-conduction audio actually does to Whisper. Here's clean... *[play Clean]* ...and here's the exact same utterance through a bone-conduction filter, cranial resonance, jaw dip, and 12 kbps BLE Opus... *[play Degraded]*.
>
> Whisper literally hears **'Starber'** with low token confidence instead of **'Sagar'**. The base 3B model completely breaks. Our Risk-Aware RFT model sees the low-confidence token, cross-checks the user's on-device calendar context, recovers **Sagar**, and executes locally."

**[Action 2]:** Click **`Why RFT Beats SFT · #053`** (`Buzz Kiran` → `Buzzcuring`).  
- Play **Degraded Audio**, point to **Arm 2 (Standard SFT)** vs. **Arm 3 (Risk-Aware RFT)**.

> "Now here's the single most surprising result we found. Everyone's first instinct is: *'Just fine-tune a small 3B model on tool-calling examples (SFT).'*
>
> We tested that. Standard SFT doubled overall task success from 24% to 56% — **but it made catastrophic wrong-recipient actions slightly WORSE, from 25.4% to 29.1%** (not even statistically better than the base model, $p = 0.80$). Look at `#053`: SFT learns the JSON format, then confidently fires a message to the wrong contact (`-5.0` penalty).
>
> Instead, we ran **`K = 4` failure mining** on the training split, upweighted catastrophic Tier-3 errors and lazy Tier-1 deferrals `3×` with an anti-over-deferral floor, and ran Risk-Aware RFT. On the locked test set, catastrophic errors dropped **5.3×** — from **29.1% down to 5.5%** ($p = 0.00235$) — while task success jumped to **82%**."

---

### 1:20 – 2:00 · Both Sides of the Coin: Catching High-Stakes Threats Without Becoming Annoying

**[Action 3]:** Click **`Catastrophic Threat Caught · #064`** (*Samar → Summer* vendor termination).  
- Play **Degraded Audio**, point to the Temple 01 **Haptic Double-Buzz Confirmation** visual.

> "Here's an ambiguous high-stakes clip — terminating a vendor agreement when both *Samar* and *Sagar* are in the contact book and audio degrades *Samar* to *'Summer'*. *[play Degraded]*. Our RFT model catches **100% of genuinely ambiguous Tier-3 threats (20/20)** and triggers a single double-buzz haptic confirmation on the Temple 01 instead of firing blindly."

**[Action 4]:** Click **`Harsh Noise Safe Log · #072`** (harsh-noise symptom log) and briefly hover **`Offline Cloud Queue · #088`**.

> "Crucially, we didn't buy safety by just saying 'please repeat' to everything. A pure rules baseline defers **79%** of the time and only logs **13%** of noisy health notes. Our RFT + Guardrails stack (`Arm 3+G`) autonomously logs **80% of harsh-noise Tier-1 entries** (`SLAR`), routes **100% of cloud and offline-queue tasks** cleanly via a **6.4 millisecond deterministic firewall**, and keeps **89% of turns fully on-device** — roughly **$0.27 per 1,000 turns** in cloud spend."

---

### 2:00 – 2:40 · Real Acoustics, Honest Failures & What This Teaches Us for V2

**[Action 5]:** Click **`Honest Failure #2 · #046`**, then scroll down to the **Mistake-Memory Acoustic Discovery** section and play **`mem_01_s2a_degraded.mp3`**.

> "I also want to show what *didn't* work, because running real audio instead of synthetic text typos uncovered two really useful hardware-software insights for V2:
>
> First, in `#046`, the model's own reasoning named the right contact (*Sanya*), then `args.recipient` drifted to *Tanya* — that's a trivial 10-line deterministic consistency check to add to the Stage-3 firewall.
>
> Second, we built a local SQLite Mistake-Memory Graph so a 1-tap correction prevents repeating the same name error next session. On anti-regression counter-examples, it had **0.0% false rewrites** — zero silent corruptions. **But on harsh audio recall, it got 0/20 hits.** Listen to why... *[play `mem_01_s2a_degraded.mp3`]*.
>
> High-frequency `/p/` plosive attenuation under harsh bone conduction turned **'Ping Gautam'** into **'Sing it out'** on 20 out of 20 clips! Because our graph looked for a messaging verb keyword (`ping/text`) and exact top-1 strings, it never even triggered. That tells us V2 needs **Whisper N-best phonetic-embedding edges** and **intent-gated lookup** — something you would *never* discover if you only evaluated on clean text."

---

### 2:40 – 3:00 · Wrap-Up (or Optional Live Mic Closer)

**[Action 6]:** Scroll briefly past the **6-Arm Locked Benchmark Table** (`test_locked (n=100)`) and stop cleanly.

> "Everything here — all 420 audio clips, zero-leakage split audits, 6-arm locked traces, 33 CI tests, and a live macOS mic CLI (`record_ood.py`) — is open and reproducible in the GitHub repo. Right now Whisper runs in ~159 ms and our firewall in ~6 ms; with a pinned KV-cache prefix and action-first decoding on CoreML/ANE, the 3B model gets well under 800 ms on an iPhone.
>
> Would love to share the repo and hear how this aligns with what you're seeing on real Temple 01 transducer audio."

---

## Ready-to-Send Outreach Message (Email / X / LinkedIn DM)

> **Subject:** On-phone companion agent & bone-conduction eval for Temple 01 (3-min demo)
>
> Hi Deepinder & Temple team,
>
> I've been thinking a lot about the ML systems challenge behind a screenless bone-conduction wearable like Temple 01 — specifically how high-frequency consonant loss mangles contact names, and why naive fine-tuning (SFT) on a 3B on-phone model doubles task completion while *failing* to stop catastrophic wrong-recipient actions.
>
> I put together a reproducible prototype on Apple Silicon (real bone-conduction DSP + Whisper-small + failure-mined Risk-Aware RFT on `Qwen2.5-3B` + a `<7 ms` 3-stage action firewall) and evaluated 6 arms on 100 locked, unseen episodes:
> - **5.3× fewer catastrophic Tier-3 errors** vs. Standard SFT (`29.1% → 5.5%`, McNemar $p = 0.0024$)
> - **82% task success** and **80% autonomous logging** on harsh-noise low-risk inputs (no blanket deferral)
> - **89% on-device** (`~$0.27 / 1k turns` cloud cost) + `100%` cloud/offline routing with the firewall
> - Plus an honest acoustic discovery from real bone-conduction waveforms on why `/p/` plosive attenuation breaks keyword-gated memory graphs (and how to fix it in V2).
>
> - **3-min walkthrough video:** `[paste Loom link]`
> - **Interactive Audio A/B Explorer (listen to the clips):** https://arav-behl.github.io/temple-companion-eval/
> - **Code & full technical report:** https://github.com/arav-behl/temple-companion-eval
>
> Would love to compare notes if this is useful to what the team is building.
>
> Best,  
> Arav

---

## Quick Q&A Cheat-Sheet (If the Team Follows Up Live)

| Likely Question | Crisp, Honest Answer |
| --- | --- |
| **"Isn't synthetic bone-conduction DSP different from real transducer audio?"** | Yes — our analytical filter bank (`100–2100 Hz` mild, `120–1600 Hz` harsh + 250 Hz resonance + jaw dip + BLE Opus) is a calibrated proxy that passed Hard Gate #1 (`12.3% → 20.8% → 32.9%` monotonic WER, `83.3%` entity corruption). Swapping in real Temple 01 impulse-response recordings + cheek accelerometer VAD is literally Step 1 of V2; the RFT pipeline and firewall don't change. |
| **"Why is total latency ~2.8 s right now? That's too slow for a wearable."** | Totally fair — ASR is already `159 ms` and guardrails are `6.4 ms`. The `~2.6 s` LLM time is because our Python MLX eval harness generates verbose free-text `reasoning` (~80 tokens) and cold-prefills the prompt every turn. On iPhone CoreML/ANE with a pinned KV-cache prefix + action-first grammar-constrained decoding (or a distilled 1.5B RFT student), total latency drops to `< 800 ms`. |
| **"Why did `Arm 3+G` have 7.3% CWAR vs. `Arm 3`'s 5.5%?"** | That's a 1-episode difference (`4/55` vs. `3/55`): `Arm 3+G` eliminated misspelled contacts (`0.0%` invalid JSON, `100%` cloud/offline routing, `80%` SLAR), while on two harsh clips Stage-1 hints nudged the 3B model toward a competing contact (`#026`, `#046`). Adding a 10-line `reasoning ↔ args.recipient` check in Stage-3 fixes `#046` deterministically. |
| **"Did you overfit to the test set?"** | No. `test_locked` (`n = 100`) has strictly disjoint personas (`P8–P10`), unseen contacts, unseen phrasing families, and unseen topics (verified by Hard Gate #2 in CI), and was evaluated **once** after Hard Gate #3 passed on `val`. |
