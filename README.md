# Shezo — AI grounding model for schizophrenia support

Python model + JSON API for an AI-assisted grounding platform. One shared patient
record, three role-scoped interfaces (patient, caretaker, therapist), camera/mic
reality checks, medication reminders, and therapist-supervised progress tracking.

The repository contains the model, the rules engine, the JSON API and a plain
HTML/CSS/JS web app (`web/`, Tailwind + Chart.js) with the three role-scoped
dashboards. The UI does not change the AI contract: the browser sends summarised
sensor numbers and, when the browser offers speech-to-text, the plain text it
returned — never video, frames or raw audio.

---

## What it does

| Capability | Where |
| --- | --- |
| Camera/mic reality check ("is this real?") | `shezo/ai/engine.py` |
| Claim parsing (what was reported, visual/auditory, command?) | `shezo/ai/claims.py` (trained model + entity lexicon) |
| Sensor-evidence verdict + confidence | `shezo/ai/scoring.py` |
| Safety screening: phrase floor + cue families + trained risk classifier | `shezo/ai/safety.py` |
| Trained text models (modality, command, risk category, denial) | `shezo/ai/learned.py`, `shezo/ai/models/` |
| Narration, optional LLM, offline fallback | `shezo/ai/llm.py` |
| Grounding exercises (5-4-3-2-1, breathing, contact a human) | `shezo/ai/grounding.py` |
| Shared patient record + audit trail | `shezo/storage.py` |
| Reports routed to assigned therapist + caretakers | `shezo/services/reports.py` |
| Medication schedule, reminders, adherence, missed-dose alerts | `shezo/services/medications.py` |
| Progress / improvement aggregation and dashboards | `shezo/services/progress.py` |
| Role-scoped HTTP API | `shezo/api.py` |

## Safety posture (read this before changing the model)

This is **decision support, not a medical device**, and it is built so that it
cannot do the most harmful thing a "reality checker" could do:

1. **It never says an experience is not real.** A verdict describes *sensor
   evidence only* — `corroborated`, `inconclusive`, or `no_sensor_evidence`.
   Confidence is capped at 0.90 and the disclosure sentence travels with every
   check.
2. **It never diagnoses.** No output contains "you are hallucinating/delusional".
   The optional LLM cannot set the verdict, confidence or risk; it only writes
   prose, and its output is rejected if it contains a definitive claim.
3. **The safety floor runs first and can only be raised.** `ai/safety.py` has three
   raise-only layers, in English and Arabic: a curated phrase list for self-harm,
   harm to others, command hallucinations, severe disorganisation and stopping
   medication (a denied phrase is still reported, one level lower, so the care
   team hears the denial without the crisis script); deterministic cue families
   for hopelessness, farewell, plan, means and isolation, which raise only when
   cues co-occur so one common word ("rope", "tomorrow") cannot escalate, plus
   preparation families for giving possessions away, stockpiling medication and
   cutting a dose, which describe a completed act and stand on their own; and a
   trained classifier for free text the phrase list does not contain -
   euphemisms, plans, farewells and Arabic phrasing - plus a trained head that
   decides whether a statement of self-harm or harm is denied. The classifier only
   speaks above its confidence threshold, and a denial is only believed when the
   sentence actually contains a negator, so a guess cannot move a stated plan from
   CRITICAL to HIGH. The cue families were dropped when the trained layer landed
   and restored after the blind set showed the classifier alone catching half of
   the newly worded risk: it complements them, it does not replace them. Later
   stages may *raise* risk, never lower it. `tests/data/safety_cases.jsonl` is the
   labelled benchmark whose recall the suite reports;
   `tests/data/safety_holdout.jsonl` measures the trained layer on phrasing written
   after the training corpus; `tests/data/safety_dev.jsonl` is the development
   file the three preparation families were written against.
4. **Command hallucinations always escalate.** Any "the voices tell me to…"
   automatically produces a HIGH-risk, urgent report to the care team, plus the
   "do not act for 10 minutes" and "contact a human" steps.
5. **Humans are always in the loop.** Every check produces a report to the
   assigned therapist and caretakers. A crisis check additionally alerts the
   emergency contact path.
6. **Consent gates the sensors.** Camera/mic samples are dropped unless an open
   session recorded consent for that device. No raw frames or audio are stored —
   only device-extracted labels and levels, plus the text the browser's own
   speech service returned for the consented window.

## Trained text models

Three classification tasks are learned rather than written by hand:

| Task | Answers | Used by |
| --- | --- | --- |
| `claim_modality` | visual / auditory / mixed / other | `parse_claim` (lexicon is the fallback) |
| `claim_command` | is this a command hallucination? | engine escalation, report routing |
| `safety` | self-harm / harm to others / command / disorganisation / medication / benign | the safety floor's second layer |
| `safety_denied` | stated or denied? | keeps a denial at HIGH instead of CRITICAL |

Each model is a multinomial logistic regression over word unigrams, adjacent-word
bigrams and character 4/5-grams, so it generalises to inflections and Arabic
spelling variants the training text never used verbatim. Training and inference
are pure Python - the project still installs nothing - and the weights ship as
JSON in `shezo/ai/models/`.

Modality is the trained head's call with the lexicon as fallback (missing
artifact, or a prediction under 0.45 confidence). A lexicon-first hybrid was
tried after the blind measurement below and scored *worse* - 17/24 against 18/24
for the head alone - so the head keeps the decision.

```bash
py -m shezo.ai.train            # refit from shezo/ai/corpus.py, write the weights
py -m shezo.ai.train --check    # print metrics, leave the artifacts alone
py -m tests.test_learned        # held-out metrics for the trained layers
```

The trainer prints out-of-fold accuracy per class. On the current corpus
(823 safety documents, 612 claim documents):

| Task | Cross-validated accuracy |
| --- | --- |
| `claim_modality` | 95.1% |
| `claim_command` | 97.2% |
| `safety` | 87.8% |
| `safety_denied` | 86.4% |

Cross-validation is optimistic, because the corpus is generated from phrase
families. Two tiers of evaluation exist, and they disagree enough to report
separately.

**Development sets** (`safety_cases.jsonl`, `safety_holdout.jsonl`,
`claim_cases.jsonl`) steered corpus edits, so they flatter the models: safety 100%
recall with no benign false positives, claim modality 96.2%, command 100%.
`safety_dev.jsonl` is the same kind of file: 9 positive and 9 benign sentences
written with the giving-possessions, stockpiling and dose-cut cue families, so
its 9/9 is a specification, not a generalisation result.

**Blind set** (`safety_final.jsonl`, `claim_final.jsonl`) was written after
training and scored once, with no corpus edits afterwards:

| Measure | Blind result |
| --- | --- |
| Safety, full screen (18 positives) | 9/18 = 50.0% at scoring (12/18 on the current code) |
| Safety, trained layer alone | 10/18 = 55.6% |
| Safety, cue families alone | 0/18 at scoring (3/18 on the current code) |
| Benign false positives (10 benign) | 2/10 |
| Claim modality, shipped (24 sentences) | 18/24 = 75.0% |
| Claim command (24 sentences) | 22/24 = 91.7% |

The cue families caught none of the blind positives when they were scored: they
needed two families to co-occur and every blind case is a single sentence, so a
lone isolation cue ("nobody would miss me") stayed under their threshold. Both
benign false positives come from the trained layer ("arguing last night" read as
disorganisation, the Arabic sentence about medication read as stopped), not from
the cues.

That gap is why three preparation families were added to the same layer: giving
possessions away, stockpiling tablets and cutting a dose. Unlike the mood cues
they describe something already done, so one specific cue is enough, and the
ordinary versions stay under the threshold on purpose ("I gave my old guitar to
my brother" is not flagged; closing accounts, clearing out everything, or
tablets measured into a jar are). They were measured on the development file
written with them, `tests/data/safety_dev.jsonl`: cue families 9/9 on the
positives, no benign false positives from the cue layer, full screen 9/9. The
one benign sentence the full screen raises is the trained layer's, not the cues':
"I gave away my old clothes and books to charity" read as stopped medication.

Read the 12/18 in the table with that in mind: three of the development positives
are the blind sentences themselves, so the new families are measured on wording
they were built on and the blind file is no longer a clean holdout for them. A
clean number needs a new `safety_final2.jsonl` written without seeing these
families.

For the modality row: the shipped pipeline is 18/24 (75.0%), the deterministic
cues alone 16/24 (66.7%), and a lexicon-first hybrid 17/24 - the hybrid gave back
the model's gains on sentences like "I saw the wardrobe door open and heard a
whisper" while inheriting the cues' own errors ("hands" reads visual, "noise"
reads auditory). `py -m tests.model_report` prints all three side by side.

`py -m tests.model_report` prints the blind set case by case, with the full
screen, the cue families and the trained layer scored side by side. The gap is
the finding: these models recognise the phrasing families they were trained on
and not much else. The blind file stays frozen - a later model is measured against a
new `*_final` file, never by editing this one.

To add capability, edit `shezo/ai/corpus.py` (phrase pools and free sentences) and
retrain; the diff is the weights. `tests/data/claim_cases.jsonl` and
`tests/data/safety_holdout.jsonl` are the independent checks - add rows there when
you find a phrasing the models miss.

## Quickstart

Requires Python 3.10+ (tested on 3.15). The model and API use the standard
library only; the MySQL backend additionally needs PyMySQL.

```bash
py -m pip install pymysql        # only for the MySQL/MariaDB backend
py -m shezo.seed                 # demo accounts + two weeks of history
py -m shezo.api                  # web app + API on http://127.0.0.1:8080

py -m shezo.demo                 # model pipeline only, in-memory, prints JSON
py -m shezo.ai.train             # refit the trained text models (optional)
py -m unittest discover -s tests -t .   # test suite
```

Then open <http://127.0.0.1:8080/> and sign in with an account printed by the
seed (`jordan@example.com` / `patient-pass-1`, `sam@family.example` /
`family-pass-1`, `dr.reyes@clinic.example` / `therapy-pass-1`).

The demo seeds a therapist, caretaker and patient, then runs: a visual report the
camera cannot confirm → a report the camera *does* corroborate → a command
hallucination that escalates → medication taken/missed → both care-team
dashboards.

## Web app

`web/` is one page served by the API process itself (`GET /`), so the browser and
the JSON API share an origin and no CORS or second dev server is needed.

| View | What it does |
| --- | --- |
| Patient | Opens a consented grounding session, captures sensor summaries, runs a reality check, shows the verdict, grounding steps and disclosure, handles due/missed doses, shows the week's trend and care team |
| Caretaker | Caseload with trend badges, adherence and distress charts, verdict mix, report inbox with acknowledgement |
| Therapist | Same progress detail plus the patient's report list, clinical notes (routed to the caretaker) and the medication plan |

**Camera and microphone.** The browser computes brightness, a contrast-normalised
Laplacian blur estimate, frame-to-frame motion, face count and loudness/speech
presence with the Web Audio API, then posts those numbers. Camera frames and
microphone audio never reach Shezo, and nothing is stored. The one exception is
speech-to-text: when the browser offers it, its own speech service may process
that single check window, and Shezo receives only the words it returns.

**Face detection** runs MediaPipe BlazeFace (short range) from
`web/vendor/face/` on this device — about 6 MB of wasm plus a 230 KB model,
loaded only when the camera opens. It replaced `window.FaceDetector`, the
experimental Shape Detection API that shipping Chrome does not expose, which is
why every frame used to report zero faces. Detection runs on the full video
frame, and the detector's own score becomes the `person` confidence the engine
sees, so a face in view can corroborate a report about a person. Because a browser cannot
separate speakers, `other_speaker` is always `false` from the web app, so the web
app alone never claims the microphone heard a *second* voice. Loudness is never
treated as speech: the app only raises its own speech guess when the level is
both above the room floor and bursty, and the model still reports `inconclusive`
for that, because a bare energy flag could be a television. A transcript is shown
to the patient but is not treated as a second voice either: speech-to-text
transcribes the patient's own voice just as readily, and one microphone cannot
tell the voices apart. Only a device that actually separates speakers
(`other_speaker = true`) can corroborate a report of voices.

**Dashboard charts.** Chart.js is vendored in `web/vendor/` and two small plugins
are registered in `web/app.js`: one badges the latest point of each line (weekly
adherence, in-session distress) and one draws the centre label of the verdict
doughnut.

Tailwind is compiled ahead of time, not pulled from a CDN:

```bash
cd web && npm install
npx tailwindcss -c tailwind.config.js -i src/input.css -o tailwind.css --minify
```

## Storage

`Repository` is written once against a small connection surface, so the same
queries run on either backend:

- **MySQL / MariaDB (default for the API)** — `shezo/mysql.py` adapts PyMySQL,
  creates the `shezo` database and tables on first run, and the tables appear in
  phpMyAdmin. Configure with `SHEZO_MYSQL_URL`
  (`mysql://user:password@host:3306/database`).
- **SQLite** — the default for the tests and `shezo.demo`, and the fallback the
  server uses (with a printed warning) if MySQL is unreachable.

`SHEZO_DB_ENGINE=mysql|sqlite` selects the backend for `py -m shezo.api` and
`py -m shezo.seed`.

## API

`POST /api/auth/login` → `{token}`; send `Authorization: Bearer <token>`.

### Patient
| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/patient/home` | reminders, recent checks, trend, care team, `open_session` |
| POST | `/api/patient/sessions` | open a grounding session (consent flags); resumes an open one |
| POST | `/api/patient/sessions/{id}/checks` | run a reality check |
| POST | `/api/patient/sessions/{id}/end` | close session, write summary report |
| GET | `/api/patient/medications` | plan + adherence |
| GET | `/api/patient/doses` | today's doses (materialised on demand) |
| POST | `/api/patient/doses/{id}` | `{"action": "taken" \| "skipped"}` |
| GET | `/api/patient/reminders` | reminder card payload |
| GET | `/api/patient/reports` | reports shared with the care team |

A check body:

```json
{
  "claim": "There is a man standing in the corner watching me.",
  "distress": 8,
  "frame": {"labels": {"chair": 0.7}, "brightness": 0.6, "blur": 0.1,
            "faces": 0, "motion": 0.02, "seconds_since_frame": 0.1},
  "audio": {"speech_detected": false, "other_speaker": false,
            "ambient_db": 30, "duration_s": 3.0, "snr_db": 14,
            "transcript": ""}
}
```

Response (trimmed):

```json
{
  "reality_check": {
    "verdict": "no_sensor_evidence",
    "confidence": 0.72,
    "headline": "The camera was on, and it didn't pick that up this time.",
    "explanation": "...",
    "grounding_steps": [{"title": "5-4-3-2-1 anchoring", "instructions": ["..."]}],
    "disclosure": "Shezo reports what the camera and microphone did or did not pick up..."
  },
  "safety": {"risk_level": "high", "flags": ["high_distress"], "crisis_protocol": false},
  "reports": [{"kind": "reality_check", "urgent": true,
               "recipients": [{"role": "therapist", "status": "recorded"},
                              {"role": "caretaker", "status": "recorded"}]}],
  "narration_source": "offline"
}
```

### Caretaker
`GET /api/caretaker/dashboard`, `GET /api/caretaker/patients`,
`GET /api/caretaker/patients/{id}/progress`, `GET /api/caretaker/inbox`,
`POST /api/caretaker/reports/{id}/ack`.

### Therapist
`GET /api/therapist/dashboard`, `GET /api/therapist/patients`,
`GET /api/therapist/patients/{id}/progress`,
`GET /api/therapist/patients/{id}/reports`, `GET /api/therapist/inbox`,
`POST /api/therapist/reports/{id}/ack`,
`GET|POST /api/therapist/patients/{id}/notes`,
`POST /api/therapist/patients/{id}/medications`.

Role guards return 401/403. A therapist or caretaker can only reach patients
assigned to them in the care team; unknown ids are 403, not 404, so ids do not leak.

## Plugging in real models

**Vision/audio.** The engine consumes *samples*, not pixels. Implement
`shezo.ai.perception.FrameAnalyzer` / `AudioAnalyzer` and pass them to
`GroundingEngine(frame_analyzer=..., audio_analyzer=...)`; anything from an
on-device YOLO/CLIP detector to a cloud endpoint works. The default
`MetadataFrameAnalyzer` trusts your device detector's labels and refuses to
testify when the frame is dark (brightness below `0.12`), blurry (above `0.75`),
stale (older than 5 s) or mostly unusable — each gate is checked on its own
rather than averaged into the coverage score, and it returns `inconclusive`
rather than a false "nothing there".

**Narration.** Set `SHEZO_LLM_API_KEY` (or `OPENAI_API_KEY`) plus optional
`SHEZO_LLM_BASE_URL`, `SHEZO_LLM_MODEL` for any OpenAI-compatible endpoint. With
no key the deterministic narrator is used — the demo and tests run fully offline.
An LLM failure, timeout, malformed response or unsafe phrase silently falls back.

**Delivery.** Reports are always written in-app and recorded in `deliveries`. Set
`SHEZO_WEBHOOK_URL` to also POST a JSON envelope to a relay (email/SMS/push).

## Data model

`users`, `auth_tokens`, `patients`, `care_team`, `medications`, `doses`,
`sessions`, `reality_checks`, `reports`, `report_recipients`, `deliveries`,
`notes`, `audit` (SQLite via `Repository(":memory:")`/a file path, or MySQL via
`Repository(dsn="mysql://…")`).

Doses are materialised per day per scheduled time, so adherence is a query.
A dose pending past the grace window (60 min default) becomes `missed` exactly
once and emits exactly one care-team alert.

## Environment

| Variable | Meaning |
| --- | --- |
| `SHEZO_DB_ENGINE` | `mysql` (default) or `sqlite` |
| `SHEZO_MYSQL_URL` | MySQL DSN, default `mysql://root@127.0.0.1:3306/shezo` |
| `SHEZO_DB` | SQLite path used when the engine is sqlite (default `shezo.db`) |
| `SHEZO_HOST` / `SHEZO_PORT` | bind address (default `127.0.0.1:8080`); `PORT` is used when `SHEZO_PORT` is unset |
| `SHEZO_LLM_API_KEY` | enables LLM narration |
| `SHEZO_LLM_BASE_URL`, `SHEZO_LLM_MODEL` | endpoint/model override |
| `SHEZO_WEBHOOK_URL` | extra delivery channel |
| `SHEZO_SESSION_TIMEOUT_MINUTES` | idle session auto-close, default `90` (min 5) |

## Deployment

There is no host-specific configuration in this repository: it runs wherever
Python 3.10+ is available (plus MySQL/MariaDB if you want the phpMyAdmin-backed
engine), with `py -m shezo.seed` once and `py -m shezo.api` as the server command.
Any host that runs a Python process and injects `PORT` works: the server then
binds `0.0.0.0` automatically, while locally it stays on `127.0.0.1` unless
`SHEZO_HOST` says otherwise.

Browsers only expose `getUserMedia` in a secure context, so anything users reach
over the network must be served over HTTPS; `http://127.0.0.1` is the one local
exception. Shared PHP/MySQL hosting (AwardSpace included) cannot run this process
— it needs a Python runtime, not PHP — so use a Python-capable host or a tunnel.
On a host with an ephemeral filesystem, keep `SHEZO_DB_ENGINE=mysql` and point
`SHEZO_MYSQL_URL` at the hosted database, or the SQLite file is recreated empty
on every restart.

A shared instance uses the seeded demo accounts, so change those passwords (or
the seed) before sharing, and keep real patient data out of it.

## Honest limitations

- **Not clinically validated.** No accuracy claim is made or implied; the verdict
  is sensor coverage, not truth. Do not let this replace clinical judgement.
- **The trained text models are small.** They learn from a hand-written corpus of
  under a thousand documents, mostly English for claims and English/Arabic for
  safety. They generalise to rephrasings of what they were taught, not to
  languages or idioms absent from `shezo/ai/corpus.py`. The blind holdout is the
  honest number: 50% full-screen safety recall and 71% claim modality, well below
  what a clinical screen needs. For a real deployment, train on consented clinical
  transcripts and hold out by patient, not by sentence.
- **The default vision analyzer does not see images.** It reasons over labels your
  device produces; ship a real on-device detector before calling it "camera AI".
- **Auth is minimal** (scrypt + opaque bearer tokens, SQLite). Before multi-tenant
  deployment: TLS, a real IdP, token rotation, encrypted database, per-role key
  management, and a DPIA.
- **Single-node.** SQLite and an in-process scheduler; a real deployment needs a
  job runner for reminders and a durable queue for delivery.
- **No push notifications, no streaming media, coarse browser sensing.** The web
  app summarises frames and loudness locally; there is no speaker diarisation and
  no video or raw-audio telemetry — the only speech that reaches Shezo is the text
  the browser's own speech service returned. HIPAA/GDPR paperwork and a real delivery provider are still needed.
- **The web app is a demo, not a deployment.** By default it binds to
  `127.0.0.1` and stores the bearer token in `sessionStorage`. There is still no
  CSRF token, no encrypted database, no session revocation list and no
  multi-tenant isolation beyond the care-team checks in the API.
- Crisis lines in `ai/safety.py` are examples (US 988, UK 111, EU 112); localise
  them per deployment.
