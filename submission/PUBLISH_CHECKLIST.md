# Pre-Submission and Publish Checklist (`SUB-8B v6` + `SUB-30B v2`)

> **HOLD GATE:** Do NOT change Kaggle visibility, push to a public GitHub repo, or submit the contest form until the user approves (deadline: **2026-12-05 16:00 UTC / 21:00 Almaty**).

## 1. Mandatory Functional Requirements (`contest-spec.txt`)

- [x] **OpenAI-compatible API:** `POST /v1/chat/completions` (streaming & non-streaming), `POST /v1/completions` (streaming & non-streaming), `GET /v1/models`, `GET /health`.
  - Verified: `results/submit-8b-v6/api_check.json` (`6/6` pass, `qwen3-8b`) and `results/submit-30b-v2/api_check.json` (`6/6` pass, `qwen3-30b-a3b`).
- [x] **Exact answer length (`ignore_eos=true`):** `token_count_mismatches: 0` on `submit-8b-v6` (`1,093` requests) and `submit-30b-v2` (`935` requests).
- [x] **Use of both GPUs (>= 50% mean per card on S1, S2, S4):**
  - 8B (`submit-8b-v6`): S1 `98.1% / 98.1%`, S2 `99.5% / 99.5%`, S3 `94.7% / 94.7%`, S4 `97.0% / 97.2%`.
  - 30B (`submit-30b-v2`): S1 `100.0% / 100.0%`, S2 `99.5% / 99.0%`, S3 `98.4% / 98.4%`, S4 `98.3% / 98.6%`.
- [x] **Single-command start in clean Kaggle T4 ×2 notebook (<= 900 s):**
  - 8B (`python serve.py`): `437.2 s` from notebook start (`425.2 s` launcher) <= `900 s`.
  - 30B (`python serve.py --preset 30b`): `419.1 s` from notebook start (`407.3 s` launcher) <= `900 s`.
- [x] **Quality preservation (<= 3.0 pp below baseline):**
  - 8B cold public (300 tasks): `220/300` (`73.3%`, passes `>= 217/300`).
  - 8B paired hidden (1,000 tasks): `+0.1 pp` (seed 251), `−0.8 pp` (seed 167), `−0.4 pp` (seed 293, `v4-draft-w4`: `780/1,000` vs `784/1,000`).
  - 30B cold public (300 tasks): `235/300` (`78.3%`, unmodified official `Qwen3-30B-A3B-GPTQ-Int4`).
- [x] **Zero errors (`E = 0.0%`):** `errors: 0` across `submit-8b-v6`, `submit-30b-v2`, `trial-8b-push210-2`, and `trial-8b-speed-1`.
- [x] **20% README & Evidence:** `README.md` synced to `SUB-8B v6` (`+202.7`) and `SUB-30B v2` (`+63.9`); `kaggle/tools/evidence.zip` verified (`159` files, `128/128` links, `0` missing, `0` competitor files) and uploaded to `tukhtakhunovamir/soup-tools` **v37**.

## 2. Exact 7 Kaggle Resources to Flip Private → Public (Web UI Only)

> **CRITICAL KAGGLE WARNING:** Never use `kaggle kernels push --no-run` on executed notebooks. Use **Kaggle Web UI (`Settings → Sharing → Public`)** so executed outputs stay intact.

| # | Resource | Type | Version | URL |
|---|---|---|---|---|
| 1 | `tukhtakhunovamir/soup-qwen3-8b-2xt4` | Main 8B Notebook (`+202.7`) | **v6** | https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-8b-2xt4 |
| 2 | `tukhtakhunovamir/soup-qwen3-30b-a3b-2xt4` | Bonus 30B Notebook (`+63.9`) | **v2** | https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-30b-a3b-2xt4 |
| 3 | `tukhtakhunovamir/soup-tools` | Dataset (`README.md`, `evidence.zip`, runtime, caches) | **v37** | https://www.kaggle.com/datasets/tukhtakhunovamir/soup-tools |
| 4 | `tukhtakhunovamir/soup-qwen3-8b-mixed` | Dataset (8B mixed W4/W8 target) | **v2** | https://www.kaggle.com/datasets/tukhtakhunovamir/soup-qwen3-8b-mixed |
| 5 | `tukhtakhunovamir/soup-draft-rtn4` | Dataset (W4-body/W8-head EAGLE3 draft) | **v1** | https://www.kaggle.com/datasets/tukhtakhunovamir/soup-draft-rtn4 |
| 6 | `tukhtakhunovamir/soup-overlay` | Notebook output (site-packages overlay) | latest | https://www.kaggle.com/code/tukhtakhunovamir/soup-overlay |
| 7 | `tukhtakhunovamir/soup-wheels` | Notebook output (offline wheels) | latest | https://www.kaggle.com/code/tukhtakhunovamir/soup-wheels |

Keep all `soup-trial-*` notebooks, `soup-draft-rtn8`, and `soup-draft-rtn4-all` **Private**.

## 3. Post-Flip HTTP 200 Verification Command

After flipping the 7 resources to Public in Kaggle Web UI, run:

```bash
for url in \
  https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-8b-2xt4 \
  https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-30b-a3b-2xt4 \
  https://www.kaggle.com/datasets/tukhtakhunovamir/soup-tools \
  https://www.kaggle.com/datasets/tukhtakhunovamir/soup-qwen3-8b-mixed \
  https://www.kaggle.com/datasets/tukhtakhunovamir/soup-draft-rtn4 \
  https://www.kaggle.com/code/tukhtakhunovamir/soup-overlay \
  https://www.kaggle.com/code/tukhtakhunovamir/soup-wheels; do
  echo "$(curl -s -o /dev/null -w '%{http_code}' "$url")  $url"
done
```

All 7 lines must print `200` before submitting `submission/SUBMISSION_FORM.md`.
