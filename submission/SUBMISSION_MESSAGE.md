Subject: Soup DevOps contest submission — Qwen3-8B on 2x T4 (+ Qwen3-30B-A3B bonus) — Amir Tukhtakhunov

Hello!

My submission for the DevOps contest "Inference on two GPUs" (Soup cohort 2).

Participant: Amir Tukhtakhunov, Telegram: @[YOUR_HANDLE]

Main track, Qwen3-8B (public Kaggle notebook, single-command start):
https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-8b-2xt4

Bonus, Qwen3-30B-A3B:
https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-30b-a3b-2xt4

Code, README with the hypothesis table, and evidence:
https://www.kaggle.com/datasets/tukhtakhunovamir/soup-tools
GitHub: [GITHUB_URL, or delete this line]

Resources the launch command downloads (all public):
- prepared 8B weights + build script: https://www.kaggle.com/datasets/tukhtakhunovamir/soup-qwen3-8b-mixed
- EAGLE3 draft head (W4/W8): https://www.kaggle.com/datasets/tukhtakhunovamir/soup-draft-rtn4
- packages (site-packages overlay): https://www.kaggle.com/code/tukhtakhunovamir/soup-overlay
- offline wheels (fallback): https://www.kaggle.com/code/tukhtakhunovamir/soup-wheels

Results in the notebooks (official kit, published baseline):
- 8B: +202.7. S1 x3.00, S2 x1.94, S3 x6.73, S4 x2.41. Quality 220/300, errors 0, ready in 437 s, both GPUs at 97% or more.
- 8B against the baseline run on the same machine: +184.7. Hidden-split quality (1,000 tasks): within 0.8 pp of the fp16 baseline.
- 30B bonus: +63.9, errors 0, ready in 419 s.

Main ideas: FlashInfer tensor-core attention on Turing, a length-aware SJF router with group admission of long prompts, mixed W4/W8 weights, and EAGLE3 speculation with lossless Qwen3-8B verification. Details and the failures are in the README.

I agree that Soup may use this solution.

Thank you!
Amir
