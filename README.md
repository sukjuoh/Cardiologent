# Cardiologent

A multimodal (ECG + PPG) arrhythmia diagnosis system built from VitalDB: a
two-stage waveform **specialist** and a diagnostic **agent** that reasons over the
frozen specialist with tool use, multi-analyst debate, and clinical-guideline
retrieval.

This repository holds the **code**. The dataset and trained model weights are on
the HuggingFace Hub:

| Resource | Link |
|----------|------|
| 📊 Dataset (waveforms + reasoning QA) | https://huggingface.co/datasets/sukju/cardiologent_dataset |
| 🫀 ECG specialist (encoder + LLM) | https://huggingface.co/sukju/cardiologent_ecg_specialist |
| 🫀 PPG specialist (encoder + LLM) | https://huggingface.co/sukju/cardiologent_ppg_specialist |

```
specialist/   two-stage waveform specialist (self-supervised encoder + multimodal LLM)
agent/        the diagnostic agent (per-modality agents -> fusion -> patient)
scripts/      dataset packaging / HF upload helpers
weights/      downloaded specialist checkpoints (not in git — see below)
```

Download the specialist checkpoints once; the agent looks for them here by default:

```bash
huggingface-cli download sukju/cardiologent_ppg_specialist --local-dir weights/ppg_specialist
huggingface-cli download sukju/cardiologent_ecg_specialist --local-dir weights/ecg_specialist
# each contains stage1_encoder.ckpt (encoder) and stage2_llm.ckpt (multimodal LLM)
```

---

## 1. Dataset

Paired ECG + PPG waveforms with per-sample arrhythmia annotations, plus
free-text reasoning QA. **166,026 windows from 426 patients** (train 302 / val 59 /
test 65). See the
[dataset card](https://huggingface.co/datasets/sukju/cardiologent_dataset) for the
full schema; in brief:

- Each window is time-aligned `ecg` / `ppg` (~10 s, 100 Hz) with a per-sample
  `mask`. The mask marks the arrhythmia span (`mask != 0`) and its class:

  ```
  0 Normal   1 AF    2 SVT   3 VT    4 PVC
  5 PAC      6 SND   7 MAT   8 AVB
  ```

- ECG resolves all 9 classes; PPG merges `VT,MAT -> VT/MAT` and `PVC,PAC -> PVC/PAC`
  (7 classes), since PPG has no P-wave/QRS morphology.
- Reasoning QA: per-window specialist QA (question/answer) and benchmark T1/T2/T3
  probes (diagnosis / differential / counterfactual).

```python
from datasets import load_dataset
ds = load_dataset("sukju/cardiologent_dataset", "waveforms", split="train")
ecg, ppg, mask = ds[0]["ecg"], ds[0]["ppg"], ds[0]["mask"]
```

---

## 2. Specialist (`specialist/`)

A two-stage waveform specialist, trained separately for ECG and PPG. Signal
features and plots are computed **on the fly** during training — there is no
offline precompute step.

```
specialist/
├── train_stage1.py              self-supervised encoder pretraining (masked autoencoding)
├── train_stage2.py              multimodal LLM finetuning on the QA
├── src/models/specialist/       model, dataset, feature/CoT extraction, waveform rendering
├── experiments/                 losses, training-loop config
└── preprocess/                  data-pipeline helpers
```

**Stage 1 — encoder pretraining** (peak-weighted masked-MSE reconstruction):

```bash
python train_stage1.py --channel ppg     # or: --channel ecg
```

**Stage 2 — multimodal LLM** (frozen encoder + perceiver bridge, answer-only cross-entropy):

```bash
python train_stage2.py --modality ppg    # or: --modality ecg
```

`--channel` / `--modality` selects everything downstream: the input signal, the
R-peak detection, the clinical chain-of-thought template, and the arrhythmia
taxonomy (9-class for ECG, 7-class merged for PPG). Each sample builds its inputs
from the raw window at load time — the plot is rendered in memory and the clinical
features are extracted in memory.

Trained checkpoints are on the Hub (encoder + LLM per modality); see the links above.

---

## 3. Agent (`agent/`)

Cardiologent diagnoses a window (or a whole patient) by reasoning over the frozen
specialist's read of the waveform, with tool use, a multi-analyst debate, a
devil's-advocate check, and — at patient level — retrieval over clinical
guidelines.

```
agent/
├── ecg_agent/       ECG window agent (specialist -> tools -> debate -> devil -> critic)
│   └── ecg_specialist.py   loads + runs the stage-2 ECG specialist
├── ppg_agent/       PPG window agent (same shape, pulse-specific tools)
│   └── specialist.py       loads + runs the stage-2 PPG specialist
├── fuse_agent.py    window-level fusion of ECG + PPG -> class + T1/T2/T3
├── patient_agent.py patient-level aggregation over per-window diagnoses + RAG
└── run_agent.py     single sequential entry point for all four cases
```

### Running

One command covers all four cases via two switches, `--level` and `--setting`:

```bash
# window level
python run_agent.py --level window  --setting both --window 1276_w0051
python run_agent.py --level window  --setting ppg  --window 1276_w0051

# patient level
python run_agent.py --level patient --setting both --patient 1276
python run_agent.py --level patient --setting ppg  --patient 1276
```

`--setting both` runs the ECG and PPG agents and fuses them (9 classes);
`--setting ppg` runs the PPG agent only (7 merged classes). A window flows through
the whole pipeline in memory — there are no intermediate prediction files.

### Environment

The agent talks to any OpenAI-compatible chat endpoint (a local vLLM/Ollama server
or a hosted API):

```bash
export AGENT_ENDPOINT=http://localhost:8004/v1/chat/completions
export OPENAI_BASE_URL=http://localhost:8004/v1
export OPENAI_API_KEY=...             # a dummy value is fine for a local server
export PPG_AGENT_MODEL=Qwen/Qwen2.5-72B-Instruct-AWQ
export PPG_RAW_DIR=/path/to/window/npz      # {window_id}.npz signals
```

Each window agent consults its own frozen specialist, loaded from `weights/`
(one GPU-resident 7B model per modality). Paths are overridable:

```bash
export PPG_CKPT=weights/ppg_specialist/stage2_llm.ckpt
export PPG_ENCODER=weights/ppg_specialist/stage1_encoder.ckpt
export ECG_CKPT=weights/ecg_specialist/stage2_llm.ckpt
export ECG_ENCODER=weights/ecg_specialist/stage1_encoder.ckpt
export PPG_SPEC_CACHE=ppg_specialist_cache.jsonl   # descriptions cached per window
```

The specialist is asked the same question it was trained on: for a window in the
released QA the stored question is reused, otherwise the canonical prompt is used.
Only the free-text description is returned to the orchestrator — the class label
is never passed through, so the agent has to derive the diagnosis from the
description plus its deterministic tools.

### Output

```json
{
  "window_id": "1276_w0051", "setting": "ppg",
  "pred": { "class": "atrial fibrillation", "T1": "...", "T2": "...", "T3": "...", "span": [0, 712] }
}
```

---

## Requirements

- Python 3.10+
- Agent: `numpy`, `scipy`, `requests`, `openai`, `langgraph` (+ `scikit-learn` for RAG)
- Specialist: `torch`, `pytorch_lightning`, `transformers`, `numpy`, `scipy`, `matplotlib`, `Pillow`

## Data source

Waveforms are derived from [VitalDB](https://vitaldb.net/). Please follow VitalDB's
terms of use.

## License

TBD.
