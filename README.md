# DSPy Query Router

**Intent Classification & Query Reformulation — powered by DSPy compilation**

A portfolio project demonstrating DSPy v2.5+ skills: signatures, teleprompters, compilation vs. prompting paradigm, and LangSmith tracing.

---

## 🎯 What It Does

A query understanding pipeline that processes raw user queries through 3 DSPy-compiled stages:

```
User Query
    │
    ├─▶ [1] Intent Classifier (7 classes: factual, opinion, code, creative, ambiguous, off_topic, unclear)
    │
    ├─▶ [2] Ambiguity Detector (is_ambiguous + missing_context)
    │
    └─▶ [3] Query Reformulator (rewrites ambiguous/vague queries)
```

---

## 🔬 The Core Demo: Compiled vs. Baseline

The portfolio story is **"DSPy compilation beats hand-written prompts"**.

Every DSPy module is defined by a **signature** (what to do) and compiled by a **teleprompter** (how to prompt):
- **Zero-shot (baseline)**: No examples, raw signature description only
- **Compiled**: BootstrapFewShot / MIPRO finds the best few-shot demonstrations

Run the ablation:

```bash
python -m src.evaluate --ablation --save
```

Expected output:
- **Compiled accuracy**: ~85–95% (depends on model + data)
- **Baseline accuracy**: ~60–75%
- **Improvement**: +5–20 percentage points

---

## 📁 Project Structure

```
DSPy-QueryRouter/
├── src/
│   ├── __init__.py          # Public API
│   ├── __main__.py          # Entry point
│   ├── signatures.py        # 3 DSPy signatures
│   ├── modules.py            # DSPy modules (ChainOfThought wrappers)
│   ├── pipeline.py           # End-to-end pipeline + CLI
│   ├── compile.py            # Compilation scripts
│   ├── evaluate.py           # Evaluation + ablation
│   ├── data_generator.py     # LLM-based synthetic data augmentation
│   ├── utils.py              # LM setup, DSPy config, LangSmith
│   └── metrics.py            # Custom DSPy evaluation metrics
│
├── data/
│   ├── intent_train.jsonl    # 210 hand-labeled examples (30/class)
│   ├── intent_val.jsonl       # 105 validation examples (15/class)
│   └── reformulation_train.jsonl  # Query reformulation pairs
│
├── compiled/                  # Saved compiled DSPy modules (after compile.py)
├── results/                  # Evaluation outputs
├── traces/                   # LangSmith trace exports
├── tests/                    # pytest test suite
│
├── pyproject.toml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quickstart

### 1. Install Dependencies

```bash
cd DSPy-QueryRouter
pip install -e .
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your LM provider settings
```

**Recommended: Use Ollama (local, free)**
```env
LM_BASE_URL=http://localhost:11434/v1
LM_MODEL=llama3
```

**Or LiteLLM Proxy**
```env
LM_BASE_URL=http://localhost:4000/v1
LM_MODEL=gpt-4o-mini
```

### 3. Compile the Modules

```bash
python -m src.compile --trials 30
```

This runs:
- `BootstrapFewShot` → Classifier (8 demos/fold)
- `BootstrapFewShot` → Detector (8 demos/fold)
- `MIPRO (30 trials)` → Reformulator (instruction search)

Compiled modules are saved to `compiled/`.

### 4. Evaluate

```bash
# Full evaluation + ablation
python -m src.evaluate --ablation --save

# Classification only
python -m src.evaluate --module classifier
```

### 5. Run the Demo UI

```bash
python -m src.app
# Opens at http://localhost:7860
```

---

## 📊 DSPy Teleprompter Strategy

| Module | Teleprompter | Why |
|---|---|---|
| `ClassifierModule` | `BootstrapFewShot` | Simple multi-class; few-shot examples transfer well |
| `DetectorModule` | `BootstrapFewShot` | Binary + text field; minimal complexity |
| `ReformulatorModule` | `MIPRO (30 trials)` | Complex multi-output; needs multi-dimensional search over instruction/prefix/desc |

---

## 🧪 Test Suite

```bash
pytest tests/ -v
```

Tests cover:
- Signature field structure
- Module instantiation
- Pipeline logic (empty query, truncation, batch)
- Evaluation metrics (accuracy, F1, reformulation quality)

---

## 📈 How to Read the Results

After running evaluation:

| File | What It Shows |
|---|---|
| `results/classification.json` | Accuracy, F1 (macro), per-class precision/recall, confusion matrix |
| `results/detector.json` | Ambiguity detection accuracy + context precision |
| `results/reformulation.json` | SBERT similarity, preservation rate |
| `results/ablation.json` | **The main portfolio demo** — compiled vs. baseline accuracy |

---

## 🔍 LangSmith Tracing

Enable tracing in `.env`:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_key_here
LANGSMITH_PROJECT=dspy-query-router
```

Traces are shown in the Gradio UI under the "Show Pipeline Trace" toggle and captured to `traces/`.

---

## 📝 Dataset

- **210 training examples** (30 per class, hand-labeled)
- **105 validation examples** (15 per class, hand-labeled)
- **40 reformulation pairs** (LLM-assisted, human-validated)

All data is in `data/*.jsonl` — version-controlled and easy to extend.

---

## 📦 Dependencies

```
dspy-ai>=2.5        # Core framework
gradio>=4.0         # Demo UI
pytest>=8.0         # Testing
sentence-transformers  # SBERT for eval
litellm>=1.0        # OpenAI-compatible LM client
python-dotenv>=1.0  # Env config
pydantic>=2.0       # Settings validation
```

---

## 🎓 What This Demonstrates

1. **DSPy Signatures** — Declarative behavior definitions, not prompts
2. **Teleprompters** — BootstrapFewShot and MIPRO for automatic prompt optimization
3. **Compilation Paradigm** — "Compile once, deploy forever" vs. fragile hand-written prompts
4. **Few-Shot Learning** — High accuracy with 30 examples per class
5. **LangSmith Integration** — Full observability of LLM traces
6. **Ablation Methodology** — Proving value through measured improvement

---

*Built as a portfolio project by Yiannis Sofologis. Questions? Open an issue.*
