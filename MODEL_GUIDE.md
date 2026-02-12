# Model Selection Guide — Document Understanding

A practical guide to ML models for extracting structured data from unstructured documents. Organized by task, with recommendations for our project at the end.

---

## 1. OCR & Text Extraction

Models that read text from images, scanned PDFs, and photos.

| Model | Type | Params | Languages | Best For | Notes |
|---|---|---|---|---|---|
| **Surya** | Open-source | — | 90+ | Layout-aware OCR, structured docs | Detects tables, headers, columns. Great for invoices/receipts. 5k+ GitHub stars |
| **PaddleOCR 3.0** | Open-source | — | 100+ | Multilingual, tables, forms | PP-OCRv5 + PP-StructureV3 for table reconstruction. Runs on CPU |
| **DocTR** | Open-source | — | 50+ | High-fidelity doc OCR | PyTorch/TF. Strong on forms and receipts. Less layout-aware than Surya |
| **Tesseract 5** | Open-source | — | 100+ | Simple text extraction | LSTM-based baseline. See note below on limitations |
| **olmOCR-2-7B** | Open-source VLM | 7B | 109 | Document parsing + formulas + tables | Leading on benchmarks. Reads math/tables natively |
| **Nanonets OCR2** | Open-source VLM | 3B | — | LLM-ready markdown output | Built on Qwen2.5-VL. Outputs semantic markdown with structure tags |
| **Mistral OCR 3** | Commercial | — | — | Best commercial doc understanding | 74% win rate over v2. Text, tables, equations, handwriting |

### A note on Tesseract

Tesseract is the most widely-known OCR engine and often the first thing people reach for, but it's showing its age. Google-maintained, v5 added LSTM-based recognition on top of the legacy engine. 100+ languages.

**Where it's fine:**
- Clean, well-scanned single-column text
- Simple printed documents with consistent fonts
- Quick prototyping — it's everywhere, easy to install, zero setup

**Where it falls apart:**
- Complex layouts (multi-column, invoices, forms) — no layout understanding
- Noisy images (receipts, photos, skewed docs) — accuracy drops significantly
- Tables — treats cells as disconnected text, loses structure entirely
- Handwriting — essentially useless
- No spatial/bounding box intelligence — returns text in reading order (which it often gets wrong on complex pages)

**The core limitation:** Tesseract gives you *text*, not *structure*. For this project, knowing that "5,000" appears on a page is useless without knowing it's next to "Total" in the bottom-right of an invoice table. Models like LayoutLMv3, Surya, and PaddleOCR give you that spatial context. Tesseract doesn't.

**Where it still fits:** As the OCR engine *feeding into* LayoutLMv3. LayoutLM needs text + bounding boxes as input — Tesseract can provide that via `pytesseract` with `Output.DICT` or `hOCR` format. But PaddleOCR and Surya do the same job better for complex docs.

**In our project:** Useful as a **baseline to benchmark against** (run Tesseract → LayoutLMv3 vs. PaddleOCR → LayoutLMv3 and compare extraction accuracy). Not recommended as the primary OCR engine for the final pipeline.

### When to use what
- **Clean digital PDFs**: You don't need OCR — use PyMuPDF/pdfplumber for direct text extraction
- **Scanned PDFs**: Surya or PaddleOCR for layout-aware extraction
- **Receipt photos**: PaddleOCR or DocTR (handles skew, noise)
- **Handwriting**: TrOCR (see below)
- **Batch processing on a budget**: PaddleOCR (runs on CPU)

---

## 2. Document Layout Analysis

Models that understand *where* things are on a page — detecting text blocks, tables, figures, headers, and reading order.

| Model | Type | Params | Key Idea | Best For |
|---|---|---|---|---|
| **DiT** | Open-source | ViT-based | Self-supervised vision transformer for document images | Layout segmentation — preprocessing before extraction |
| **Surya** | Open-source | — | Layout segmentation built into OCR pipeline | Tables, images, headers, reading order |
| **YOLO (fine-tuned)** | Open-source | varies | Object detection applied to document elements | Fast table/figure detection. Good for preprocessing |

### Why layout matters
"Invoice Total: $5,000" means different things depending on whether it's in a table cell, a header, or a footnote. Layout models give you the spatial context that pure OCR misses.

---

## 3. The LayoutLM Family (Microsoft) — Layout + Text + Vision

The key idea: **use the spatial position of text on the page as a feature**. "Total" next to "$5,000" in the bottom-right of a form means something different than "Total" in a header.

| Model | Year | Params | Input | Key Innovation | Best For |
|---|---|---|---|---|---|
| **LayoutLM** | 2020 | 113M | OCR text + bounding boxes | First to combine text + 2D position embeddings | Form key-value extraction |
| **LayoutLMv2** | 2021 | 200M | OCR text + boxes + image | Added visual features (image patches) | Multi-modal document understanding |
| **LayoutLMv3** | 2022 | 133M | OCR text + boxes + image | Unified pre-training (text, image, layout jointly) | **Invoices, forms, receipts — anything with spatial structure** |
| **LayoutXLM** | 2021 | 200M | Same as v2, multilingual | Cross-lingual layout understanding | Non-English documents |
| **LiLT** | 2022 | 62M | OCR text + layout | Language-independent layout transformer. Lightweight | LayoutLM-style results with smaller footprint |

### How LayoutLMv3 works
```
Document Image
      |
      v
[OCR Engine] ──> text tokens + bounding boxes (x1,y1,x2,y2)
      |
      v
[LayoutLMv3]
    - Text embeddings (what the words say)
    - Position embeddings (where they are on the page)
    - Image patch embeddings (what the area looks like)
      |
      v
[Task Head] ──> Token classification (NER), sequence classification, QA
```

### Tradeoff
Requires an OCR step first (Tesseract, PaddleOCR, Surya) to get text + bounding boxes. Adds a pipeline stage but gives you explicit layout features. This two-stage approach is actually an advantage for debugging — you can inspect what OCR extracted before the model reasons over it.

### Fine-tuning
LayoutLMv3 needs fine-tuning for your specific extraction task. Pre-trained checkpoints exist for:
- **FUNSD**: Form understanding (key-value pairs)
- **CORD**: Receipt understanding
- **DocVQA**: Visual document question answering

---

## 4. The Donut Family — OCR-Free, Image-to-Text

The key idea: **skip OCR entirely**. Feed the document image directly into a vision encoder, decode structured output autoregressively. Simpler pipeline, fewer failure points.

| Model | Year | Params | Input | Key Innovation | Best For |
|---|---|---|---|---|---|
| **Donut** | 2022 | 200M | Document image only | OCR-free. Swin encoder + BART decoder. Trained on SynthDoG | **Document classification, parsing, DocVQA** |
| **Nougat** | 2023 | 250M | Document image only | Donut architecture, specialized for academic PDFs → Markdown | **Research papers, math, LaTeX, scientific docs** |
| **Pix2Struct** | 2023 | 282M | Screenshot/image only | Google. Pre-trained on web screenshots (HTML→image pairs) | **Charts, infographics, UI screenshots, mixed docs** |

### How Donut works
```
Document Image (high-res, ~1920px)
      |
      v
[Swin Transformer Encoder]
      |
      v
[BART Text Decoder] ──> structured output tokens
                         e.g. <vendor>Acme Corp</vendor><total>$500</total>
```

### Tradeoff
No OCR needed (cleaner pipeline), but needs **fine-tuning per task**. Nougat is excellent for academic docs but poor on invoices. Donut needs task-specific training to extract specific fields.

### Nougat specifically
- Converts PDF pages → Markdown preserving math (LaTeX), tables, structure
- Purpose-built for academic documents
- Struggles with non-academic formats (invoices, forms, receipts)
- Outputs `.mmd` (MultiMarkdown) format

---

## 5. TrOCR (Microsoft) — Handwriting & Text Recognition

| Model | Year | Params | Input | Best For |
|---|---|---|---|---|
| **TrOCR-base** | 2021 | 334M | Cropped text line images | Printed + handwritten text |
| **TrOCR-large** | 2021 | 558M | Cropped text line images | Best accuracy on handwriting |

### How it works
```
Cropped text line image ──> [ViT Encoder] ──> [RoBERTa Decoder] ──> "recognized text"
```

### Tradeoff
Recognizes text only — no layout, no structure. Needs a text detection step upstream (DiT, YOLO, or CRAFT) to crop individual text lines first. But it's the strongest model for **handwritten text** where Tesseract completely fails.

---

## 6. UDOP (Microsoft) — The Unified Model

| Model | Year | Params | Input | Best For |
|---|---|---|---|---|
| **UDOP** | 2023 | 742M | OCR text + image + layout | Everything — most general document AI model |

### Key innovation
Unifies text, image, and layout in a single encoder-decoder model. Outperforms Donut and Pix2Struct across benchmarks. Can do classification, extraction, QA, and layout analysis in one model.

### Tradeoff
Large (742M params), needs OCR input like LayoutLM. But the most capable single model if you want one model for everything.

---

## 7. Chart & Figure Understanding

| Model | Type | Input | Output | Best For |
|---|---|---|---|---|
| **DePlot** | Open-source (Google) | Chart image | Linearized data table | Converting charts to data. Pair with LLM for reasoning |
| **Pix2Struct** | Open-source (Google) | Any visual | Text description | Charts, infographics, UI. Pre-trained on screenshots |
| **Granite Vision 3.3** | Open-source (IBM) | Visual documents | Extracted content | Charts, tables, infographics, plots. 2B params |
| **GPT-4o / Claude** | Commercial VLM | Any image | Text/JSON | Best accuracy. Pass chart image + extraction prompt |

---

## 8. General Vision-Language Models (VLMs)

The "throw a big model at it" approach. These handle any document type without task-specific fine-tuning, but at higher compute cost.

| Model | Type | Params | Context | Best For |
|---|---|---|---|---|
| **Qwen2.5-VL-72B** | Open-source | 72B | 131K tokens | Enterprise doc processing. Top pick for invoices, forms, tables |
| **GLM-4.5V** | Open-source | — | — | Highest accuracy on document understanding benchmarks |
| **DeepSeek-VL2** | Open-source | MoE | — | High-volume batch processing. Efficient sparse MoE |
| **GPT-4o / 4.1** | Commercial | — | 1M tokens | Best reasoning. Handles anything. Expensive |
| **Claude (Sonnet/Opus)** | Commercial | — | 200K tokens | Strong structured output. Good at following extraction schemas |

### When to use VLMs vs. specialized models
- **VLMs**: When you need flexibility across document types, don't want to fine-tune, or have complex extraction logic
- **Specialized models**: When you have high volume of a single document type (e.g., 100k invoices/day) and need speed + cost efficiency

---

## 9. What the Reference RAG Project Used

A simpler, practical stack:

| Task | Model | Notes |
|---|---|---|
| Embeddings | NVIDIA `nv-embedqa-e5-v5` | Via NVIDIA NIM |
| LLM | Meta Llama 3.1 8B Instruct | Via NVIDIA NIM |
| Vision/Images | NVIDIA NeVA-22B | Vision-language model for image understanding |
| Charts | Google DePlot | Chart → data table conversion |
| PDFs | PyPDF2 | Basic text extraction |
| Slides | python-pptx | Native PPTX parsing |
| RAG framework | LlamaIndex | Orchestration |
| Vector DB | Milvus | GPU-accelerated vector search |

No LayoutLM, no Donut, no specialized document AI. Just a VLM for images, DePlot for charts, and standard parsing libraries. Effective and simple.

---

## 10. Recommended Stack for Our Project

A **tiered approach** — lightweight tools for simple cases, specialized models for structure-heavy docs, VLM fallback for hard cases.

### Tier 1: Direct Parsing (no ML needed)
| Input | Tool | When |
|---|---|---|
| Digital PDFs | PyMuPDF + pdfplumber | Text is already embedded. Fastest, most reliable |
| PPTX slides | python-pptx | Native text/image extraction |
| Tables in digital PDFs | Camelot or pdfplumber | Rule-based table extraction. No model needed |

### Tier 2: OCR + Layout (scanned docs, photos)
| Input | Model | When |
|---|---|---|
| Scanned PDFs | Surya or PaddleOCR | Need text + bounding boxes from images |
| Invoices & forms | LayoutLMv3 (fine-tuned on CORD/FUNSD) | Spatial layout is critical for field extraction |
| Receipts (photos) | PaddleOCR + LayoutLMv3 | Noisy images need robust OCR, then layout reasoning |
| Handwriting | TrOCR | Only reliable option for handwritten text |

### Tier 3: OCR-Free / Vision Models
| Input | Model | When |
|---|---|---|
| Research papers | Nougat | Academic PDFs → Markdown with math/tables preserved |
| Charts / graphs | DePlot or Pix2Struct | Chart image → structured data table |
| Infographics | Pix2Struct or Granite Vision | Mixed visual content |

### Tier 4: VLM Fallback
| Input | Model | When |
|---|---|---|
| Complex / ambiguous docs | Qwen2.5-VL or GPT-4o | When specialized models can't handle the layout |
| Mixed-type batches | GPT-4o / Claude | Don't know the doc type ahead of time |
| Extraction validation | LLM-as-Judge | Cross-check specialized model output |

### For the MVP
Start simple (like the reference repo), layer in specialized models as needed:

```
Phase 1 (MVP):     PyMuPDF + PaddleOCR + DePlot + GPT-4o/Claude for extraction
Phase 2 (Specialize): Add LayoutLMv3 for invoices, Nougat for papers
Phase 3 (Optimize):   Replace VLM calls with fine-tuned Donut/LayoutLM where volume justifies it
```

---

## Summary Comparison

```
                    Needs OCR?    Layout?    OCR-Free?    Params    Best Domain
                    ──────────    ───────    ─────────    ──────    ───────────
LayoutLMv3          Yes           ★★★★★      No           133M      Forms, invoices, receipts
Donut               No            ★★★        Yes          200M      General (needs fine-tuning)
Nougat              No            ★★★        Yes          250M      Academic papers, math
TrOCR               No*           ★          Yes          334M      Handwriting
Pix2Struct          No            ★★★★       Yes          282M      Charts, infographics, UI
DiT                 No            ★★★★★      Yes          ViT       Layout detection only
UDOP                Yes           ★★★★★      No           742M      Everything (most general)
Qwen2.5-VL          No            ★★★★       Yes          72B       General VLM (no fine-tuning needed)
PaddleOCR           N/A           ★★★        N/A          —         OCR engine (pairs with others)
Surya               N/A           ★★★★       N/A          —         OCR engine + layout
```

*TrOCR needs cropped text lines — requires a detection step, not traditional OCR.
