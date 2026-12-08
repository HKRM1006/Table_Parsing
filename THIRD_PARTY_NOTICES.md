# Third-Party Notices

This project includes or adapts code and depends on models/libraries from the
third-party projects listed below. Original copyright notices and license terms
are reproduced or referenced here as required by their respective licenses.

---

## 1. Table Transformer (TATR) — Microsoft Corporation

- **Project:** Table Transformer (TATR) / PubTables-1M
- **Source:** https://github.com/microsoft/table-transformer
- **Revision:** `16d124f616109746b7785f03085100f1f6247575`
- **Copyright:** `Copyright (c) Microsoft Corporation.`
- **License:** MIT License (full text also included at [docs/TATR_LICENSE](docs/TATR_LICENSE))
- **Files adapted:**
  - `src/models/tsr.py` — adapts structure postprocessing and structure-to-cells conversion from upstream `src/postprocess.py` and `src/inference.py` (`align_headers`, `refine_table_structure`, `objects_to_structures`, `structure_to_cells`, and supporting postprocessing helpers).
- **Modifications:**
  - Consolidated upstream `postprocess.py` and `inference.py` helpers into `src/models/tsr.py` with unified `TSRModel` / `TATRTSR` inference wrappers.
  - Replaced upstream `cells_to_html` (which emitted `<thead><th>` without `<tr>`) with a standalone HTML5-compliant `cells_to_html` in `src/reconstruction/html.py`.
- **Reference:** Smock, B., Pesala, R., Abraham, R. "PubTables-1M: Towards comprehensive table extraction from unstructured documents." CVPR 2022; and "GriTS: Grid table similarity metric for table structure recognition." ICDAR 2023.

```text
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. TEDS (Tree-Edit-Distance-based Similarity)

- **Reference:** Zhong, X., ShafieiBavani, E., Jimeno Yepes, A. "Image-based table recognition: data, model, and evaluation." ECCV 2020. https://arxiv.org/abs/1911.10683
- **Implementation:** `src/metrics/teds.py` and `src/metrics/html_utils.py` implement the TEDS / TEDS-S metric directly using `apted`, `lxml`, and `rapidfuzz` (no source files from `ibm-aur-nlp/PubTabNet` are bundled).

---

## 3. Third-Party Runtime Dependencies (Not Bundled)

The following external packages are installed via `requirements/` and remain subject to their respective licenses:

| Package | License |
|---|---|
| Ultralytics YOLO (`ultralytics`) | AGPL-3.0 / Enterprise |
| PaddleOCR & PaddlePaddle (`paddleocr`, `paddlex`, `paddlepaddle`) | Apache-2.0 |
| PyTorch & Torchvision (`torch`, `torchvision`) | BSD-3-Clause |
| Hugging Face Transformers (`transformers`) | Apache-2.0 |
| PyMuPDF (`pymupdf`) | AGPL-3.0 / Commercial |
| OpenCV (`opencv-python`) | Apache-2.0 |
| APTED (`apted`) | MIT |
| RapidFuzz (`rapidfuzz`) | MIT |
| lxml (`lxml`) | BSD-3-Clause |
| NumPy / SciPy / Pandas / Pillow / Pydantic / PyYAML | BSD / MIT / HPND |

---

## 4. Datasets and Model Weights

This notice covers **source code only**. The PubTables-1M dataset and any pre-trained or fine-tuned model weights (`*.pt`, `*.safetensors`) are not bundled in this repository and remain subject to their respective licenses and terms of use.
