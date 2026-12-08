# Table Parsing (`src`)

Hệ thống phát hiện bảng (**TD**), nhận diện cấu trúc bảng (**TSR**), nhận dạng chữ (**OCR**) và tái dựng sang **HTML / Markdown**, chuẩn hóa trên bộ dữ liệu **PubTables-1M**.

---

## 1. Cấu trúc mã nguồn & kiến trúc phân tầng

```text
table-parsing/
├─ main.py                  # Entry point CLI mỏng (parse, train, eval, reproduce, postprocess)
├─ src/
│  ├─ config/               # Cấu hình YAML (defaults.yaml, frozen.yaml), loader Pydantic, kiểu dữ liệu dùng chung
│  ├─ preprocessing/        # Crop có lề, deskew, nạp PubTables-1M/manifest, augmentation & stress test
│  ├─ models/
│  │  ├─ td.py              # Wrapper YOLO26n, TATR-det, Faster R-CNN (giao diện predict -> list[Box])
│  │  ├─ tsr.py             # Wrapper TATR-TSR, Deformable DETR (giao diện predict -> StructureResult)
│  │  └─ ocr.py             # Wrapper PaddleOCR (read -> list[TextLine], worker cô lập, cache + fingerprint)
│  ├─ reconstruction/       # Hàm thuần dựng HTML (html.py) và Markdown (markdown.py)
│  ├─ metrics/              # TEDS/TEDS-S, Cell IoU/F1, COCO mAP, TD-pass, CER/WER, Bootstrap/Holm, Shapley
│  ├─ postprocess/          # Hậu xử lý không huấn luyện: cbr, oef, wgr, wbt, clsa, pp_ahr, assign
│  ├─ train/                # Huấn luyện / fine-tune: YOLO ALE, Faster R-CNN, TATR-TSR
│  ├─ reproduce/            # Registry kiểm chứng thí nghiệm & sổ test khóa (test_ledger.jsonl)
│  └─ pipeline.py           # Pipeline end-to-end đã chốt (TablePipeline)
├─ tests/                   # Unit tests, kiểm chứng tương đương và kiểm tra kiến trúc (test_layering.py)
├─ docs/                    # Bản đồ migrate, quyết định thiết kế, lỗi gốc và giấy phép TATR
└─ requirements/            # base.txt, ocr.txt, train.txt, dev.txt
```

### Quy ước bắt buộc
- **Chiều phụ thuộc một chiều** (ép tự động bởi `tests/test_layering.py`):
  `config` ← `preprocessing`, `models`, `metrics`, `reconstruction` ← `postprocess` ← `train`, `reproduce`, `pipeline` ← `main.py`
- **Hệ tọa độ bbox:** mọi bounding box dùng dạng `[x1, y1, x2, y2]` theo pixel và ghi rõ `frame` (`"page"` trên ảnh trang hoặc `"crop"` trên ảnh bảng đã cắt).

---

## 2. Cài đặt môi trường

Yêu cầu **Python 3.10 – 3.13**.

### 2.1 Môi trường chính (PyTorch, Ultralytics, Transformers)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install -r requirements\base.txt -r requirements\dev.txt
```

Nếu cần huấn luyện mô hình:
```powershell
pip install -r requirements\train.txt
```

### 2.2 Môi trường cô lập cho PaddleOCR (`.venv-paddle`)

PaddleOCR được chạy qua tiến trình con độc lập để tránh xung đột thư viện với PyTorch/CUDA:

```powershell
python -m venv .venv-paddle
.\.venv-paddle\Scripts\pip install -r requirements\ocr.txt
```

### 2.3 Biến môi trường & trọng số

Mã nguồn không hardcode đường dẫn dữ liệu/trọng số. Thiết lập qua biến môi trường (hoặc truyền qua CLI `--override`):

| Biến môi trường | Ý nghĩa | Mặc định (`src/config/defaults.yaml`) |
|---|---|---|
| `PT1M_ROOT` | Thư mục gốc PubTables-1M | `data/raw/PubTables-1M` |
| `CKPT_ROOT` | Thư mục chứa checkpoint cục bộ (`tatr/`, `tatr_det/`) | `checkpoints` |
| `TD_WEIGHTS` | Đường dẫn trọng số YOLO26n | `Note/best.pt` |
| `FASTER_RCNN_WEIGHTS` | Đường dẫn trọng số Faster R-CNN | `Note/Faster R-CNN/best_faster_rcnn.pt` |
| `RUNS_ROOT` | Thư mục lưu log chạy đánh giá (`runs/`) | `runs` |
| `AUG_ROOT` | Thư mục dữ liệu tăng cường | `data/aug` |
| `PADDLE_OCR_PYTHON` | Đường dẫn `python.exe` trong `.venv-paddle` | *(không đặt = chạy trực tiếp)* |
| `PADDLE_OCR_MODEL_ROOT` | Thư mục chứa 2 model PaddleOCR ghim sẵn (tùy chọn) | *(tải từ cache mặc định)* |

Ví dụ trên PowerShell:
```powershell
$env:PADDLE_OCR_PYTHON = (Resolve-Path ".venv-paddle\Scripts\python.exe").Path
$env:TD_WEIGHTS = "Note/best.pt"
$env:CKPT_ROOT = "checkpoints"
```

> Trọng số (`*.pt`, `*.safetensors`) không được commit vào Git; chỉ khai báo đường dẫn tương đối / biến môi trường trong `src/config/defaults.yaml`.

---

## 3. Sử dụng qua CLI (`main.py`)

`main.py` cung cấp 5 lệnh con: `parse`, `train`, `eval`, `reproduce`, `postprocess`.

### 3.1 Phân tích bảng từ ảnh trang (`parse`)

```powershell
python main.py parse `
  --image EVF_CN_2023_21.jpg `
  --out outputs_tmp/demo `
  --preset E2E_final `
  --td-weights Note/best.pt `
  --tsr-checkpoint microsoft/table-transformer-structure-recognition-v1.1-pub `
  --device cpu `
  --ocr-device cpu
```

Có thể ghi đè bất kỳ trường cấu hình nào bằng `--override key=value` (hỗ trợ khóa lồng nhau):
```powershell
python main.py parse `
  --image EVF_CN_2023_21.jpg `
  --out outputs_tmp/demo_wbt `
  --preset R2_T1a_WBT `
  --override td_conf=0.45 `
  --override padding=4
```

**Đầu ra trong thư mục `--out`:**
- `table_0.html`, `table_1.html`, ...: HTML chuẩn cho từng bảng phát hiện được.
- `table_0.md`, `table_1.md`, ...: bảng Markdown tương ứng.
- `result.json`: JSON đầy đủ gồm tọa độ bảng/ô (`frame: "page"`), nội dung chữ, độ tin cậy, `timings_ms`, `warnings` (`NO_TABLE_DETECTED` nếu trang không có bảng).
- `overlay.jpg`: ảnh gốc vẽ khung bảng (đỏ) và khung ô (xanh dương).

### 3.2 Huấn luyện / Fine-tune (`train`)

**Huấn luyện YOLO26n với ALE (`T2`):**
```powershell
python main.py train td `
  --arch yolo `
  --data-yaml data/data.yaml `
  --delta 0 `
  --epochs 10 `
  --override device=cuda `
  --out outputs_tmp/train_yolo_ale
```

**Huấn luyện Faster R-CNN:**
```powershell
python main.py train td `
  --arch faster_rcnn `
  --images-dir data/images/train `
  --annotations-dir data/labels/train `
  --epochs 10 `
  --override device=cuda `
  --out outputs_tmp/train_faster_rcnn
```

**Fine-tune TATR-TSR (`E_clean`, `E_lines`, `E_comb`, `S3`):**
```powershell
python main.py train tsr `
  --manifest data/manifests/pt1m_struct_train.txt `
  --aug-preset A4_combined `
  --span-weight 1 `
  --epochs 3 `
  --override device=cuda `
  --out outputs_tmp/train_tsr_comb
```
- Thêm `--resume <đường-dẫn-checkpoint>` để tiếp tục huấn luyện từ checkpoint gần nhất.
- Mỗi lượt chạy tự động ghi `run_meta.json` (seed, siêu tham số, phiên bản Python, thời điểm UTC).

### 3.3 Chấm điểm từ `predictions.jsonl` (`eval`)

```powershell
python main.py eval `
  --predictions runs/<run_id>/predictions.jsonl `
  --layer L4 `
  --bootstrap-n 2000 `
  --seed 42
```
Các tầng hỗ trợ: `L1` (TD), `L2` (TSR với GT words), `L3` (OCR), `L4` (TSR + PaddleOCR), `L5` (End-to-End theo trang).

### 3.4 Kiểm chứng lại thí nghiệm đã chạy (`reproduce`)

```powershell
# Kiểm nhanh một thí nghiệm trên CPU (50 mẫu đầu)
python main.py reproduce S0_ocr --runs-root runs --out outputs_tmp/repro --quick

# Kiểm chứng đầy đủ một thí nghiệm hoặc toàn bộ registry
python main.py reproduce T4 --runs-root runs --out outputs_tmp/repro
python main.py reproduce all --runs-root runs --out outputs_tmp/repro
```

Các ID đã đăng ký trong `src/reproduce/registry.py`:
`T0`, `T1`, `T2`, `T4`, `S0`, `S0_ocr`, `S1_ocr`, `E0_orig`, `E_clean_orig`, `E2E_baseline`, `E2E_final`, `R2_T1a_WBT`, `R2_O1_CLSA`.

> **Quy tắc tập Test khóa:** trên các split `test`, `reproduce` **không chạy lại suy luận**; lệnh chỉ tính lại chỉ số từ `predictions.jsonl` đã lưu rồi so với `metrics.json` gốc (dung sai `≤ 0,1` điểm cho đánh giá tất định). Mọi lượt suy luận mới trên Test khóa bắt buộc đi qua `src.reproduce.run_locked_test` và được ghi sổ tại `test_ledger.jsonl` (từ chối nếu trùng `(preset, manifest)`).

### 3.5 Chạy thử hậu xử lý độc lập (`postprocess`)

```powershell
python main.py postprocess `
  --method wbt `
  --image EVF_CN_2023_21.jpg `
  --bbox 40,80,520,410
```

---

## 4. Sử dụng qua Python API

### 4.1 Nạp cấu hình (`src.config`)

```python
from src.config import get_weight_ref, load_config

# Nạp cấu hình mặc định (E2E_final = T4 + S0)
cfg = load_config()

# Chọn preset cụ thể và ghi đè tham số
cfg_cpu = load_config(
    preset="E2E_baseline",
    overrides=["device=cpu", "ocr_device=cpu", "td_conf=0.5"],
)

# Tra cứu đường dẫn trọng số
yolo_ref = get_weight_ref("yolo26n")
print(yolo_ref.path)
```

Danh sách preset có sẵn trong `src/config/frozen.yaml`:
- `E2E_final` *(mặc định)*: `T4` (OEF median đa tỷ lệ `[640, 800, 960]`) + `S0` (TATR-pub ngưỡng `0.5`) + PaddleOCR `en`.
- `E2E_baseline`: `T0` (YOLO26n `640`) + `S0` + PaddleOCR `en`.
- `T0`, `T1` (CBR `snap_in`), `T2` (ALE), `T4` (OEF median), `S0`, `S1_ocr` (WGR `both`).
- Preset vòng 2: `R2_T1a_WBT` (1× YOLO + cắt biên trắng WBT), `R2_O1_CLSA` (tách dòng OCR đa cột).

### 4.2 Chạy pipeline đầy đủ (`src.pipeline`)

```python
import numpy as np
from PIL import Image

from src.config import load_config
from src.pipeline import TablePipeline

cfg = load_config(
    preset="E2E_final",
    overrides=[
        "device=cpu",
        "ocr_device=cpu",
        "td_weights=Note/best.pt",
        "tsr_checkpoint=microsoft/table-transformer-structure-recognition-v1.1-pub",
    ],
)

pipeline = TablePipeline(cfg)
try:
    with Image.open("EVF_CN_2023_21.jpg") as img:
        rgb = np.asarray(img.convert("RGB"))
    result = pipeline.run(rgb)  # hoặc pipeline.run_batch([rgb1, rgb2])

    for i, (html, md) in enumerate(zip(result.html, result.markdown)):
        print(f"--- Table {i} ---")
        print(html)
        print(md)
finally:
    pipeline.close()
```

### 4.3 Gọi riêng từng tầng (Models, Preprocessing, Postprocess, Reconstruction, Metrics)

```python
import numpy as np

from src.config import Cell, TextLine
from src.metrics import cell_iou, holm, ocr_metrics, paired_bootstrap, teds
from src.models import OCRCache, build_td_model, build_tsr_model
from src.postprocess import CLSAConfig, WBTConfig, assign_lines, cbr, clsa, oef, wbt, wgr
from src.preprocessing import apply_stress, crop_table, deskew
from src.reconstruction import cells_to_html, cells_to_markdown

# 1. Nạp mô hình TD / TSR theo kiến trúc
td_model = build_td_model("yolo", "Note/best.pt", device="cpu", conf=0.5)
# Các kiến trúc TD hỗ trợ: "yolo", "tatr_det", "faster_rcnn"

tsr_model = build_tsr_model(
    "tatr",
    "microsoft/table-transformer-structure-recognition-v1.1-pub",
    device="cpu",
)
# Các kiến trúc TSR hỗ trợ: "tatr", "deformable_detr"

# 2. Gán chữ OCR vào ô và tái dựng HTML / Markdown
cells = [
    Cell(0, 0, 1, 1, [0, 0, 100, 30], is_header=True),
    Cell(0, 1, 1, 1, [100, 0, 200, 30], is_header=True),
    Cell(1, 0, 1, 1, [0, 30, 100, 60]),
    Cell(1, 1, 1, 1, [100, 30, 200, 60]),
]
lines = [
    TextLine([10, 5, 80, 25], "Metric", 0.99),
    TextLine([110, 5, 180, 25], "Value", 0.98),
    TextLine([10, 35, 80, 55], "TEDS-S", 0.97),
    TextLine([110, 35, 180, 55], "0.98", 0.96),
]
assign_lines(cells, lines)

html_str = cells_to_html(cells, include_text=True)
md_str, warnings = cells_to_markdown(
    cells, n_rows=2, n_cols=2, span_policy="repeat", header_policy="join"
)
# span_policy: "repeat" | "blank" | "html_fallback"

# 3. Đánh giá bằng hàm thuần trong src.metrics
score_teds = teds(html_str, html_str, structure_only=False)
score_teds_s = teds(html_str, html_str, structure_only=True)
err_ocr = ocr_metrics("TEDS-S", "TEDS-S")
```

---

## 5. Kiểm thử & kiểm tra chất lượng mã

Chạy toàn bộ unit test trên CPU (không cần GPU hay dữ liệu ngoài):
```powershell
pytest -m unit -v
```

Kiểm tra quy tắc phân tầng và không còn import `scr`:
```powershell
pytest tests/test_layering.py -v
```

Kiểm tra lint và định dạng mã:
```powershell
ruff check src tests main.py
ruff format --check src tests main.py
```

---

## 6. Xử lý sự cố thường gặp

- **PaddleOCR lỗi xung đột hoặc không tìm thấy thư viện:** đảm bảo đã tạo `.venv-paddle` riêng và đặt biến môi trường `PADDLE_OCR_PYTHON`.
- **`Locked test evaluation already recorded`:** `src/reproduce/run_on_test.py` chặn chạy lặp cùng `(preset, manifest)` trên tập Test khóa. Để kiểm chứng lại kết quả cũ, dùng `python main.py reproduce <ID> --runs-root runs`.
- **Chi tiết kỹ thuật bổ sung:** xem [docs/MIGRATION_MAP.md](docs/MIGRATION_MAP.md), [docs/MIGRATION_DECISIONS.md](docs/MIGRATION_DECISIONS.md), [docs/BUGS_FOUND.md](docs/BUGS_FOUND.md) và [docs/NOT_MIGRATED.md](docs/NOT_MIGRATED.md).

---

## 7. Trích dẫn & Bản quyền bên thứ ba

Dự án sử dụng dữ liệu **PubTables-1M**, mô hình **Table Transformer (TATR)** và chỉ số đánh giá **TEDS**. Chi tiết bản quyền và giấy phép mã nguồn bên thứ ba xem tại [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

```bibtex
@inproceedings{smock2022pubtables1m,
  title={{PubTables-1M}: Towards Comprehensive Table Extraction From Unstructured Documents},
  author={Smock, Brandon and Pesala, Rohith and Abraham, Robin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={4634--4642},
  year={2022}
}

@inproceedings{zhong2020image,
  title={Image-Based Table Recognition: Data, Model, and Evaluation},
  author={Zhong, Xu and ShafieiBavani, Elaheh and Jimeno Yepes, Antonio},
  booktitle={European Conference on Computer Vision (ECCV)},
  pages={564--580},
  year={2020}
}
```
