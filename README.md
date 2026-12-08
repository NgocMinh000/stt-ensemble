# Cohere + Gipformer + Pyannote

Dự án chỉ có một luồng nhận dạng tiếng Việt, dùng chung cho CLI, Python và web demo.

```text
Audio -> FFmpeg mono 16 kHz -> Pyannote: vùng có tiếng nói + biên đổi người nói (1–5 người)
      -> Cohere + Gipformer -> gộp 3 bản chép -> text và timestamp đoạn
```

Cohere chạy một nhánh theo biên Pyannote tối đa 8 giây, có phục hồi đoạn lỗi; đoạn Cohere không phục hồi được dùng text Gipformer của đúng đoạn đó. Gipformer chạy nhánh 20 giây và nhánh theo biên Pyannote, trên CPU song song với Pyannote/Cohere trên GPU. Tổng cộng 3 lượt ASR để tạo 3 ứng viên; timestamp theo đoạn Gipformer trên biên Pyannote.

Pyannote tự ước lượng 1–5 người nói. Model ASR bịa chữ trên đoạn không có tiếng nói, nên chỉ vùng Pyannote nghe thấy tiếng nói được nhận dạng: lượt nói cách nhau dưới 2 giây được gộp, mỗi vùng đệm 0,4 giây hai bên (theo mặc định VAD của faster-whisper), vùng có đỉnh âm lượng dưới −45 dB bị bỏ. Khoảng im lặng giữa các vùng không có đoạn trong transcript. Timestamp là mốc ước lượng bằng căn chỉnh text; đầu ra không gán nhãn người nói.

Chưa có số đo WER được xác nhận cho cấu hình này. Xử lý hoàn tất không bảo đảm transcript đúng và đủ từng từ.

## Cài và chuẩn bị model

Yêu cầu Ubuntu, Python 3.12, FFmpeg, NVIDIA GPU/CUDA. Các phụ thuộc được khóa trong `uv.lock`. Hướng dẫn đầy đủ từng bước (yêu cầu phần cứng, token Hugging Face, xử lý lỗi): **[INSTALL.md](INSTALL.md)**.

Tóm tắt:

```bash
sudo apt-get update
sudo apt-get install -y git python3.12 python3.12-venv ffmpeg libsndfile1
git clone https://github.com/NgocMinh000/stt-ensemble.git
cd stt-ensemble
bash scripts/setup.sh
.venv/bin/hf auth login
.venv/bin/cg-stt download --models-dir models
.venv/bin/cg-stt doctor --models-dir models
```

Quyền truy cập [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) và [Pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) cần được chấp nhận bằng tài khoản tải model. Trọng số model không nằm trong repo; `cg-stt download` tải về `models/` theo revision cố định.

## Google Colab

Mở [notebook tự chứa pipeline](notebooks/cohere_gipformer_pyannote_colab.ipynb) bằng Colab → File → Upload notebook, chọn GPU rồi chạy lần lượt. Notebook tải đúng ba model, cho upload nhiều audio, nghe từng đoạn cạnh transcript, tải JSON/TXT/SRT và tùy chọn so sánh WER với ground truth. Không cần upload repo hoặc ZIP riêng.

Cohere tự chọn BF16 khi GPU hỗ trợ native; T4 dùng FP32. Có thể đặt biến môi trường `CG_COHERE_DTYPE=auto|bfloat16|float32`. Chưa đo VRAM, thời gian hoặc WER trên Colab/T4. Notebook không có web server.

Notebook nhúng snapshot source; sau khi sửa pipeline, tạo lại bằng `.venv/bin/python scripts/build_colab_notebook.py`. Requirements được xuất có hash từ `uv.lock`, bỏ phụ thuộc web, và cài vào Python 3.12 riêng trong Colab.

## CLI và Python

Đặt audio vào `input/`, chọn thư mục output mới:

```bash
bash run.sh input/audio.wav --models-dir models --output-dir output/request-001
```

Kết quả gồm `transcript.json`, `transcript.txt`, `transcript.srt`, các transcript thành phần và log. Không ghi đè thư mục output đã tồn tại.

```python
from cg_pipeline import transcribe

result = transcribe(
    "/data/audio.wav", "/data/results/request-002",
    models_dir="models",
    progress_file="/data/results/request-002-progress.json",
)
segments = result["segments"]  # start, end tính bằng giây; text là nội dung nhận dạng
```

Hàm không đổi working directory của tiến trình gọi. Khi tích hợp, dùng hàng đợi để chạy một request trên mỗi GPU.

## Web demo của luồng này

Web chỉ được bật khi người dùng yêu cầu:

```bash
bash run-web.sh
```

Mở `http://localhost:8765/`. Chọn hoặc tải audio rồi bấm **Chạy thử**. Audio cắt đoạn bên trái, text/timestamp bên phải. Có phát audio gốc, tìm text, đổi tốc độ nghe, đánh dấu cần sửa, ghi chú, hủy tác vụ và tải JSON/TXT/SRT. Cấu hình cố định; không có bộ chọn model hoặc luồng nhận dạng khác.

Web xử lý tuần tự trong subprocess riêng, gọi trực tiếp cùng hàm `cg_pipeline.transcribe` như CLI. Trạng thái và kết quả nằm trong `.web-data/runs/`.

## Cấu trúc

```text
src/cg_pipeline/
  pipeline.py, cli.py, models.py  # Điều phối, CLI, tải/kiểm tra model
  runtime/                      # Audio, phục hồi Cohere, Pyannote, xuất kết quả
  stages/                       # Cohere, Gipformer, lập biên và gộp text
  web.py, web_store.py, web_worker.py, static/
scripts/                        # Cài môi trường, tạo notebook Colab
notebooks/                      # Notebook Colab tự chứa pipeline
input/                          # Audio người dùng (rỗng trong repo)
```

Không nằm trong repo, được tạo khi chạy: `models/` (trọng số tải bằng `cg-stt download`), `output/` (kết quả CLI), `.web-data/` (kết quả web demo).
