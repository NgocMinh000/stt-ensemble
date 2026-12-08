# Hướng dẫn cài đặt

Tài liệu này đi từ một máy Ubuntu trống đến lần nhận dạng đầu tiên. Trọng số model và môi trường Python không nằm trong repo; cả hai được tạo trên máy của bạn bằng các bước dưới đây.

Đã kiểm thử trên Ubuntu 24.04 (WSL2), Python 3.12.3, RTX 4060 Laptop 8 GB, driver NVIDIA hỗ trợ CUDA 13: clone mới → cài → tải model → nhận dạng chạy hết, không sửa tay.

## 1. Yêu cầu

| Thành phần | Yêu cầu |
|---|---|
| Hệ điều hành | Ubuntu 24.04 x86_64 (đã kiểm thử). Ubuntu 22.04 cần thêm Python 3.12, xem bước 2 |
| GPU | NVIDIA có CUDA. Pyannote và Cohere chạy trên GPU; Gipformer chạy CPU |
| VRAM | Đo được khoảng 4,6 GB khi chạy Cohere (BF16). Nên có từ 6 GB trở lên. GPU không có BF16 native (ví dụ T4) dùng FP32, tốn VRAM hơn |
| Driver NVIDIA | Hỗ trợ CUDA 12.8 trở lên (nhánh driver 570 trở lên). Torch trong `uv.lock` mang sẵn CUDA runtime 12.8, **không cần cài CUDA Toolkit** |
| RAM | Đo được khoảng 5 GB đỉnh. Nên có từ 16 GB |
| Ổ đĩa | Khoảng 8 GB cho `.venv`, 4,2 GB cho model, thêm chỗ cho cache tải về và file WAV trung gian (mỗi lần chạy vài chục MB) |
| Mạng | Chỉ cần khi cài và tải model. Khi nhận dạng, pipeline chỉ đọc model cục bộ (`HF_HUB_OFFLINE=1`) |
| Tài khoản | Hugging Face, đã chấp nhận điều khoản của Cohere và Pyannote (bước 5) |

**WSL2:** cài driver NVIDIA trên Windows, không cài driver trong WSL. Kiểm tra trong WSL bằng `nvidia-smi`; nếu lệnh này không thấy GPU thì pipeline cũng không thấy.

## 2. Cài gói hệ thống

```bash
sudo apt-get update
sudo apt-get install -y git python3.12 python3.12-venv ffmpeg libsndfile1
```

Kiểm tra:

```bash
python3.12 --version
ffmpeg -version | head -1
nvidia-smi
```

Ubuntu 22.04 không có sẵn `python3.12`. Thêm PPA deadsnakes rồi cài lại (chưa được kiểm thử với dự án này):

```bash
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv
```

## 3. Lấy mã nguồn

```bash
git clone https://github.com/NgocMinh000/stt-ensemble.git
cd stt-ensemble
```

Mọi lệnh tiếp theo chạy trong thư mục `stt-ensemble`.

## 4. Tạo môi trường Python (`.venv`)

```bash
bash scripts/setup.sh
```

Script làm ba việc, không dùng `sudo` và không khởi động dịch vụ nào:

1. Tạo `.venv` bằng `python3.12 -m venv .venv`.
2. Cài `uv==0.13.7` vào `.venv`.
3. Chạy `uv sync --frozen`: cài đúng phiên bản đã khóa trong `uv.lock` (Torch 2.10.0, transformers 5.4.0, pyannote.audio 4.0.7, sherpa-onnx 2.0.1…) và cài chính dự án, tạo các lệnh `.venv/bin/cg-stt`, `.venv/bin/cg-stt-web`, `.venv/bin/hf`.

Lần đầu tải khoảng vài GB gói Python (chủ yếu là Torch và thư viện CUDA). Nếu muốn làm tay thay cho script:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'uv==0.13.7'
.venv/bin/uv sync --frozen --python .venv/bin/python
```

Không cần `source .venv/bin/activate`; mọi lệnh trong tài liệu này gọi thẳng `.venv/bin/...`. Không sao chép `.venv` từ máy khác.

## 5. Tài khoản và token Hugging Face

Cohere và Pyannote là model có điều kiện truy cập (gated). Gipformer công khai, không cần chấp nhận gì.

1. Tạo hoặc đăng nhập tài khoản tại <https://huggingface.co>.
2. Mở từng trang dưới đây, điền thông tin và bấm chấp nhận điều khoản. Phải dùng **cùng tài khoản** sẽ tải model:
   - <https://huggingface.co/CohereLabs/cohere-transcribe-03-2026>
   - <https://huggingface.co/pyannote/speaker-diarization-community-1>
3. Tạo token loại **Read** tại <https://huggingface.co/settings/tokens>.
4. Đăng nhập trên máy:

   ```bash
   .venv/bin/hf auth login
   ```

   Dán token khi được hỏi. Token được lưu trong `~/.cache/huggingface/token`, nằm ngoài repo.

   Trên máy không tương tác (server, CI), đặt biến môi trường thay vì đăng nhập:

   ```bash
   export HF_TOKEN=hf_xxx   # token Read của bạn
   ```

Không ghi token vào mã nguồn hay commit nó lên git.

## 6. Tải model

```bash
.venv/bin/cg-stt download --models-dir models
```

Lệnh kiểm tra quyền truy cập cả ba repo trước, rồi mới tải trọng số. Tổng dung lượng khoảng 4,2 GB:

| Model | Repo | Dung lượng |
|---|---|---|
| Cohere Transcribe | `CohereLabs/cohere-transcribe-03-2026` | khoảng 3,9 GB |
| Gipformer 1.5 68M RNNT (ONNX) | `g-group-ai-lab/gipformer1.5-68M-rnnt` | khoảng 258 MB |
| Pyannote Community-1 | `pyannote/speaker-diarization-community-1` | khoảng 32 MB |

Mỗi model được tải đúng một revision cố định trong mã (`src/cg_pipeline/runtime/models.py`, `src/cg_pipeline/models.py`), nên kết quả giữa các máy giống nhau. Sau khi tải, thư mục có dạng:

```text
models/
  manifest.json                 # revision của Cohere và Pyannote
  gipformer-revision.json       # revision của Gipformer
  cohere/<revision>/            # model.safetensors, tokenizer, config
  pyannote/<revision>/          # config.yaml, segmentation/, embedding/, plda/
  gipformer/                    # encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt
```

Chạy lại lệnh `download` là an toàn: file đã có và khớp sẽ được bỏ qua. Có thể đặt model ở nơi khác, ví dụ `--models-dir /data/stt-models`, miễn là các lệnh sau dùng cùng đường dẫn.

## 7. Kiểm tra cài đặt

```bash
.venv/bin/cg-stt doctor --models-dir models
```

Kết quả đúng in phiên bản thư viện, `"cuda_available": true`, tên GPU, và dòng cuối:

```text
All required local model files found.
```

`doctor` không nhận dạng audio. Nó chỉ kiểm tra thư viện, FFmpeg, CUDA và file model.

## 8. Chạy thử

Đặt một file audio vào `input/` (WAV, MP3, M4A, FLAC, OGG, OPUS, AAC, WMA, AIFF, WEBM), rồi:

```bash
bash run.sh input/audio.mp3 --models-dir models --output-dir output/test-001
```

Thư mục output phải chưa tồn tại; pipeline không ghi đè. Kết quả là `output/test-001/transcript.json`, `transcript.txt`, `transcript.srt`, cùng các transcript thành phần và log từng bước.

Thời gian tham khảo trên Tesla V100 32 GB (Cohere FP32, Gipformer trên CPU), đo với cấu hình hiện tại:

| Audio | Độ dài | Thời gian xử lý |
|---|---|---|
| Giọng miền Bắc | 9 phút 50 giây | 78 giây |
| Giọng miền Trung | 8 phút 4 giây | 67 giây |
| Giọng miền Nam | 7 phút 28 giây | 66 giây |

Khoảng 8 giây xử lý cho mỗi phút audio; phần lớn thời gian là Pyannote rồi Cohere trên GPU. Lần chạy đầu sau khi bật máy có thể lâu hơn vì phải nạp model từ đĩa. Chưa đo lại trên RTX 4060 với cấu hình này.

Web demo (tùy chọn): `bash run-web.sh`, rồi mở <http://localhost:8765/>.

## 9. Cập nhật hoặc cài lại

Lấy mã mới và đồng bộ lại môi trường:

```bash
git pull
.venv/bin/uv sync --frozen --python .venv/bin/python
```

Nếu mã mới đổi revision model, chạy lại `cg-stt download`. Muốn cài lại môi trường từ đầu:

```bash
rm -rf .venv
bash scripts/setup.sh
```

Gỡ hoàn toàn: xóa thư mục dự án. Cache tải về nằm ở `~/.cache/uv` và `~/.cache/huggingface`; xóa nếu cần lấy lại dung lượng.

## 10. Lỗi thường gặp

| Thông báo | Nguyên nhân và cách xử lý |
|---|---|
| `python3.12: command not found` | Chưa cài Python 3.12 (bước 2; Ubuntu 22.04 cần PPA deadsnakes) |
| `Cần cài: sudo apt-get install ffmpeg` | Chưa cài FFmpeg (bước 2) |
| `GatedRepoError`, `401`, `403` khi `download` | Chưa đăng nhập, token sai, hoặc tài khoản chưa chấp nhận điều khoản của Cohere/Pyannote (bước 5). Phải chấp nhận cả hai trang bằng đúng tài khoản sở hữu token |
| `Chưa có model ...` hoặc `Missing model assets` | Chưa tải model, hoặc `--models-dir` trỏ sai thư mục. Chạy `cg-stt download` với cùng `--models-dir` |
| `Unexpected ... revision` | Model trong thư mục là revision khác với mã hiện tại. Chạy lại `cg-stt download` |
| `"cuda_available": false` hoặc `CUDA unavailable` | Driver NVIDIA chưa cài hoặc quá cũ (cần hỗ trợ CUDA 12.8). Trên WSL2, cập nhật driver trên Windows rồi chạy `wsl --shutdown` |
| `CUDA out of memory` | Không đủ VRAM. Đóng ứng dụng khác đang dùng GPU (kiểm tra bằng `nvidia-smi`). Cần khoảng 4,6 GB trống |
| `Output already exists` | Thư mục `--output-dir` đã có. Chọn tên mới |
| `GPU has no native BF16 support` | Bạn đã đặt `CG_COHERE_DTYPE=bfloat16` trên GPU không hỗ trợ. Bỏ biến này hoặc đặt `float32` |
