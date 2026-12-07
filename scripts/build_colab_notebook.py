"""Build a self-contained Colab notebook from the current core and uv.lock."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import textwrap
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/cohere_gipformer_pyannote_colab.ipynb"


def build_payload():
    uv = ROOT / ".venv/bin/uv"
    requirements = subprocess.check_output(
        [
            str(uv), "export", "--frozen", "--no-dev", "--no-emit-project",
            "--prune", "fastapi", "--prune", "uvicorn", "--prune", "python-multipart",
            "--no-header", "--no-annotate",
        ],
        cwd=ROOT, text=True,
    )
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    dependencies = [
        dep for dep in project["dependencies"]
        if not dep.startswith(("fastapi", "uvicorn", "python-multipart"))
    ]
    pyproject = (
        "[project]\n"
        + "\n".join(
            f"{key} = {json.dumps(project[key])}"
            for key in ("name", "version", "description", "requires-python")
        )
        + "\ndependencies = " + json.dumps(dependencies, indent=2)
        + '\n[project.scripts]\ncg-stt = "cg_pipeline.cli:main"\n'
        + '\n[build-system]\nrequires = ["hatchling==1.30.0"]\n'
        + 'build-backend = "hatchling.build"\n'
        + '\n[tool.hatch.build.targets.wheel]\npackages = ["src/cg_pipeline"]\n'
    )
    package = ROOT / "src/cg_pipeline"
    paths = [package / name for name in ("__init__.py", "cli.py", "pipeline.py", "models.py", "io_utils.py")]
    paths += sorted((package / "runtime").glob("*.py"))
    paths += sorted((package / "stages").glob("*.py"))
    files = {str(path.relative_to(ROOT)): path.read_bytes() for path in paths}
    files["pyproject.toml"] = pyproject.encode()
    files["requirements-colab.txt"] = requirements.encode()
    manifest = {
        "preset": "pyannote-no-qwen", "num_speakers": 3,
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }
    files["COLAB_SOURCE_MANIFEST.json"] = json.dumps(manifest, indent=2).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    payload = stream.getvalue()
    return base64.b64encode(payload).decode(), hashlib.sha256(payload).hexdigest()


def main():
    payload, digest = build_payload()
    cells = []

    def cell(kind, source, *, hidden=False):
        source = textwrap.dedent(source).strip() + "\n"
        item = {
            "cell_type": kind,
            "id": hashlib.sha256(source.encode()).hexdigest()[:12],
            "metadata": {"cellView": "form"} if hidden else {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    def md(source):
        cell("markdown", source)

    def code(source, **kwargs):
        cell("code", source, **kwargs)

    md("""
    # Nhận dạng tiếng Việt: Cohere + Gipformer + Pyannote

    Notebook tự chứa mã **pipeline hiện tại**, không cần clone repo hay tải ZIP riêng.
    Mở bằng **Colab → File → Upload notebook** và chạy lần lượt từ trên xuống.

    1. Chọn **Runtime → Change runtime type → GPU**. L4/A100 phù hợp hơn;
       T4 dùng FP32 thay BF16 và có thể chậm/tốn VRAM hơn. Chưa đo chất lượng hoặc VRAM trên Colab.
    2. Chấp nhận điều kiện của [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
       và [Pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
    3. Thêm Colab Secret **HF_TOKEN**, cho notebook quyền truy cập; hoặc nhập token ở ô 4.
       Token cần quyền đọc cả hai repo gated. Không dán token vào mã nguồn.
    4. Tải model → upload audio → chạy pipeline → nghe/đối chiếu → tải kết quả.

    **Cấu hình được giữ:** Pyannote cố định **3 người nói**, chia liên tục tối đa 12 giây
    theo biên đổi người nói; Cohere gốc 8 giây + cân âm lượng/beam 4 và phục hồi;
    Gipformer modified beam search 4 với đoạn 20 giây và biên Pyannote; gộp 4 transcript.
    Không cắt bỏ khoảng audio bằng VAD. Cohere/Pyannote dùng CUDA, Gipformer ONNX dùng CPU.
    Các model được nạp **tuần tự trong tiến trình riêng**, không giữ cả ba cùng lúc trên GPU.

    Đầu ra: text và timestamp **theo đoạn, xấp xỉ**, không phải căn chỉnh từng từ.
    Pyannote dùng để chọn biên; transcript cuối **không gán nhãn người nói**.
    Audio/token/ground truth của máy gốc không được nhúng vào notebook.
    Dữ liệu trong `/content` mất khi runtime bị thu hồi; hãy tải kết quả về.
    """)
    md("""
    ## 1. Thư mục và tiện ích chạy lệnh

    Pipeline dùng Python 3.12 và bộ thư viện khóa phiên bản trong môi trường riêng.
    Kernel Colab chỉ điều khiển, upload và hiển thị; không cần đổi kernel hoặc restart.
    """)
    code('''
    import base64
    import hashlib
    import html
    import io
    import json
    import os
    import shutil
    import signal
    import subprocess
    import sys
    import time
    import uuid
    import zipfile
    from pathlib import Path
    from IPython.display import HTML, display

    BASE = Path("/content/cohere-gipformer")
    PROJECT = BASE / "pipeline"
    MODELS = BASE / "models"
    INPUT = BASE / "input"
    OUTPUT = BASE / "output"
    LOGS = BASE / "logs"
    TOOLS = BASE / "tools"
    PY = BASE / "venv/bin/python"
    UV = TOOLS / "bin/uv"
    for directory in (PROJECT, MODELS, INPUT, OUTPUT, LOGS, TOOLS):
        directory.mkdir(parents=True, exist_ok=True)

    # auto = BF16 khi GPU hỗ trợ native; FP32 trên T4. Không dùng FP16.
    COHERE_DTYPE = "auto"  # "auto", "bfloat16", "float32"

    def child_env():
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("VIRTUAL_ENV", None)
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("HF_TOKEN", None)
        env.update({
            "HF_HOME": str(BASE / "hf-cache"),
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYANNOTE_METRICS_ENABLED": "0",
            "DO_NOT_TRACK": "1",
            "CG_COHERE_DTYPE": COHERE_DTYPE,
            "PYTHONUNBUFFERED": "1",
        })
        return env

    def run(command, *, env=None, cwd=None):
        process = subprocess.Popen(
            [str(x) for x in command], cwd=cwd, env=env or child_env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"Lệnh thất bại (exit {process.returncode}). Xem log ở trên.")
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise

    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Chưa có GPU. Chọn Runtime → Change runtime type → GPU, rồi chạy lại.")
    run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])
    print(f"Ổ đĩa còn trống: {shutil.disk_usage(BASE).free / 2**30:.1f} GiB")
    ''')
    md("""
    ## 2. Khôi phục mã pipeline nhúng sẵn

    Ô này chứa snapshot source cùng requirements có hash. Chỉ giải nén mã xử lý,
    không gồm web demo, trọng số model, audio mẫu hoặc thông tin đăng nhập.
    """)
    code(f'''
    #@title Khôi phục pipeline nhúng trong notebook
    PAYLOAD_SHA256 = "{digest}"
    PAYLOAD_BASE64 = "{payload}"
    raw = base64.b64decode(PAYLOAD_BASE64)
    if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA256:
        raise RuntimeError("Payload không khớp checksum; tải lại notebook.")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for entry in archive.infolist():
            target = (PROJECT / entry.filename).resolve()
            if not target.is_relative_to(PROJECT.resolve()):
                raise ValueError("Đường dẫn ZIP không hợp lệ")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(entry))
    source_manifest = json.loads((PROJECT / "COLAB_SOURCE_MANIFEST.json").read_text())
    for name, expected in source_manifest["files"].items():
        if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Source sai checksum: {{name}}")
    print(f"Đã khôi phục {{len(source_manifest['files'])}} file: {{PROJECT}}")
    del raw, PAYLOAD_BASE64
    ''', hidden=True)
    md("""
    ## 3. Cài thư viện và FFmpeg

    Lần đầu phải tải nhiều GB thư viện CUDA và trọng số ở bước tiếp theo.
    Môi trường riêng dùng đúng bộ phiên bản từ `uv.lock`, đã bỏ các phụ thuộc web.
    Nếu Colab cấp driver không tương thích với PyTorch/CUDA này, ô kiểm tra sẽ báo lỗi;
    không tự thay phiên bản model hay âm thầm chạy Cohere bằng CPU.
    """)
    code('''
    if not shutil.which("ffmpeg"):
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "ffmpeg"])
    if not UV.is_file():
        run([sys.executable, "-m", "pip", "install", "--quiet", "--target", TOOLS, "uv==0.13.7"])
    run([UV, "python", "install", "3.12"])
    if not PY.is_file():
        run([UV, "venv", "--python", "3.12", BASE / "venv"])
    run([UV, "pip", "install", "--python", PY, "--require-hashes", "-r", PROJECT / "requirements-colab.txt"])
    run([UV, "pip", "install", "--python", PY, "--no-deps", PROJECT])
    run([UV, "pip", "check", "--python", PY])
    probe = """
    import json, torch
    from cg_pipeline.runtime.precision import cohere_dtype
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch không truy cập được CUDA. Kiểm tra GPU/driver của runtime.')
    x = torch.ones(1, device='cuda')
    print(json.dumps({'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'cohere_dtype': str(cohere_dtype(torch)),
        'free_vram_GiB': round(torch.cuda.mem_get_info()[0] / 2**30, 2)}, indent=2))
    """
    run([PY, "-c", probe])
    ''')
    md("""
    ## 4. Token và tải ba model

    Nếu nhận HTTP 403: mở trang Cohere/Pyannote ở đầu notebook bằng tài khoản sở hữu token,
    chấp nhận điều kiện và kiểm tra quyền đọc gated repo. Token chỉ truyền qua môi trường của
    tiến trình tải, không ghi vào notebook hoặc gọi `login()` để lưu token.
    Mỗi model được cố định revision giống dự án hiện tại; chạy lại sẽ tái sử dụng file đã tải.
    """)
    code('''
    from getpass import getpass
    from google.colab import userdata

    def download_with_token():
        token = None
        try:
            token = userdata.get("HF_TOKEN")
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
            pass
        if not token:
            token = getpass("Hugging Face read token (ẩn): ").strip()
        if not token:
            raise ValueError("Cần HF_TOKEN để tải model gated.")
        env = child_env()
        env["HF_TOKEN"] = token
        try:
            run([PY, "-m", "cg_pipeline.cli", "download", "--models-dir", MODELS], env=env)
        finally:
            env.pop("HF_TOKEN", None)
            token = None

    download_with_token()
    for filename in ("manifest.json", "gipformer-revision.json"):
        print((MODELS / filename).read_text())
    run([PY, "-m", "cg_pipeline.cli", "doctor", "--models-dir", MODELS])
    ''')
    md("""
    ## 5. Kiểm tra nạp trọng số từng model

    Bước này **thực sự nạp** Cohere, Pyannote và Gipformer, lần lượt trong ba tiến trình,
    để phát hiện sớm lỗi thư viện/GPU/model. Chưa nhận dạng audio ở bước này.
    Khi chạy pipeline, các model được nạp lại cho từng nhánh rồi giải phóng khi tiến trình kết thúc.
    """)
    code('''
    load_check = PROJECT / "load_check.py"
    load_check.write_text("""
    import sys
    from pathlib import Path
    from cg_pipeline.models import validate_models
    from cg_pipeline.runtime.models import local_models
    model_name, root = sys.argv[1], Path(sys.argv[2])
    validate_models(root)
    cohere, pyannote, _ = local_models(root)
    if model_name == 'cohere':
        import torch
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration
        from cg_pipeline.runtime.precision import cohere_dtype
        processor = AutoProcessor.from_pretrained(cohere, local_files_only=True)
        dtype = cohere_dtype(torch)
        model = CohereAsrForConditionalGeneration.from_pretrained(
            cohere, local_files_only=True, dtype=dtype).to('cuda').eval()
        print('Cohere loaded:', str(dtype), str(model.device))
    elif model_name == 'pyannote':
        import torch
        from pyannote.audio import Pipeline
        model = Pipeline.from_pretrained(pyannote)
        if model is None:
            raise RuntimeError('Pyannote load returned None')
        model.to(torch.device('cuda'))
        print('Pyannote loaded: CUDA')
    elif model_name == 'gipformer':
        import sherpa_onnx
        root = root / 'gipformer'
        model = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(root / 'encoder.onnx'), decoder=str(root / 'decoder.onnx'),
            joiner=str(root / 'joiner.onnx'), tokens=str(root / 'tokens.txt'),
            provider='cpu', num_threads=2, decoding_method='modified_beam_search',
            max_active_paths=4, modeling_unit='bpe')
        print('Gipformer loaded: ONNX CPU, beam 4')
    else:
        raise ValueError(model_name)
    """.strip() + "\\n", encoding="utf-8")
    # Bỏ indentation của chuỗi để script có thể chạy độc lập.
    import textwrap
    load_check.write_text(textwrap.dedent(load_check.read_text()), encoding="utf-8")
    offline_env = child_env()
    offline_env["HF_HUB_OFFLINE"] = "1"
    for model_name in ("cohere", "pyannote", "gipformer"):
        print(f"\\n--- Nạp {model_name} ---")
        run([PY, load_check, model_name, MODELS], env=offline_env)
    ''')
    md("""
    ## 6. Upload audio

    Có thể chọn nhiều file WAV/MP3/M4A/FLAC/OGG/OPUS/AAC/WMA/MP4/WebM.
    File được sao chép vào thư mục `input`; tên trùng sẽ được đổi tên để giữ file cũ.
    Mỗi lần chạy ô này thay danh sách xử lý bằng các file vừa upload.
    """)
    code('''
    from google.colab import files

    uploaded = files.upload()
    AUDIO_FILES = []
    allowed = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".webm"}
    for name, content in uploaded.items():
        safe_name = Path(name).name
        if Path(safe_name).suffix.lower() not in allowed:
            print(f"Bỏ qua file không phải audio được hỗ trợ: {safe_name}")
            continue
        destination = INPUT / safe_name
        if destination.exists():
            destination = INPUT / f"{Path(safe_name).stem}-{uuid.uuid4().hex[:8]}{Path(safe_name).suffix}"
        destination.write_bytes(content)
        AUDIO_FILES.append(destination)
        print(f"{destination.name}: {len(content) / 2**20:.2f} MiB")
    del uploaded
    if not AUDIO_FILES:
        raise ValueError("Chưa có audio hợp lệ. Chạy lại ô upload.")
    ''')
    md("""
    ## 7. Chạy toàn bộ pipeline

    Chạy tuần tự từng file, không chạy đồng thời nhiều job trên GPU. Mỗi lần chạy tạo thư mục
    kết quả mới; không ghi đè. Tiến độ hiển thị theo giai đoạn, log chi tiết giữ trong thư mục output.
    Nếu một file lỗi, giữ log và tiếp tục file còn lại. Nút Stop sẽ dừng cả các tiến trình con của job.
    """)
    code('''
    def run_audio_job(audio):
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        destination = OUTPUT / run_id
        progress = LOGS / f"{run_id}.progress.json"
        logfile = LOGS / f"{run_id}.log"
        command = [str(PY), "-m", "cg_pipeline.cli", "transcribe", str(audio),
                   "--models-dir", str(MODELS), "--output-dir", str(destination),
                   "--progress-file", str(progress)]
        last_message = None
        with logfile.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, env=child_env(), stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    if progress.is_file():
                        state = json.loads(progress.read_text())
                        message = state.get("message", state.get("stage"))
                        if message != last_message:
                            print(f"  {message}", flush=True)
                            last_message = message
                    time.sleep(2)
                if process.returncode:
                    print(logfile.read_text(errors="replace")[-5000:])
                    raise RuntimeError(f"Nhận dạng lỗi. Xem {destination} và {logfile}")
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise
        result = json.loads((destination / "transcript.json").read_text())
        print(f"  Hoàn thành: {len(result['segments'])} đoạn → {destination}")
        return {"audio": str(audio), "output": str(destination), "result": result}

    RUNS = []
    FAILURES = []
    for audio in AUDIO_FILES:
        print(f"\\nĐang xử lý: {audio.name}")
        try:
            RUNS.append(run_audio_job(audio))
        except Exception as error:
            FAILURES.append({"audio": str(audio), "error": str(error)})
            print(f"LỖI: {error}")
    print(f"\\nKết thúc: {len(RUNS)} file thành công, {len(FAILURES)} file lỗi.")
    if not RUNS:
        raise RuntimeError("Chưa có transcript thành công. Xem thông báo và log ở trên.")
    ''')
    md("""
    ## 8. Nghe từng đoạn bên trái, đọc text/timestamp bên phải

    Chọn file, nhánh transcript và số đoạn. Có thể đối chiếu kết quả gộp với từng nhánh ASR.
    Ô audio phát bản gốc tương ứng timestamp, không phải bản cân âm lượng.
    Các nhánh có cách chia đoạn khác nhau nên số đoạn không tương đương giữa các nhánh.
    """)
    code('''
    import ipywidgets as widgets

    BRANCHES = {
        "Kết quả cuối (gộp 4 transcript)": "transcript.json",
        "Cohere: cân âm lượng + phục hồi": "cohere-fallback.json",
        "Cohere: audio gốc 8 giây": "cohere/original8.json",
        "Cohere: audio cân âm lượng, beam 4": "cohere/dynamic-beam4.json",
        "Cohere: biên Pyannote": "cohere/continuous-speaker-12s.json",
        "Gipformer: 20 giây": "gipformer/gipformer-20s-modified_beam_search.json",
        "Gipformer: biên Pyannote": "gipformer/continuous-speaker-12s.json",
    }
    run_picker = widgets.Dropdown(
        options=[(f"{i+1}. {Path(r['audio']).name}", i) for i, r in enumerate(RUNS)],
        description="Audio:", layout=widgets.Layout(width="90%"))
    branch_picker = widgets.Dropdown(options=list(BRANCHES), description="Nhánh:",
                                     layout=widgets.Layout(width="90%"))
    segment_picker = widgets.Dropdown(description="Đoạn:", layout=widgets.Layout(width="90%"))
    preview = widgets.Output()

    def timestamp(seconds):
        ms = round(float(seconds) * 1000)
        hours, ms = divmod(ms, 3600000)
        minutes, ms = divmod(ms, 60000)
        seconds, ms = divmod(ms, 1000)
        return f"{hours:02}:{minutes:02}:{seconds:02}.{ms:03}"

    def selected_document():
        root = Path(RUNS[run_picker.value]["output"])
        return root, json.loads((root / BRANCHES[branch_picker.value]).read_text())

    def show_segment(change=None):
        with preview:
            preview.clear_output(wait=True)
            if segment_picker.value is None:
                return
            root, document = selected_document()
            segment = document["segments"][segment_picker.value]
            start, end = float(segment["start"]), float(segment["end"])
            if end <= start:
                print("Đoạn không có thời lượng audio.")
                return
            clip = subprocess.check_output([
                "ffmpeg", "-nostdin", "-v", "error", "-ss", str(start),
                "-i", str(root / "audio/original.wav"), "-t", str(end - start),
                "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"])
            encoded = base64.b64encode(clip).decode()
            text = html.escape(segment.get("text", ""))
            status = html.escape(segment.get("status", ""))
            display(HTML(
                '<div style="display:flex;gap:24px;align-items:flex-start;flex-wrap:wrap">'
                f'<div><audio controls src="data:audio/wav;base64,{encoded}"></audio></div>'
                f'<div style="flex:1;min-width:240px"><b>{timestamp(start)} → {timestamp(end)}</b>'
                f'<p style="white-space:pre-wrap;line-height:1.7">{text}</p><small>{status}</small></div></div>'
            ))

    def refresh_segments(change=None):
        _, document = selected_document()
        segments = document["segments"]
        segment_picker.options = [
            (f"{i+1:03d} | {timestamp(s['start'])} → {timestamp(s['end'])}", i)
            for i, s in enumerate(segments)]
        if segments:
            segment_picker.value = 0
        show_segment()

    run_picker.observe(refresh_segments, names="value")
    branch_picker.observe(refresh_segments, names="value")
    segment_picker.observe(show_segment, names="value")
    display(widgets.VBox([run_picker, branch_picker, segment_picker, preview]))
    refresh_segments()
    ''')
    md("""
    ## 9. Xem toàn bộ transcript cuối

    Dùng audio được chọn ở ô 8. Chạy lại ô này sau khi đổi file.
    """)
    code('''
    selected_run = RUNS[run_picker.value]
    rows = "".join(
        f"<tr><td>{i+1}</td><td>{timestamp(s['start'])}</td><td>{timestamp(s['end'])}</td>"
        f"<td>{html.escape(s['text'])}</td></tr>"
        for i, s in enumerate(selected_run["result"]["segments"]))
    display(HTML('<table style="text-align:left"><thead><tr><th>Đoạn</th><th>Bắt đầu</th>'
                 '<th>Kết thúc</th><th>Text</th></tr></thead><tbody>' + rows + '</tbody></table>'))
    ''')
    md("""
    ## 10. Tải kết quả về máy

    ZIP mặc định chỉ chứa transcript JSON/TXT/SRT, thông tin model/precision, lượt nói Pyannote,
    kế hoạch chia đoạn, kết quả từng nhánh và log. Không đưa trọng số model, token hoặc audio vào ZIP.
    """)
    code('''
    export_path = BASE / f"transcripts-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.zip"
    with zipfile.ZipFile(export_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for run_record in RUNS:
            root = Path(run_record["output"])
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix in {".json", ".txt", ".srt", ".log"}:
                    archive.write(path, str(Path(root.name) / path.relative_to(root)))
        for path in sorted(LOGS.glob("*")):
            if path.is_file() and path.suffix in {".log", ".json"}:
                archive.write(path, str(Path("logs") / path.name))
        archive.writestr("run-index.json", json.dumps(
            {"runs": [{"audio": r["audio"], "output": Path(r["output"]).name} for r in RUNS],
             "failures": FAILURES, "cohere_dtype_requested": COHERE_DTYPE,
             "notebook_payload_sha256": PAYLOAD_SHA256}, ensure_ascii=False, indent=2))
        archive.write(PROJECT / "COLAB_SOURCE_MANIFEST.json", "COLAB_SOURCE_MANIFEST.json")
        for filename in ("manifest.json", "gipformer-revision.json"):
            archive.write(MODELS / filename, "model-info/" + filename)
    print(f"Kết quả: {export_path} ({export_path.stat().st_size / 2**20:.2f} MiB)")
    files.download(str(export_path))
    ''')
    md("""
    ## 11. Tùy chọn: đo WER với ground truth

    Chỉ chạy khi có bản chép chuẩn **text thuần**, không kèm timestamp/tên người nói.
    Upload một file `.txt` cho audio đang chọn ở ô 8. Ground truth chỉ dùng **sau nhận dạng**,
    không tham gia chọn đoạn hoặc gộp transcript. Chuẩn hóa NFC, chữ thường, bỏ dấu câu/ký hiệu,
    gộp khoảng trắng; giữ dấu tiếng Việt và **không** chuyển chữ số thành chữ.
    WER tiếng Việt ở đây tách đơn vị theo khoảng trắng, cần cùng quy ước với bảng benchmark trước.
    """)
    code('''
    import unicodedata

    def normalize_for_wer(text):
        text = unicodedata.normalize("NFC", text.casefold())
        text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
        return " ".join(text.split())

    def word_error_rate(reference, hypothesis):
        ref, hyp = normalize_for_wer(reference).split(), normalize_for_wer(hypothesis).split()
        if not ref:
            raise ValueError("Ground truth rỗng sau chuẩn hóa.")
        previous = list(range(len(hyp) + 1))
        for i, word in enumerate(ref, 1):
            current = [i]
            for j, predicted in enumerate(hyp, 1):
                current.append(min(previous[j] + 1, current[j-1] + 1,
                                   previous[j-1] + (word != predicted)))
            previous = current
        return {"WER_percent": round(100 * previous[-1] / len(ref), 3),
                "word_errors": previous[-1], "reference_units": len(ref), "hypothesis_units": len(hyp)}

    gt_upload = files.upload()
    if len(gt_upload) != 1:
        raise ValueError("Chọn đúng một file ground truth .txt cho audio đang chọn.")
    gt_name, gt_bytes = next(iter(gt_upload.items()))
    if Path(gt_name).suffix.lower() != ".txt":
        raise ValueError("Ground truth phải là .txt UTF-8.")
    reference = gt_bytes.decode("utf-8-sig")
    root = Path(RUNS[run_picker.value]["output"])
    scores = {}
    for name, relative in BRANCHES.items():
        document = json.loads((root / relative).read_text())
        segments = sorted(document["segments"], key=lambda s: (s["start"], s["end"]))
        hypothesis = " ".join(s["text"] for s in segments).replace("[CẦN KIỂM TRA AUDIO]", "")
        scores[name] = word_error_rate(reference, hypothesis)
    for name, score in sorted(scores.items(), key=lambda item: item[1]["WER_percent"]):
        print(f"{score['WER_percent']:7.3f}% | {name}")
    (root / "wer-comparison.json").write_text(json.dumps(
        {"audio": RUNS[run_picker.value]["audio"], "ground_truth_file": Path(gt_name).name,
         "normalization": "NFC/casefold/no punctuation or symbols/whitespace tokens; no numeric expansion",
         "scores": scores}, ensure_ascii=False, indent=2), encoding="utf-8")
    del gt_upload, gt_bytes, reference
    print("Đã lưu wer-comparison.json. Chạy lại ô 10 để tải ZIP có bảng WER.")
    ''')
    md("""
    ## Lỗi thường gặp và giới hạn kiểm chứng

    - **403:** chấp nhận điều kiện Cohere/Pyannote bằng đúng tài khoản và cấp token read gated repos.
    - **CUDA unavailable/driver:** kiểm tra đã chọn NVIDIA GPU; xem phiên bản driver ở ô 1 và CUDA ở ô 3.
    - **Out of memory:** dừng job, kiểm tra không có tiến trình GPU khác; đổi sang GPU nhiều VRAM hơn.
      Pipeline không tự giảm beam hoặc đổi model vì việc đó làm thay cấu hình đối chiếu.
    - **T4:** Cohere dùng FP32; chưa có số đo VRAM/thời gian/WER trên T4.
      Đổi precision có thể làm transcript khác với máy BF16 trước đây.
    - **Audio có số người nói khác 3:** bản này vẫn giữ preset 3 người nói đã chọn; cần đổi cấu hình
      pipeline có chủ đích trước khi dùng để so sánh.
    - **Runtime bị ngắt:** tải lại notebook và model. Transcript đang xử lý có thể chưa hoàn tất;
      các giai đoạn không có cơ chế resume toàn bộ job. Hãy tải kết quả sau mỗi phiên.

    Notebook đã được kiểm tra cấu trúc, cú pháp và các luồng điều khiển bằng kiểm thử cục bộ.
    Đã nạp cả ba model bằng chính script ở ô 5 trên GPU RTX 4060 Laptop của máy phát triển:
    Cohere BF16/CUDA, Pyannote CUDA, Gipformer ONNX CPU. Chưa chạy phiên Google Colab thật
    hoặc suy luận audio mới trên Colab; kết quả này không xác nhận T4/FP32 hay WER.
    Không gán số WER cũ của cấu hình có Qwen cho pipeline này.

    Tài liệu: [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026),
    [Pyannote](https://huggingface.co/pyannote/speaker-diarization-community-1),
    [Gipformer](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt),
    [Colab FAQ](https://research.google.com/colaboratory/faq.html),
    [uv/Jupyter](https://docs.astral.sh/uv/guides/integration/jupyter/),
    [Colab Secrets](https://github.com/googlecolab/colabtools/blob/main/google/colab/userdata.py).
    """)
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": DESTINATION.name, "provenance": []},
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {DESTINATION}: {len(cells)} cells, {DESTINATION.stat().st_size} bytes")


if __name__ == "__main__":
    main()
