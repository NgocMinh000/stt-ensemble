"use strict";
const $ = (id) => document.getElementById(id);
let files = [],
  runs = [],
  current = null,
  result = null,
  reviews = {},
  activeAudio = null,
  generation = 0,
  toastTimer,
  runOptionsSignature = "";
const players = new Map();
const flagNames = {
  low_text_density: "Nội dung thưa, nên nghe lại",
  periodic_repetition: "Phát hiện lặp từ",
  generation_not_finished: "Chưa sinh xong",
  unexpected_script_for_vi: "Ký tự bất thường",
  empty_asr: "Không nhận dạng được",
  missing_prefix: "Có thể thiếu phần đầu, cần nghe lại",
  suspicious_repetition: "Lặp cụm ngắn, cần nghe lại",
};
const statusNames = {
  completed: "Hoàn tất",
  running: "Đang chạy",
  queued: "Đang chờ",
  failed: "Lỗi",
  cancelled: "Đã hủy",
  interrupted: "Bị gián đoạn",
};
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function time(value, ms = false) {
  let n = Math.round(value * (ms ? 1000 : 1));
  const divisor = ms ? 1000 : 1;
  const m = Math.floor(n / divisor / 60);
  const s = Math.floor(n / divisor) % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}${ms ? "." + String(n % 1000).padStart(3, "0") : ""}`;
}
function fold(text) {
  return String(text)
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[đĐ]/g, "d")
    .toLowerCase();
}
function notify(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 3500);
}
function showError(error) {
  $("error-banner").textContent = error.message || String(error);
  $("error-banner").hidden = false;
}
async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let data;
    try {
      data = await response.json();
    } catch {
      data = { detail: response.statusText };
    }
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  }
  return response.json();
}
const jsonOptions = (body, method = "POST") => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
function setOptions(select, options, selected) {
  select.replaceChildren(
    ...options.map(([value, label]) => {
      const option = el("option", "", label);
      option.value = value;
      return option;
    }),
  );
  if (selected !== undefined) select.value = selected;
}
function configFromForm() {
  return {file_id: $("file-select").value, name: $("run-name").value, pipeline: "cohere-gipformer"};
}
function applyConfig() {
  if (!current) return;
  const file = files.find(f => f.name === current.source_name);
  if (file) $("file-select").value = file.id;
  updateFileInfo();
  notify("Đã chọn lại audio với pipeline Cohere + Gipformer");
}
function updateFileInfo() {
  const file = files.find((f) => f.id === $("file-select").value);
  $("file-info").textContent = file
    ? `${file.duration ? time(file.duration) + " · " : ""}${(file.size / 1048576).toFixed(1)} MB`
    : "Thêm audio vào thư mục input hoặc tải lên.";
  $("run-button").disabled = !file;
}
async function loadFiles(selected) {
  files = await api("/api/files");
  const preferred = selected || $("file-select").value;
  setOptions(
    $("file-select"),
    files.map((f) => [f.id, f.name]),
    files.some((file) => file.id === preferred) ? preferred : files[0]?.id,
  );
  updateFileInfo();
}
function runLabel(run) {
  return `${run.name} · ${new Date(run.created_at).toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })} · ${statusNames[run.status] || run.status}`;
}
async function loadRuns() {
  runs = await api("/api/runs");
  const signature = JSON.stringify(runs.map((r) => [r.id, r.name, r.status]));
  if (signature !== runOptionsSignature) {
    setOptions(
      $("run-select"),
      runs.map((r) => [r.id, runLabel(r)]),
      current?.id || runs[0]?.id,
    );
    runOptionsSignature = signature;
  }
}
function stopAudio() {
  if (activeAudio) activeAudio.pause();
  players.forEach((audio) => {
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
  });
  players.clear();
  activeAudio = null;
}
function renderConfig() {
  $("run-config").replaceChildren(...["Cohere + Gipformer · 3 bản chép", "Pyannote · 1–5 người", "Bỏ đoạn im lặng"].map(t => el("span", "tag", t)));
}
function renderJob() {
  if (!current) return;
  const busy = ["running", "queued"].includes(current.status);
  $("job-status").hidden = !busy;
  $("cancel-job").disabled = !busy;
  const p = current.progress || {};
  const labels = {
    decode: "Đang giải mã audio",
    vad: "Pyannote đang tìm vùng giọng nói",
    diarization: "Pyannote đang phân người nói",
    asr: "Cohere đang nhận dạng",
    completed: "Đang lưu kết quả",
  };
  $("job-label").textContent =
    current.status === "queued"
      ? "Đang chờ lượt xử lý"
      : p.message || labels[p.stage] || "Đang nạp pipeline";
  $("job-detail").textContent = p.total
    ? `${p.completed || 0} / ${p.total} đoạn đã nhận dạng`
    : "Mỗi lần chỉ chạy một pipeline trên GPU.";
  if (p.total) {
    $("job-progress").max = p.total;
    $("job-progress").value = p.completed || 0;
  } else $("job-progress").removeAttribute("value");
  if (current.error) showError(new Error(current.error));
}
async function selectRun(id) {
  const token = ++generation;
  stopAudio();
  $("full-audio").pause();
  $("error-banner").hidden = true;
  result = null;
  reviews = {};
  $("source-player").hidden = true;
  $("timing-notice").hidden = true;
  $("result-footnote").textContent = "Đang chờ kết quả của lần thử này";
  current = runs.find((r) => r.id === id) || (await api(`/api/runs/${id}`));
  $("run-select").value = id;
  renderConfig();
  renderJob();
  $("results").replaceChildren(
    el(
      "div",
      "no-matches",
      current.status === "completed"
        ? "Đang tải audio và bản chép…"
        : "Kết quả sẽ xuất hiện khi xử lý xong.",
    ),
  );
  $("segment-count").textContent = "Chưa có kết quả";
  $("warning-shortcut").hidden = true;
  document.querySelectorAll("[data-format]").forEach((a) => {
    a.removeAttribute("href");
    a.setAttribute("aria-disabled", "true");
  });
  if (current.status !== "completed") return;
  try {
    const [data, marks] = await Promise.all([
      api(`/api/runs/${id}/result`),
      api(`/api/runs/${id}/reviews`),
    ]);
    if (token !== generation) return;
    result = data;
    $("timing-notice").hidden = !data.timestamp_method;
    reviews = marks;
    $("source-name").textContent = current.source_name;
    $("source-meta").textContent =
      `${time(data.duration)} · ${data.segments.length} đoạn · ${current.imported ? "Kết quả đã lưu" : "Lần thử mới"}`;
    $("source-player").hidden = false;
    $("full-audio").src = `/api/runs/${id}/audio`;
    $("search").value = "";
    $("only-warnings").checked = false;
    document.querySelectorAll("[data-format]").forEach((a) => {
      a.href = `/api/runs/${id}/download/${a.dataset.format}`;
      a.removeAttribute("aria-disabled");
    });
    const timing = data.processing?.timings_seconds?.total;
    $("result-footnote").textContent =
      `${timing ? `Xử lý ${timing.toFixed(1)} giây · ` : ""}${data.timestamp_method ? "Timestamp ước lượng theo đoạn" : "Timestamp trên audio gốc"}`;
    renderResults();
  } catch (error) {
    if (token === generation) showError(error);
  }
}
function needsReview(segment, index) {
  return (
    segment.status === "needs_review" ||
    segment.quality_flags?.length ||
    reviews[index]?.decision === "issue"
  );
}
function waveform(peaks) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 400 48");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const max = Math.max(...peaks, 0.02);
  peaks.forEach((value, i) => {
    const line = document.createElementNS(ns, "line");
    const h = Math.max(1, (value / max) * 40);
    line.setAttribute("x1", i * 4 + 2);
    line.setAttribute("x2", i * 4 + 2);
    line.setAttribute("y1", 24 - h / 2);
    line.setAttribute("y2", 24 + h / 2);
    line.setAttribute("stroke", "currentColor");
    line.setAttribute("stroke-width", "2");
    line.setAttribute("opacity", ".7");
    svg.append(line);
  });
  return svg;
}
function createRow(segment, index) {
  const runId = current.id;
  const row = el(
    "article",
    "segment-row" + (needsReview(segment, index) ? " has-warning" : ""),
  );
  row.id = `segment-${index}`;
  row.setAttribute(
    "aria-label",
    `Đoạn ${index + 1}, ${time(segment.start)} đến ${time(segment.end)}`,
  );
  const panel = el("div", "clip-panel");
  const header = el("div", "clip-header");
  header.append(
    el("span", "", `Đoạn ${String(index + 1)}`),
    el(
      "span",
      "clip-duration",
      `${(segment.end - segment.start).toFixed(2)} giây`,
    ),
  );
  const wave = el("button", "waveform");
  wave.type = "button";
  wave.setAttribute("aria-label", `Nghe hoặc tua đoạn ${index + 1}`);
  wave.append(waveform(segment.waveform || []));
  const axis = el("div", "wave-axis");
  axis.append(
    el("span", "", time(segment.start, true)),
    el("span", "", time(segment.end, true)),
  );
  const controls = el("div", "clip-controls");
  const play = el("button", "play-button", "▶");
  play.type = "button";
  play.setAttribute("aria-label", `Phát đoạn ${index + 1}`);
  const timer = el(
    "span",
    "clip-time",
    `00:00 / ${time(segment.end - segment.start)}`,
  );
  const origin = el("button", "clip-origin", "Audio gốc ↗");
  origin.type = "button";
  origin.onclick = () => playOriginal(segment.start);
  controls.append(play, timer, origin);
  panel.append(header, wave, axis, controls);
  let audio;
  function getAudio() {
    if (audio) return audio;
    audio = new Audio(`/api/runs/${runId}/clips/${index}.wav`);
    audio.preload = "none";
    audio.playbackRate = Number($("playback-speed").value);
    players.set(index, audio);
    audio.onplay = () => {
      if (activeAudio && activeAudio !== audio) activeAudio.pause();
      activeAudio = audio;
      row.classList.add("playing");
      play.textContent = "Ⅱ";
      play.setAttribute("aria-label", `Tạm dừng đoạn ${index + 1}`);
    };
    audio.onpause = () => {
      row.classList.remove("playing");
      play.textContent = "▶";
      play.setAttribute("aria-label", `Phát đoạn ${index + 1}`);
    };
    audio.onended = audio.onpause;
    audio.ontimeupdate = () => {
      wave.style.setProperty(
        "--played",
        `${Math.min(100, (audio.currentTime / (segment.end - segment.start)) * 100)}%`,
      );
      timer.textContent = `${time(audio.currentTime)} / ${time(segment.end - segment.start)}`;
    };
    audio.onerror = () => notify("Không tải được đoạn audio. Hãy thử lại.");
    return audio;
  }
  play.onclick = async () => {
    const a = getAudio();
    try {
      if (a.paused) await a.play();
      else a.pause();
    } catch (error) {
      notify(error.message);
    }
  };
  wave.onclick = async (event) => {
    const a = getAudio();
    const fraction = Math.max(
      0,
      Math.min(
        1,
        (event.clientX - wave.getBoundingClientRect().left) / wave.clientWidth,
      ),
    );
    const seek = () => {
      a.currentTime = fraction * (segment.end - segment.start);
      a.play().catch((e) => notify(e.message));
    };
    if (a.readyState >= 1) seek();
    else {
      a.addEventListener("loadedmetadata", seek, { once: true });
      a.load();
    }
  };
  const transcript = el("div", "transcript");
  const meta = el("div", "segment-meta");
  const stamp = el(
    "button",
    "timestamp",
    `${time(segment.start, true)} → ${time(segment.end, true)}`,
  );
  stamp.onclick = () => playOriginal(segment.start);
  meta.append(stamp);
  transcript.append(meta, el("p", "segment-text", segment.text));
  if (segment.candidates?.length) {
    const compare = el("div", "candidates");
    segment.candidates.forEach((c) => {
      const line = el("p", "candidate");
      line.append(el("span", "candidate-label", c.label));
      // Number of other candidates that do not have this word here.
      const others = segment.candidates.length - 1;
      c.words.forEach(([word, disagree]) => {
        const style =
          !disagree ? "" : disagree >= others ? "word-diff" : "word-diff-partial";
        line.append(" ", el("span", style, word));
      });
      compare.append(line);
    });
    transcript.append(compare);
  }
  if (segment.quality_flags?.length) {
    const flags = el("div", "quality-flags");
    segment.quality_flags.forEach((f) =>
      flags.append(el("span", "quality-flag", flagNames[f] || f)),
    );
    transcript.append(flags);
  }
  const actions = el("div", "review-actions");
  const okay = el("button", "", "Đã nghe");
  const issue = el("button", "issue", "Cần sửa");
  const noteButton = el(
    "button",
    "note-trigger",
    reviews[index]?.note ? "Ghi chú đã lưu" : "＋ Ghi chú",
  );
  const note = el("textarea", "review-note");
  note.placeholder = "Ghi từ bị thiếu hoặc nhận dạng sai…";
  note.setAttribute("aria-label", `Ghi chú đoạn ${index + 1}`);
  note.maxLength = 2000;
  note.value = reviews[index]?.note || "";
  note.hidden = true;
  const refresh = () => {
    okay.setAttribute(
      "aria-pressed",
      reviews[index]?.decision === "ok" ? "true" : "false",
    );
    issue.setAttribute(
      "aria-pressed",
      reviews[index]?.decision === "issue" ? "true" : "false",
    );
  };
  refresh();
  async function save(decision) {
    try {
      reviews[index] = await api(
        `/api/runs/${runId}/reviews/${index}`,
        jsonOptions({ decision, note: note.value }, "PUT"),
      );
      refresh();
      updateCounts();
      noteButton.textContent = note.value ? "Ghi chú đã lưu" : "＋ Ghi chú";
      notify("Đã lưu đánh giá");
    } catch (e) {
      showError(e);
    }
  }
  okay.onclick = () =>
    save(reviews[index]?.decision === "ok" ? "unreviewed" : "ok");
  issue.onclick = () =>
    save(reviews[index]?.decision === "issue" ? "unreviewed" : "issue");
  noteButton.onclick = () => {
    note.hidden = !note.hidden;
    if (!note.hidden) note.focus();
  };
  note.onchange = () => save(reviews[index]?.decision || "unreviewed");
  actions.append(okay, issue, noteButton);
  transcript.append(actions, note);
  if (segment.asr_attempts?.length) {
    const audit = el("details", "audit");
    audit.append(
      el(
        "summary",
        "",
        `Chi tiết nhận dạng · ${segment.asr_attempts.length} lần sinh`,
      ),
    );
    audit.addEventListener("toggle", () => {
      if (audit.open && !audit.querySelector("pre"))
        audit.append(
          el(
            "pre",
            "",
            JSON.stringify(
              {
                quality_flags: segment.quality_flags,
                asr_parts: segment.asr_parts,
                asr_attempts: segment.asr_attempts,
              },
              null,
              2,
            ),
          ),
        );
    });
    transcript.append(audit);
  }
  row.append(panel, transcript);
  return row;
}
function updateCounts() {
  if (!result) return;
  const n = result.segments.filter((s, i) => needsReview(s, i)).length;
  $("warning-shortcut").hidden = !n;
  $("warning-shortcut").textContent = `${n} đoạn cần kiểm tra`;
  $("review-count").textContent =
    `${Object.values(reviews).filter((r) => r.decision === "ok").length} đã nghe`;
}
function renderResults() {
  if (!result) return;
  stopAudio();
  const search = fold($("search").value),
    only = $("only-warnings").checked;
  const matching = result.segments
    .map((segment, index) => ({ segment, index }))
    .filter(
      ({ segment, index }) =>
        (!search || fold(segment.text).includes(search)) &&
        (!only || needsReview(segment, index)),
    );
  $("segment-count").textContent =
    `${matching.length}${matching.length === result.segments.length ? "" : ` / ${result.segments.length}`} đoạn`;
  updateCounts();
  const fragment = document.createDocumentFragment();
  matching.forEach(({ segment, index }) =>
    fragment.append(createRow(segment, index)),
  );
  if (!matching.length)
    fragment.append(
      el(
        "div",
        "no-matches",
        result.segments.length
          ? "Không có đoạn khớp bộ lọc."
          : "Không phát hiện được vùng giọng nói trong audio.",
      ),
    );
  $("results").replaceChildren(fragment);
}
async function playOriginal(start) {
  const audio = $("full-audio");
  if (activeAudio && activeAudio !== audio) activeAudio.pause();
  activeAudio = audio;
  audio.playbackRate = Number($("playback-speed").value);
  audio.currentTime = start;
  try {
    await audio.play();
    $("source-player").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (e) {
    notify(e.message);
  }
}
$("file-select").onchange = updateFileInfo;
$("reuse").onclick = applyConfig;
$("run-select").onchange = () =>
  selectRun($("run-select").value).catch(showError);
["search", "only-warnings"].forEach((id) =>
  $(id).addEventListener(id === "search" ? "input" : "change", renderResults),
);
$("playback-speed").onchange = () => {
  const speed = Number($("playback-speed").value);
  players.forEach((a) => (a.playbackRate = speed));
  $("full-audio").playbackRate = speed;
};
$("full-audio").onplay = () => {
  if (activeAudio && activeAudio !== $("full-audio")) activeAudio.pause();
  activeAudio = $("full-audio");
};
$("warning-shortcut").onclick = () => {
  $("only-warnings").checked = !$("only-warnings").checked;
  renderResults();
};
$("mobile-settings").onclick = () => {
  $("sidebar").classList.add("open");
  $("mobile-settings").setAttribute("aria-expanded", "true");
};
$("close-settings").onclick = () => {
  $("sidebar").classList.remove("open");
  $("mobile-settings").setAttribute("aria-expanded", "false");
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") $("close-settings").click();
});
$("upload").onchange = async () => {
  const file = $("upload").files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  $("run-button").disabled = true;
  notify("Đang thêm file…");
  try {
    const item = await api("/api/files", { method: "POST", body: data });
    await loadFiles(item.id);
    notify("Đã thêm audio vào thư mục input");
  } catch (e) {
    showError(e);
    updateFileInfo();
  }
  $("upload").value = "";
};
$("run-form").onsubmit = async (event) => {
  event.preventDefault();
  $("run-button").disabled = true;
  $("error-banner").hidden = true;
  try {
    const run = await api("/api/runs", jsonOptions(configFromForm()));
    await loadRuns();
    await selectRun(run.id);
    $("close-settings").click();
    notify("Đã tạo lần thử mới");
  } catch (e) {
    showError(e);
  } finally {
    updateFileInfo();
  }
};
$("cancel-job").onclick = async () => {
  try {
    current = await api(`/api/runs/${current.id}/cancel`, { method: "POST" });
    renderJob();
    await loadRuns();
    notify("Đã hủy lần chạy");
  } catch (e) {
    showError(e);
  }
};
async function poll() {
  try {
    const previous = current?.status;
    await loadRuns();
    if (current) {
      const updated = runs.find((r) => r.id === current.id);
      if (updated) {
        current = updated;
        renderJob();
        if (previous !== updated.status && updated.status === "completed")
          await selectRun(updated.id);
      }
    }
  } catch {}
  setTimeout(poll, 1800);
}
async function init() {
  try {
    const status = await api("/api/status");
    $("connection").textContent = "Ubuntu · Cục bộ";
    $("gpu-name").textContent = status.gpu || "CPU · không có CUDA";
    await loadFiles();
    await loadRuns();
    if (runs.length) await selectRun(runs[0].id);
    else $("reuse").disabled = true;
    poll();
  } catch (e) {
    $("connection").textContent = "Mất kết nối";
    showError(e);
  }
}
window.addEventListener("focus", () => loadFiles().catch(showError));
init();
