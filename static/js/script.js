// script.js — v2
// Perubahan: tampilkan top-3 prediksi, peringatan low confidence,
//            perbaikan render rekomendasi, integrasi history DB

const fileInput = document.getElementById("fileInput");
const form = document.getElementById("uploadForm");
const loadingEl = document.getElementById("loading");
const resultArea = document.getElementById("resultArea");
const warningArea = document.getElementById("warningArea");
const fileLabel = document.getElementById("file-label");
const dropZone = document.getElementById("drop-zone");

// ── Drag & Drop ───────────────────────────────────────────────
dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () =>
  dropZone.classList.remove("drag-over"),
);
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) {
    fileInput.files = e.dataTransfer.files;
    fileLabel.innerText = file.name;
    showImagePreviewSmall(file);
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    fileLabel.innerText = fileInput.files[0].name;
    showImagePreviewSmall(fileInput.files[0]);
  }
});

function showImagePreviewSmall(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    let previewEl = document.getElementById("drop-preview");
    if (!previewEl) {
      previewEl = document.createElement("img");
      previewEl.id = "drop-preview";
      previewEl.style.cssText =
        "max-height:80px;border-radius:8px;margin-top:8px;opacity:.8";
      dropZone.appendChild(previewEl);
    }
    previewEl.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

// ── Submit Form ───────────────────────────────────────────────
form.onsubmit = async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    alert("Pilih file gambar terlebih dahulu!");
    return;
  }

  // Reset UI
  loadingEl.classList.remove("hidden");
  resultArea.classList.add("hidden");
  warningArea.classList.add("hidden");
  warningArea.innerHTML = "";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (data.warning) {
      // ── Tampilkan peringatan objek asing ──────────────────
      warningArea.innerHTML = `
        <div class="glass border border-yellow-500/30 rounded-2xl p-5 text-center">
          <div class="text-yellow-400 text-3xl mb-3">⚠️</div>
          <h3 class="text-yellow-400 font-bold text-lg mb-2">Peringatan Kualitas Gambar</h3>
          <p class="text-gray-400 text-sm">${data.message}</p>
          <button onclick="resetAnalysis()"
            class="mt-4 px-6 py-2 border border-yellow-500/50 rounded-xl
                   text-yellow-400 text-sm hover:bg-yellow-500/10 transition">
            Coba Gambar Lain
          </button>
        </div>`;
      warningArea.classList.remove("hidden");
      return;
    }

    if (data.error) {
      warningArea.innerHTML = `
        <div class="glass border border-red-500/30 rounded-2xl p-5 text-center">
          <p class="text-red-400">${data.error}</p>
          <button onclick="resetAnalysis()"
            class="mt-4 px-6 py-2 border border-red-500/50 rounded-xl
                   text-red-400 text-sm hover:bg-red-500/10 transition">
            Coba Lagi
          </button>
        </div>`;
      warningArea.classList.remove("hidden");
      return;
    }

    if (data.success) {
      renderResult(data);
      await saveResultToDB({
        prediction: data.prediction,
        confidence: data.confidence,
        severity: data.severity,
        image_url: data.image_url,
      });
      renderHistoryTable();
    }
  } catch (err) {
    warningArea.innerHTML = `
      <div class="glass border border-red-500/30 rounded-2xl p-5 text-center">
        <p class="text-red-400">Gagal menghubungi server. Pastikan Flask berjalan.</p>
      </div>`;
    warningArea.classList.remove("hidden");
    console.error(err);
  } finally {
    loadingEl.classList.add("hidden");
  }
};

// ── Render Hasil Prediksi ─────────────────────────────────────
function renderResult(data) {
  // Gambar
  document.getElementById("previewImage").src = data.image_url;

  // Nama penyakit
  document.getElementById("predictionResult").innerText = data.prediction;

  // Confidence bar
  const conf = data.confidence.toFixed(1);
  document.getElementById("confidenceValue").innerText = conf + "%";
  document.getElementById("confidenceFill").style.width =
    Math.min(data.confidence, 100) + "%";

  // Badge akurasi
  const badge = document.getElementById("accuracyBadge");
  badge.innerText = data.accuracy_status;
  const badgeColors = {
    "Sangat Tinggi": "bg-emerald-500/20 text-emerald-400",
    Tinggi: "bg-blue-500/20 text-blue-400",
    Cukup: "bg-yellow-500/20 text-yellow-400",
    Rendah: "bg-red-500/20 text-red-400",
  };
  badge.className = `text-[10px] font-bold px-2 py-0.5 rounded uppercase tracking-widest ${badgeColors[data.accuracy_status] || ""}`;

  // Peringatan confidence rendah
  const lowConfWarn = document.getElementById("lowConfidenceWarning");
  if (lowConfWarn) {
    lowConfWarn.classList.toggle("hidden", !data.low_confidence);
  }

  // System accuracy
  const sysAcc = document.getElementById("systemAccuracy");
  if (sysAcc && data.system_accuracy != null) {
    sysAcc.innerText = data.system_accuracy;
  }

  // Rekomendasi
  const rec = data.recommendations || {};
  const diseaseInfo = rec.disease_info || {};
  const treatment = rec.treatment || {};

  document.getElementById("cause").innerText = diseaseInfo.pathogen || "--";
  document.getElementById("shortTerm").innerText = treatment.short || "--";
  document.getElementById("longTerm").innerText = treatment.long || "--";

  const notes = document.getElementById("treatmentNotes");
  if (notes) notes.innerText = treatment.note || "";

  // Severity bar
  const sev = data.severity || {};
  document.getElementById("severityLevel").innerText = sev.level || "--";
  document.getElementById("severityPercentage").innerText =
    (sev.percentage || 0) + "%";
  const sBar = document.getElementById("severityBar");
  sBar.style.width = Math.min(sev.percentage || 0, 100) + "%";
  sBar.style.backgroundColor = sev.color || "#10b981";

  // Urgent action badge
  const urgentEl = document.getElementById("urgentAction");
  if (urgentEl) {
    urgentEl.classList.toggle("hidden", !sev.needs_immediate_action);
  }

  // Top-3 alternatif prediksi
  renderTop3(data.top3 || []);

  // Tampilkan area hasil
  resultArea.classList.remove("hidden");
  resultArea.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderTop3(top3) {
  const container = document.getElementById("top3Container");
  if (!container || !top3.length) return;

  container.innerHTML = top3
    .map((item, idx) => {
      const isTop = idx === 0;
      const barW = item.probability.toFixed(1);
      return `
      <div class="flex items-center gap-3 py-2 ${isTop ? "" : "opacity-60"}">
        <span class="text-xs w-5 text-gray-500">${idx + 1}.</span>
        <div class="flex-1">
          <div class="flex justify-between text-xs mb-1">
            <span class="${isTop ? "text-white font-semibold" : "text-gray-400"}">${item.disease}</span>
            <span class="text-emerald-400">${barW}%</span>
          </div>
          <div class="h-1 bg-gray-700 rounded-full overflow-hidden">
            <div class="h-full rounded-full transition-all duration-500"
                 style="width:${barW}%;background:${isTop ? "#10b981" : "#374151"}"></div>
          </div>
        </div>
      </div>`;
    })
    .join("");
}

// ── Reset ─────────────────────────────────────────────────────
function resetAnalysis() {
  form.classList.remove("hidden");
  resultArea.classList.add("hidden");
  warningArea.classList.add("hidden");
  warningArea.innerHTML = "";
  fileInput.value = "";
  fileLabel.innerText = "Pilih atau Drag sampel daun di sini";
  const prev = document.getElementById("drop-preview");
  if (prev) prev.remove();
}

// ── History Table ─────────────────────────────────────────────
async function renderHistoryTable() {
  const tbody = document.getElementById("historyTableBody");
  if (!tbody) return;

  const history = await getAllHistory();
  if (!history.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="5" class="py-8 text-center text-gray-600 text-sm">
          Belum ada riwayat analisis
        </td>
      </tr>`;
    return;
  }

  tbody.innerHTML = history
    .slice(0, 20)
    .map((item) => {
      const sev = item.severity || {};
      const sevBg = sev.color || "#6b7280";
      const date = item.dateString || "-";
      const imgSrc = item.image_url || "";

      return `
      <tr class="border-b border-white/5 hover:bg-white/5 transition">
        <td class="py-3 px-2 sm:px-4 text-gray-500 text-xs whitespace-nowrap">${date}</td>
        <td class="py-3 px-2 sm:px-4">
          ${
            imgSrc
              ? `<img src="${imgSrc}" class="w-10 h-10 object-cover rounded-lg" alt="thumb">`
              : '<div class="w-10 h-10 bg-gray-700 rounded-lg"></div>'
          }
        </td>
        <td class="py-3 px-2 sm:px-4">
          <span class="font-semibold text-white text-xs">${item.prediction || "-"}</span>
          <div class="text-gray-500 text-[10px]">${(item.confidence || 0).toFixed(1)}% confidence</div>
        </td>
        <td class="py-3 px-2 sm:px-4 hidden sm:table-cell">
          <span class="text-xs px-2 py-1 rounded-full font-semibold"
                style="background:${sevBg}22;color:${sevBg}">
            ${sev.level || "-"} (${sev.percentage || 0}%)
          </span>
        </td>
        <td class="py-3 px-2 sm:px-4">
          <button onclick="showHistoryDetail(${item.timestamp})"
            class="text-xs text-emerald-500 hover:text-emerald-400 transition">
            Detail
          </button>
        </td>
      </tr>`;
    })
    .join("");
}

function showHistoryDetail(timestamp) {
  // Placeholder — bisa dikembangkan ke modal
  console.log("Show detail for timestamp:", timestamp);
}

// ── Manual Retrain ────────────────────────────────────────────
async function startManualRetrain() {
  if (
    !confirm("Mulai training ulang model? Proses ini berjalan di background.")
  )
    return;
  try {
    const res = await fetch("/manual_retrain", { method: "POST" });
    const data = await res.json();
    alert(data.message || "Training dimulai.");
  } catch {
    alert("Gagal memulai training ulang.");
  }
}

// ── Init ──────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", async () => {
  await renderHistoryTable();

  // Tampilkan model info di badge
  try {
    const res = await fetch("/model_info");
    const info = await res.json();
    const sysAcc = document.getElementById("systemAccuracy");
    if (sysAcc && info.system_accuracy != null) {
      sysAcc.innerText = info.system_accuracy;
    }
  } catch {
    /* model_info endpoint opsional */
  }
});
