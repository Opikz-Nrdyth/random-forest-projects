// ==================== DEKLARASI VARIABEL GLOBAL ====================
const fileInput = document.getElementById("fileInput");
const fileLabel = document.getElementById("file-label");
const dropZone = document.getElementById("drop-zone");
const form = document.getElementById("uploadForm");
const loadingEl = document.getElementById("loading");
const resultArea = document.getElementById("resultArea");
const warningArea = document.getElementById("warningArea");

// ==================== DRAG & DROP FUNCTIONALITY ====================
dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const files = e.dataTransfer.files;
  if (files.length > 0) {
    fileInput.files = files;
    updateFileLabel(files[0].name);
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    updateFileLabel(fileInput.files[0].name);
  }
});

function updateFileLabel(filename) {
  fileLabel.innerHTML = `<i class="fas fa-check-circle text-emerald-500 mr-2"></i>${filename}`;
}

// ==================== FUNGSI UTAMA ANALISIS ====================
form.onsubmit = async (e) => {
  e.preventDefault();

  // Validasi file
  const file = fileInput.files[0];
  if (!file) {
    showError("Silakan pilih file terlebih dahulu!");
    return;
  }

  // Validasi tipe file
  const allowedTypes = ["image/jpeg", "image/jpg"];
  if (!allowedTypes.includes(file.type)) {
    showError("Format file tidak didukung. Gunakan JPG, JPEG.");
    return;
  }

  // Validasi ukuran file (max 10MB)
  if (file.size > 10 * 1024 * 1024) {
    showError("Ukuran file terlalu besar. Maksimal 10MB.");
    return;
  }

  // Tampilkan loading, sembunyikan area lain
  loadingEl.classList.remove("hidden");
  resultArea.classList.add("hidden");
  warningArea.classList.add("hidden");

  const formData = new FormData();
  formData.append("file", file);

  try {
    console.log("Sending request to /predict...");

    const res = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    console.log("Response status:", res.status);

    // Cek response type
    const contentType = res.headers.get("content-type");
    if (!contentType || !contentType.includes("application/json")) {
      // Jika bukan JSON, ambil text untuk debugging
      const text = await res.text();
      console.error("Non-JSON response:", text.substring(0, 200));
      throw new Error(
        "Server mengembalikan response yang tidak valid. Kemungkinan terjadi error di server.",
      );
    }

    const data = await res.json();
    console.log("Response data:", data);

    if (data.success) {
      form.classList.add("hidden");
      await saveResultToDB(data);

      updateResultDisplay(data);
    }

    // Cek jika ada error dari server
    if (data.error) {
      throw new Error(data.error);
    }

    // Cek jika ada warning (object asing)
    if (data.warning) {
      showWarning(data);
      loadingEl.classList.add("hidden");
      return;
    }

    // Cek jika success
    if (data.success === false) {
      throw new Error("Prediksi gagal");
    }

    updateResultDisplay(data);
  } catch (err) {
    console.error("Error detail:", err);
    showError("Error analisis: " + err.message);
  } finally {
    loadingEl.classList.add("hidden");
  }
};

// ==================== FUNGSI MENAMPILKAN ERROR ====================
function showError(message) {
  warningArea.innerHTML = `
      <div class="flex items-start gap-4 p-6 bg-red-500/10 border border-red-500/30 rounded-2xl">
        <div class="text-4xl">❌</div>
        <div class="flex-1">
          <h3 class="text-xl font-bold text-red-400 mb-2">Error</h3>
          <p class="text-gray-400 text-sm">${message}</p>
          <button onclick="resetAnalysis()" class="mt-4 bg-red-500/20 text-red-400 px-4 py-2 rounded-xl hover:bg-red-500/30 transition">
            Coba Lagi
          </button>
        </div>
      </div>
    `;
  warningArea.classList.remove("hidden");
}

// ==================== FUNGSI MENAMPILKAN WARNING ====================
function showWarning(data) {
  // Format details dengan lebih rapi
  let detailsHtml = "";
  if (data.details) {
    if (data.details.message) {
      detailsHtml = `<p class="text-gray-400 text-sm mt-2">${data.details.message}</p>`;
    } else if (data.details.type === "hand") {
      detailsHtml = `<p class="text-gray-400 text-sm mt-2">Tangan terdeteksi dalam gambar (${data.details.skin_percentage || "0%"} area).</p>`;
    } else {
      detailsHtml = `<p class="text-gray-400 text-sm mt-2">${JSON.stringify(data.details)}</p>`;
    }
  }

  warningArea.innerHTML = `
      <div class="flex items-start gap-4 p-6 bg-yellow-500/10 border border-yellow-500/30 rounded-2xl">
        <div class="text-4xl">⚠️</div>
        <div class="flex-1">
          <h3 class="text-xl font-bold text-yellow-400 mb-2">${data.message || "Terjadi kesalahan"}</h3>
          ${detailsHtml}
          <button onclick="resetAnalysis()" class="mt-4 bg-yellow-500/20 text-yellow-400 px-4 py-2 rounded-xl hover:bg-yellow-500/30 transition">
            Upload Ulang
          </button>
        </div>
      </div>
    `;
  warningArea.classList.remove("hidden");
}

// ==================== FUNGSI UPDATE HASIL ====================
function updateResultDisplay(data) {
  try {
    renderHistoryTable();
    const systemAccEl = document.getElementById("systemAccuracy");
    if (systemAccEl && data.system_accuracy) {
      systemAccEl.innerText = data.system_accuracy;
    }

    // Update confidence
    const confidence = data.confidence || 0;
    document.getElementById("confidenceValue").innerText =
      confidence.toFixed(1) + "%";
    document.getElementById("confidenceFill").style.width = confidence + "%";

    const badge = document.getElementById("accuracyBadge");
    badge.innerText = `Akurasi: ${data.accuracy_status}`;

    if (data.accuracy_status === "Rendah") {
      badge.className =
        "text-[10px] font-bold px-2 py-0.5 rounded uppercase bg-red-500/20 text-red-400";
    } else {
      badge.className =
        "text-[10px] font-bold px-2 py-0.5 rounded uppercase bg-emerald-500/20 text-emerald-400";
    }

    const systemInfo = document.querySelector(
      ".terminal-line span.text-gray-500",
    );
    if (systemInfo)
      systemInfo.innerText = `Intelligence Level: ${data.system_accuracy}% | Ready for analysis...`;

    // Update severity
    if (data.severity) {
      document.getElementById("severityLevel").innerText =
        data.severity.level || "Tidak diketahui";
      document.getElementById("severityBar").style.width =
        (data.severity.percentage || 0) + "%";
      document.getElementById("severityBar").style.backgroundColor =
        data.severity.color || "#10b981";
      document.getElementById("severityPercentage").innerText =
        (data.severity.percentage || 0) + "%";
    }

    // Update prediction
    document.getElementById("predictionResult").innerText =
      data.prediction || "Tidak diketahui";

    // Update image
    if (data.image_url) {
      document.getElementById("previewImage").src = data.image_url;
    }

    // Update recommendations
    if (data.recommendations) {
      const diseaseInfo = data.recommendations.disease_info || {};
      const treatment = data.recommendations.treatment || {};

      document.getElementById("cause").innerText =
        diseaseInfo.pathogen || "Informasi tidak tersedia";
      document.getElementById("shortTerm").innerText =
        treatment.short || "Informasi tidak tersedia";
      document.getElementById("longTerm").innerText =
        treatment.long || "Informasi tidak tersedia";

      const notesDiv = document.getElementById("treatmentNotes");
      if (notesDiv && treatment.note) {
        notesDiv.innerText = treatment.note;
      }
    }

    // Warning jika perlu
    if (data.severity?.needs_immediate_action) {
      showActionWarning(data.severity.level);
    }

    const oldConfirmation = document.getElementById("confirmationArea");
    if (oldConfirmation) oldConfirmation.remove();

    const confirmationHTML = `
        <div id="confirmationArea" class="mt-6 p-4 glass rounded-2xl border border-yellow-500/30 animate__animated animate__fadeIn">
            <p class="text-sm text-yellow-400 mb-4 text-center">Apakah hasil deteksi ini akurat & layak jadi bahan ajar AI?</p>
            <div class="flex gap-4">
                <button onclick="confirmData('${data.image_url}', '${data.prediction}')" class="flex-1 bg-emerald-600 py-2 rounded-xl text-xs font-bold uppercase">Ya, Masukkan Dataset</button>
                <button onclick="resetAnalysis()" class="flex-1 bg-gray-700 py-2 rounded-xl text-xs font-bold uppercase">Tidak</button>
            </div>
        </div>
    `;
    resultArea.insertAdjacentHTML("beforeend", confirmationHTML);

    resultArea.classList.remove("hidden");
  } catch (err) {
    console.error("Error updating display:", err);
    showError("Gagal menampilkan hasil analisis");
  }
}

// ==================== FUNGSI TAMBAHAN ====================
function showActionWarning(severity) {
  const oldWarning = document.querySelector(".action-warning");
  if (oldWarning) oldWarning.remove();

  const actionDiv = document.createElement("div");
  actionDiv.className =
    "action-warning mt-4 p-4 bg-yellow-500/10 border border-yellow-500/30 rounded-xl";
  actionDiv.innerHTML = `
      <div class="flex items-center gap-3">
        <i class="fas fa-exclamation-triangle text-yellow-500 text-xl"></i>
        <span class="text-yellow-400 font-bold">PERHATIAN!</span>
        <span class="text-gray-300">Tingkat keparahan ${severity} - Segera lakukan tindakan!</span>
      </div>
    `;
  document.querySelector(".result-card").prepend(actionDiv);
}

async function confirmData(imageUrl, category) {
  try {
    // 1. Ambil data gambar dari URL (cache browser)
    const response = await fetch(imageUrl);
    const blob = await response.blob();
    const formData = new FormData();
    formData.append("file", blob, `re-upload-${Date.now()}.jpg`);
    formData.append("category", category);

    //Kirim ke endpoint khusus dataset
    const res = await fetch("/save_to_dataset", {
      method: "POST",
      body: formData,
    });

    const result = await res.json();
    if (result.success) {
      alert("Terima kasih! Gambar berhasil diverifikasi dan masuk dataset.");
      document.getElementById("confirmationArea").classList.add("hidden");
    }
  } catch (err) {
    console.error("Gagal mengirim ulang gambar:", err);
    alert("Terjadi kesalahan saat menyimpan gambar.");
  }
}

async function startManualRetrain() {
  if (
    !confirm(
      "Mulai proses training ulang dengan data terbaru? Ini mungkin memakan waktu beberapa menit.",
    )
  )
    return;

  const res = await fetch("/manual_retrain", { method: "POST" });
  const data = await res.json();
  if (data.success)
    alert(
      "Training dimulai! AI akan menjadi lebih pintar dalam beberapa saat.",
    );
}

function resetAnalysis() {
  fileInput.value = "";
  fileLabel.innerHTML = "Pilih atau Drag sampel daun di sini";
  const uploadForm = document.getElementById("uploadForm");
  if (uploadForm) uploadForm.classList.remove("hidden");

  resultArea.classList.add("hidden");
  loadingEl.classList.add("hidden");
  warningArea.classList.add("hidden");

  const actionWarning = document.querySelector(".action-warning");
  if (actionWarning) actionWarning.remove();

  const oldConfirmation = document.getElementById("confirmationArea");
  if (oldConfirmation) oldConfirmation.remove();

  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function renderHistoryTable() {
  const tableBody = document.getElementById("historyTableBody");
  const historyData = await getAllHistory();

  if (historyData.length === 0) {
    tableBody.innerHTML = `<tr><td colspan="5" class="py-10 text-center text-gray-600 italic">Belum ada riwayat analisis.</td></tr>`;
    return;
  }

  tableBody.innerHTML = historyData
    .map(
      (item) => `
            <tr class="border-b border-white/5 hover:bg-white/5 transition">
                <td class="py-4 px-4 text-xs font-mono text-gray-500">${item.dateString}</td>
                <td class="py-4 px-4">
                    <img src="${item.image_url}" class="w-16 h-12 object-cover rounded-lg border border-white/10" alt="Sample">
                </td>
                <td class="py-4 px-4">
                    <div class="font-bold text-white">${item.prediction}</div>
                    <div class="text-[10px] text-emerald-500 uppercase tracking-tighter">Confidence: ${item.confidence.toFixed(1)}%</div>
                </td>
                <td class="py-4 px-4">
                    <span class="px-3 py-1 rounded-full text-[10px] font-bold" style="background-color: ${item.severity.color}22; color: ${item.severity.color}">
                        ${item.severity.level} (${item.severity.percentage}%)
                    </span>
                </td>
                <td class="py-4 px-4">
                    <button onclick='viewDetailFromHistory(${item.timestamp})' class="text-emerald-400 hover:text-white transition text-xs font-bold uppercase tracking-wider">
                        Lihat Detail
                    </button>
                </td>
            </tr>
        `,
    )
    .join("");
}

// Fungsi untuk melihat detail dari baris tabel riwayat
window.viewDetail = function (item) {
  // 1. Sembunyikan form input (agar clean seperti permintaan Anda)
  const uploadForm = document.getElementById("uploadForm");
  if (uploadForm) uploadForm.classList.add("hidden");

  // 2. Tampilkan area hasil
  const resultArea = document.getElementById("resultArea");
  if (resultArea) resultArea.classList.remove("hidden");

  // 3. Panggil fungsi display yang sudah ada untuk mengisi data
  // Pastikan fungsi updateResultDisplay sudah menerima objek 'item'
  updateResultDisplay(item);

  // 4. Scroll otomatis ke atas agar user langsung melihat hasilnya
  window.scrollTo({ top: 0, behavior: "smooth" });
};

async function viewDetailFromHistory(timestamp) {
  const db = await openDB();
  const transaction = db.transaction(STORE_NAME, "readonly");
  const store = transaction.objectStore(STORE_NAME);

  const request = store.get(timestamp);
  request.onsuccess = () => {
    const data = request.result;
    if (data) {
      window.viewDetail(data);
    }
  };
}

// ==================== INISIALISASI ====================
document.addEventListener("DOMContentLoaded", function () {
  resetAnalysis();
  renderHistoryTable();
  console.log("Lab page initialized");
});
