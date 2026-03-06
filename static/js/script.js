const fileInput = document.getElementById("fileInput");
const form = document.getElementById("uploadForm");
const loadingEl = document.getElementById("loading");
const resultArea = document.getElementById("resultArea");
const fileLabel = document.getElementById("file-label");

document
  .getElementById("drop-zone")
  .addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    fileLabel.innerText = fileInput.files[0].name;
  }
});

form.onsubmit = async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return alert("Pilih file!");

  loadingEl.classList.remove("hidden");
  resultArea.classList.add("hidden");

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (data.success) {
      // Update UI Prediksi
      document.getElementById("predictionResult").innerText = data.prediction;
      document.getElementById("confidenceValue").innerText =
        data.confidence.toFixed(1) + "%";
      document.getElementById("confidenceFill").style.width =
        data.confidence + "%";
      document.getElementById("previewImage").src = data.image_url;

      // Update Severity (DIKEMBALIKAN)
      document.getElementById("severityLevel").innerText = data.severity.level;
      document.getElementById("severityPercentage").innerText =
        data.severity.percentage + "%";
      const sBar = document.getElementById("severityBar");
      sBar.style.width = data.severity.percentage + "%";
      sBar.style.backgroundColor = data.severity.color;

      // Update Details
      document.getElementById("cause").innerText = data.details.cause;
      document.getElementById("shortTerm").innerText = data.details.short_term;
      document.getElementById("longTerm").innerText = data.details.long_term;
      document.getElementById("treatmentNotes").innerText = data.details.note;
      const systemAccEl = document.getElementById("systemAccuracy");
      if (systemAccEl && data.system_accuracy) {
        systemAccEl.innerText = data.system_accuracy;
      }

      resultArea.classList.remove("hidden");
      form.classList.add("hidden");
    }
  } catch (err) {
    alert("Gagal menghubungi server.");
    console.log(err);
  } finally {
    loadingEl.classList.add("hidden");
  }
};

function resetAnalysis() {
  form.classList.remove("hidden");
  resultArea.classList.add("hidden");
  fileInput.value = "";
  fileLabel.innerText = "Pilih atau Drag sampel daun di sini";
}
