// Konfigurasi Database
const DB_NAME = "GoForestDB";
const DB_VERSION = 1;
const STORE_NAME = "analysis_history";

function openDB() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = (event) => {
      const db = event.target.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        // Gunakan timestamp sebagai keyPath agar setiap hasil unik
        db.createObjectStore(STORE_NAME, { keyPath: "timestamp" });
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject("Gagal membuka IndexedDB");
  });
}

async function saveResultToDB(data) {
  try {
    const db = await openDB();
    const transaction = db.transaction(STORE_NAME, "readwrite");
    const store = transaction.objectStore(STORE_NAME);

    // Tambahkan timestamp untuk identitas unik
    const record = {
      ...data,
      timestamp: new Date().getTime(),
      dateString: new Date().toLocaleString("id-ID"),
    };

    store.add(record);
    console.log("Hasil analisis berhasil disimpan ke IndexedDB");
  } catch (err) {
    console.error("Gagal menyimpan ke DB:", err);
  }
}

// Fungsi untuk mengambil semua riwayat
async function getAllHistory() {
  try {
    const db = await openDB();
    const transaction = db.transaction(STORE_NAME, "readonly");
    const store = transaction.objectStore(STORE_NAME);
    // Ambil data terbaru dulu (reverse)
    return new Promise((resolve) => {
      const request = store.getAll();
      request.onsuccess = () => resolve(request.result.reverse());
    });
  } catch (err) {
    console.error("Gagal mengambil riwayat:", err);
    return [];
  }
}

// Fungsi untuk menghapus semua riwayat
async function clearHistory() {
  if (!confirm("Hapus semua riwayat analisis?")) return;
  try {
    const db = await openDB();
    const transaction = db.transaction(STORE_NAME, "readwrite");
    transaction.objectStore(STORE_NAME).clear();
    transaction.oncomplete = () => {
      renderHistoryTable(); // Refresh tabel
    };
  } catch (err) {
    console.error("Gagal menghapus riwayat:", err);
  }
}
