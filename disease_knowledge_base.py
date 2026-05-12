"""
Disease Knowledge Base v2
Perubahan: tambah fallback untuk penyakit tidak dikenal,
           perbaikan mapping severity ke symptom_key.
"""

DISEASE_INSIGHTS = {
    "Bacterial Leaf Blight": {
        "name": "Hawar Daun Bakteri",
        "pathogen": "Xanthomonas oryzae pv. oryzae",
        "type": "bakteri",
        "symptoms": {
            "early": "Bercak kecil keabu-abuan di tepi daun",
            "mid": "Bercak meluas dengan tepi bergelombang, warna kuning hingga coklat",
            "severe": "Daun mengering seperti terbakar, warna putih keabuan"
        },
        "conditions": {
            "favorable": ["Kelembaban >80%", "Suhu 25-30°C", "Angin kencang", "Luka pada daun"],
            "unfavorable": ["Cuaca kering", "Suhu <20°C", "Sirkulasi udara baik"]
        },
        "treatment": {
            "mild": {
                "short": "Semprot bakterisida berbahan aktif tembaga hidroksida 2g/L",
                "long": "Atur jarak tanam menjadi 25x25cm, kurangi pupuk Nitrogen",
                "note": "Lakukan penyemprotan pagi hari sebelum jam 9"
            },
            "moderate": {
                "short": "Kombinasi bakterisida tembaga + streptomisin sulfat 200 ppm",
                "long": "Tanam varietas tahan (Ciberang, IR64), perbaiki drainase",
                "note": "Semprot 2 kali seminggu, rotasi dengan bahan aktif berbeda"
            },
            "severe": {
                "short": "Eradikasi tanaman terinfeksi + aplikasi bakterisida sistemik",
                "long": "Istirahatkan lahan 2 minggu, tanam varietas super tahan",
                "note": "Karantina area terserang, sterilisasi alat pertanian"
            }
        },
        "prevention": [
            "Gunakan benih bersertifikat bebas patogen",
            "Jaga kebersihan saluran irigasi",
            "Aplikasi pupuk K lebih tinggi dari N",
            "Rotasi tanaman dengan palawija"
        ]
    },

    "Brown Spot": {
        "name": "Bercak Coklat",
        "pathogen": "Bipolaris oryzae (Cochliobolus miyabeanus)",
        "type": "jamur",
        "symptoms": {
            "early": "Bercak kecil coklat bulat dengan pusat putih",
            "mid": "Bercak oval coklat dengan lingkaran konsentris",
            "severe": "Bercak menyatu, daun menguning dan mati"
        },
        "conditions": {
            "favorable": ["Defisiensi nutrisi", "pH tanah rendah", "Kelembaban tinggi", "Curah hujan merata"],
            "unfavorable": ["Tanah subur", "Pemupukan berimbang", "Varietas tahan"]
        },
        "treatment": {
            "mild": {
                "short": "Semprot fungisida mankozeb 2g/L + pupuk daun lengkap",
                "long": "Aplikasi kapur dolomit 2 ton/ha untuk naikkan pH",
                "note": "Tambahkan unsur mikro seperti Zn dan Mn"
            },
            "moderate": {
                "short": "Fungisida propikonazol 1ml/L + difenoconazole",
                "long": "Perbaiki kesuburan tanah dengan pupuk organik 5 ton/ha",
                "note": "Semprot 2 kali dengan interval 7 hari"
            },
            "severe": {
                "short": "Kombinasi fungisida sistemik + kontak, rotasi bahan aktif",
                "long": "Perbaikan total manajemen tanah, tanam varietas tahan",
                "note": "Tambahkan agens hayati Trichoderma sp."
            }
        },
        "prevention": [
            "Pemupukan berimbang (N:P:K = 100:50:50 kg/ha)",
            "Pengapuran tanah masam",
            "Gunakan benih sehat",
            "Perbaiki drainase"
        ]
    },

    "Healthy": {
        "name": "Tanaman Sehat",
        "pathogen": "Tidak ada patogen",
        "type": "sehat",
        "symptoms": {
            "early": "Daun hijau segar, tidak ada bercak",
            "mid": "Pertumbuhan optimal, warna merata",
            "severe": "Produktivitas maksimal"
        },
        "conditions": {
            "favorable": ["Pemupukan tepat", "Air cukup", "Sinar matahari optimal"],
            "unfavorable": ["Stres lingkungan", "Serangan hama", "Kekurangan nutrisi"]
        },
        "treatment": {
            "mild": {
                "short": "Lanjutkan perawatan rutin, pantau setiap minggu",
                "long": "Pertahankan rotasi tanaman dan pemupukan berimbang",
                "note": "Lakukan pengamatan rutin untuk deteksi dini"
            },
            "moderate": {
                "short": "Aplikasi pupuk daun untuk pemeliharaan",
                "long": "Tingkatkan kandungan bahan organik tanah",
                "note": "Tambahkan mikroorganisme menguntungkan"
            },
            "severe": {
                "short": "Optimalkan irigasi dan pemupukan",
                "long": "Konservasi tanah dan air untuk keberlanjutan",
                "note": "Dokumentasi praktik terbaik"
            }
        },
        "prevention": [
            "Pemupukan berimbang dan teratur",
            "Pengairan cukup tapi tidak menggenang",
            "Sanitasi lingkungan",
            "Penggunaan benih unggul"
        ]
    },

    "Leaf Blast": {
        "name": "Blast Daun",
        "pathogen": "Pyricularia oryzae (Magnaporthe grisea)",
        "type": "jamur",
        "symptoms": {
            "early": "Bercak kecil coklat keabuan seperti mata ikan",
            "mid": "Bercak berbentuk belah ketupat dengan ujung runcing",
            "severe": "Bercak menyatu, daun patah dan mati"
        },
        "conditions": {
            "favorable": ["Nitrogen tinggi", "Kelembaban >90%", "Suhu 25-28°C", "Kabut/embun"],
            "unfavorable": ["Nitrogen rendah", "Cuaca panas kering", "Varietas tahan"]
        },
        "treatment": {
            "mild": {
                "short": "Fungisida triazol 1ml/L (propikonazol)",
                "long": "Kurangi pupuk N 20-30% dari dosis normal",
                "note": "Semprot saat pagi, targetkan seluruh permukaan daun"
            },
            "moderate": {
                "short": "Fungisida sistemik (trisiklazol 0.5g/L)",
                "long": "Atur jarak tanam renggang, kurangi kelembaban",
                "note": "Rotasi dengan fungisida kontak (mancozeb)"
            },
            "severe": {
                "short": "Aplikasi fungisida kombinasi + eradikasi tanaman parah",
                "long": "Tanam varietas tahan (Inpari 13, Ciliwung)",
                "note": "Istirahatkan lahan minimal 2 minggu"
            }
        },
        "prevention": [
            "Gunakan benih tahan blast",
            "Hindari pemupukan N berlebihan",
            "Atur jarak tanam tidak terlalu rapat",
            "Perbaiki drainase"
        ]
    },

    "Leaf Scald": {
        "name": "Luka Bakar Daun",
        "pathogen": "Microdochium oryzae (Rhynchosporium oryzae)",
        "type": "jamur",
        "symptoms": {
            "early": "Bercak abu-abu kehijauan di ujung daun",
            "mid": "Bercak meluas seperti tersiram air panas",
            "severe": "Daun mengering dari ujung, tepi bergelombang"
        },
        "conditions": {
            "favorable": ["Curah hujan tinggi", "Lahan tergenang", "Suhu dingin", "Angin kencang"],
            "unfavorable": ["Musim kemarau", "Drainase baik", "Varietas tahan"]
        },
        "treatment": {
            "mild": {
                "short": "Fungisida benomil 1g/L atau karbendazim",
                "long": "Perbaiki sistem drainase, kurangi genangan",
                "note": "Fokus pada daun yang mulai menunjukkan gejala"
            },
            "moderate": {
                "short": "Kombinasi fungisida protektan + sistemik",
                "long": "Tinggikan bedengan, atur irigasi berselang",
                "note": "Semprot dengan tekanan tinggi agar penetrasi optimal"
            },
            "severe": {
                "short": "Fungisida berbahan aktif flusilazol",
                "long": "Rotasi tanaman dengan bukan padi selama 1 musim",
                "note": "Sterilisasi alat panen untuk cegah penyebaran"
            }
        },
        "prevention": [
            "Benih bebas patogen (rendam air hangat 52°C)",
            "Atur drainase tidak terlalu basah",
            "Jarak tanam renggang",
            "Hindari luka mekanis"
        ]
    },

    "Narrow Brown Spot": {
        "name": "Bercak Coklat Sempit",
        "pathogen": "Cercospora janseana (Sphaerulina oryzina)",
        "type": "jamur",
        "symptoms": {
            "early": "Bercak coklat sempit memanjang sejajar urat daun",
            "mid": "Bercak memanjang 2-10mm dengan tepi coklat gelap",
            "severe": "Bercak menyatu, daun menguning prematur"
        },
        "conditions": {
            "favorable": ["Kelembaban tinggi", "Suhu 25-30°C", "Tanaman stres", "Defisiensi K"],
            "unfavorable": ["Pemupukan K cukup", "Cuaca kering", "Varietas tahan"]
        },
        "treatment": {
            "mild": {
                "short": "Fungisida propikonazol 0.5ml/L",
                "long": "Tingkatkan pupuk Kalium (KCl 100kg/ha)",
                "note": "Semprot 1-2 kali dengan interval 10 hari"
            },
            "moderate": {
                "short": "Fungisida difenoconazole 0.5ml/L",
                "long": "Pemupukan berimbang NPK + pupuk organik",
                "note": "Tambahkan silika untuk ketahanan tanaman"
            },
            "severe": {
                "short": "Kombinasi fungisida + pupuk daun tinggi K",
                "long": "Perbaiki kesuburan tanah, aplikasi kapur jika pH rendah",
                "note": "Eradikasi tanaman sangat terserang"
            }
        },
        "prevention": [
            "Pemupukan K cukup (100-150 kg KCl/ha)",
            "Gunakan benih sehat",
            "Perbaiki drainase",
            "Rotasi tanaman"
        ]
    }
}


def get_dynamic_recommendation(disease_name, severity_level, infection_percentage):
    """
    Kembalikan rekomendasi berdasarkan nama penyakit, tingkat keparahan,
    dan persentase infeksi.

    Jika penyakit tidak ada di knowledge base, kembalikan rekomendasi generik.
    """
    # Coba exact match dulu, lalu partial match
    disease = DISEASE_INSIGHTS.get(disease_name)
    if disease is None:
        # Coba partial match (case-insensitive)
        for key in DISEASE_INSIGHTS:
            if key.lower() in disease_name.lower() or disease_name.lower() in key.lower():
                disease = DISEASE_INSIGHTS[key]
                break

    if disease is None:
        # Fallback generik
        return {
            'disease_info': {
                'name': disease_name,
                'pathogen': 'Informasi tidak tersedia di knowledge base',
                'type': 'tidak diketahui'
            },
            'symptoms': 'Lakukan pemeriksaan visual lebih lanjut',
            'treatment': {
                'short': 'Konsultasikan dengan penyuluh pertanian setempat',
                'long': 'Isolasi tanaman yang diduga terinfeksi dan pantau perkembangannya',
                'note': 'Ambil sampel daun untuk pemeriksaan laboratorium jika memungkinkan'
            },
            'prevention': [
                'Jaga kebersihan lahan',
                'Gunakan benih bersertifikat',
                'Rotasi tanaman secara berkala'
            ],
            'special_note': ''
        }

    # Mapping severity ke symptom key
    severity_map = {
        'Ringan': 'early',
        'Sedang': 'mid',
        'Parah': 'severe'
    }
    symptom_key = severity_map.get(severity_level, 'early')

    # Pilih treatment berdasarkan severity + persentase
    if severity_level == 'Ringan' or infection_percentage < 20:
        treatment = disease['treatment']['mild']
    elif severity_level == 'Sedang' or infection_percentage < 45:
        treatment = disease['treatment']['moderate']
    else:
        treatment = disease['treatment']['severe']

    return {
        'disease_info': {
            'name': str(disease['name']),
            'pathogen': str(disease['pathogen']),
            'type': str(disease['type'])
        },
        'symptoms': str(disease['symptoms'][symptom_key]),
        'treatment': {
            'short': str(treatment['short']),
            'long': str(treatment['long']),
            'note': str(treatment.get('note', ''))
        },
        'prevention': list(disease['prevention']),
        'special_note': 'Tindakan segera diperlukan!' if infection_percentage > 40 else ''
    }