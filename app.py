
import os
import sys
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory
)


# =====================================================
# 1. KONFIGURASI PATH
# =====================================================

ROOT_DIR = Path(__file__).resolve().parent

ML_DIR = ROOT_DIR / "ml"

PUBLIC_DIR = ROOT_DIR / "public"


if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


# =====================================================
# 2. DETEKSI LINGKUNGAN
# =====================================================

IS_VERCEL = (
    os.environ.get("VERCEL") == "1"
    or os.environ.get("PHISHGUARD_VERCEL") == "1"
)


# =====================================================
# 3. IMPORT MODEL MACHINE LEARNING
# =====================================================

from predict import predict_url


# =====================================================
# 4. INISIALISASI FLASK
# =====================================================

app = Flask(
    __name__,
    static_folder=None,
    template_folder=str(ROOT_DIR / "templates")
)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "phishguard-local-development"
)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024


# =====================================================
# 5. DATABASE - LOKAL SAJA
# =====================================================

if not IS_VERCEL:

    try:

        from backend.database import (
            init_db,
            insert_scan,
            get_history,
            get_statistics
        )

        init_db()

        DATABASE_AVAILABLE = True

        print("SQLite database berhasil diinisialisasi.")

    except Exception:

        DATABASE_AVAILABLE = False

        app.logger.exception(
            "Database lokal gagal diinisialisasi."
        )

else:

    DATABASE_AVAILABLE = False

    print(
        "Vercel environment: SQLite lokal dinonaktifkan."
    )


# =====================================================
# 6. STATIC FILES
# =====================================================
# Lokal: Flask melayani file dari folder public.
# Vercel: folder public disajikan oleh platform.
# =====================================================

if not IS_VERCEL:

    @app.route("/css/<path:filename>")
    def serve_css(filename):

        return send_from_directory(
            PUBLIC_DIR / "css",
            filename
        )


    @app.route("/js/<path:filename>")
    def serve_js(filename):

        return send_from_directory(
            PUBLIC_DIR / "js",
            filename
        )


# =====================================================
# 7. HALAMAN UTAMA
# =====================================================

@app.route("/")
def index():

    return render_template("index.html")


# =====================================================
# 8. API PREDIKSI URL
# =====================================================

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({
                "success": False,
                "message": "Format permintaan tidak valid."
            }), 400


        url = data.get("url")


        if not isinstance(url, str) or not url.strip():

            return jsonify({
                "success": False,
                "message": "URL harus diisi."
            }), 400


        url = url.strip()


        if len(url) > 2048:

            return jsonify({
                "success": False,
                "message": "URL terlalu panjang."
            }), 400


        # ---------------------------------------------
        # PREDIKSI RANDOM FOREST
        # ---------------------------------------------

        result = predict_url(url)


        # ---------------------------------------------
        # SIMPAN KE SQLITE JIKA LINGKUNGAN LOKAL
        # ---------------------------------------------

        if DATABASE_AVAILABLE:

            try:

                prediction_label = (
                    "Phishing"
                    if result["prediction"] == 0
                    else "Legitimate"
                )

                insert_scan(
                    result["url"],
                    prediction_label,
                    float(result["phishing_probability"])
                )

            except Exception:

                app.logger.exception(
                    "Hasil prediksi tidak berhasil disimpan."
                )


        # ---------------------------------------------
        # RESPONSE KE FRONTEND
        # ---------------------------------------------

        return jsonify({
            "success": True,
            "data": result
        }), 200


    except ValueError as error:

        return jsonify({
            "success": False,
            "message": str(error)
        }), 400


    except Exception:

        app.logger.exception(
            "Kesalahan saat melakukan prediksi."
        )

        return jsonify({
            "success": False,
            "message": "Terjadi kesalahan saat melakukan deteksi."
        }), 500


# =====================================================
# 9. API RIWAYAT SCAN
# =====================================================

@app.route("/api/history", methods=["GET"])
def history():

    if not DATABASE_AVAILABLE:

        return jsonify({
            "success": False,
            "message": "Database permanen belum dikonfigurasi."
        }), 503


    try:

        limit = request.args.get("limit", default=100, type=int)

        limit = max(1, min(limit, 100))

        data = get_history(limit=limit)

        return jsonify({
            "success": True,
            "data": data
        }), 200


    except Exception:

        app.logger.exception(
            "Gagal mengambil riwayat scan."
        )

        return jsonify({
            "success": False,
            "message": "Gagal mengambil riwayat."
        }), 500


# =====================================================
# 10. API STATISTIK DATABASE
# =====================================================

@app.route("/api/statistics", methods=["GET"])
def statistics():

    if not DATABASE_AVAILABLE:

        return jsonify({
            "success": False,
            "message": "Database permanen belum dikonfigurasi."
        }), 503


    try:

        data = get_statistics()

        return jsonify({
            "success": True,
            "data": data
        }), 200


    except Exception:

        app.logger.exception(
            "Gagal mengambil statistik."
        )

        return jsonify({
            "success": False,
            "message": "Statistik belum dapat dimuat."
        }), 500


# =====================================================
# 11. HEALTH CHECK
# =====================================================

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({

        "application": "PhishGuard AI",

        "status": "running",

        "model": "Random Forest",

        "database": (
            "local-sqlite"
            if DATABASE_AVAILABLE
            else "not-configured"
        )

    }), 200


# =====================================================
# 12. MENJALANKAN APLIKASI LOKAL
# =====================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
