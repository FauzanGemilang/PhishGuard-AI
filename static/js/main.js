
/* =====================================================
   PHISHGUARD AI - MAIN JAVASCRIPT
   Scanner + History + Mobile Navigation
===================================================== */

document.addEventListener("DOMContentLoaded", () => {

    // =====================================
    // 1. HTML ELEMENTS
    // =====================================

    const scanForm = document.getElementById("scanForm");
    const urlInput = document.getElementById("urlInput");
    const scanButton = document.getElementById("scanButton");

    const loading = document.getElementById("loading");
    const errorMessage = document.getElementById("errorMessage");
    const resultSection = document.getElementById("resultSection");

    const resultBadge = document.getElementById("resultBadge");
    const resultUrl = document.getElementById("resultUrl");
    const resultDescription = document.getElementById("resultDescription");

    const phishingProbability = document.getElementById(
        "phishingProbability"
    );

    const legitimateProbability = document.getElementById(
        "legitimateProbability"
    );

    const phishingBar = document.getElementById("phishingBar");
    const legitimateBar = document.getElementById("legitimateBar");

    const historyRows = document.getElementById("historyRows");
    const historyEmpty = document.getElementById("historyEmpty");

    const filterButtons = document.querySelectorAll(".filter-button");

    const mobileNavItems = document.querySelectorAll(
        ".mobile-nav-item"
    );


    // =====================================
    // 2. VALIDASI ELEMENT
    // =====================================

    if (
        !scanForm ||
        !urlInput ||
        !scanButton ||
        !loading ||
        !errorMessage ||
        !resultSection
    ) {
        console.error(
            "Elemen utama PhishGuard AI tidak ditemukan."
        );

        return;
    }


    // =====================================
    // 3. STATE
    // =====================================

    let scanHistory = [];
    let currentFilter = "all";
    let isScanning = false;


    // =====================================
    // 4. URL VALIDATION
    // =====================================

    function validateURL(value) {

        if (
            typeof value !== "string" ||
            !value.trim()
        ) {
            throw new Error(
                "Silakan masukkan URL terlebih dahulu."
            );
        }

        let url = value.trim();

        // Menambahkan HTTPS jika scheme tidak disertakan.

        if (!/^https?:\/\//i.test(url)) {
            url = "https://" + url;
        }

        let parsedURL;

        try {
            parsedURL = new URL(url);

        } catch {
            throw new Error(
                "Format URL tidak valid."
            );
        }

        if (
            !["http:", "https:"].includes(parsedURL.protocol) ||
            !parsedURL.hostname
        ) {
            throw new Error(
                "Masukkan alamat website yang valid."
            );
        }

        if (
            parsedURL.username ||
            parsedURL.password
        ) {
            throw new Error(
                "URL dengan informasi login tidak diperbolehkan."
            );
        }

        return url;
    }


    // =====================================
    // 5. SHOW LOADING
    // =====================================

    function showLoading() {

        loading.classList.add("active");

        resultSection.classList.remove("active");

        errorMessage.classList.remove("active");
        errorMessage.textContent = "";

        scanButton.disabled = true;
        scanButton.textContent = "Scanning...";

    }


    // =====================================
    // 6. HIDE LOADING
    // =====================================

    function hideLoading() {

        loading.classList.remove("active");

        scanButton.disabled = false;
        scanButton.textContent = "Scan URL";

    }


    // =====================================
    // 7. SHOW ERROR
    // =====================================

    function showError(message) {

        errorMessage.textContent = message;

        errorMessage.classList.add("active");

    }


    // =====================================
    // 8. FORMAT PROBABILITY
    // =====================================

    function formatPercentage(value) {

        return (value * 100).toFixed(2) + "%";

    }


    // =====================================
    // 9. DISPLAY PREDICTION RESULT
    // =====================================

    function displayResult(data) {

        if (
            !data ||
            ![0, 1].includes(data.prediction) ||
            typeof data.phishing_probability !== "number" ||
            typeof data.legitimate_probability !== "number"
        ) {

            throw new Error(
                "Format hasil prediksi dari server tidak valid."
            );

        }

        const phishing = data.phishing_probability;
        const legitimate = data.legitimate_probability;

        if (
            !Number.isFinite(phishing) ||
            !Number.isFinite(legitimate) ||
            phishing < 0 ||
            phishing > 1 ||
            legitimate < 0 ||
            legitimate > 1
        ) {

            throw new Error(
                "Nilai probabilitas tidak valid."
            );

        }

        // Label 0 = Phishing
        // Label 1 = Legitimate

        const isPhishing = data.prediction === 0;


        // URL

        resultUrl.textContent = data.url;


        // STATUS BADGE

        resultBadge.textContent = isPhishing
            ? "WARNING: PHISHING"
            : "LEGITIMATE";

        resultBadge.className = "result-badge";

        resultBadge.classList.add(
            isPhishing ? "phishing" : "legitimate"
        );


        // PROBABILITAS

        phishingProbability.textContent =
            formatPercentage(phishing);

        legitimateProbability.textContent =
            formatPercentage(legitimate);


        // PROGRESS BAR

        phishingBar.style.width =
            (phishing * 100) + "%";

        legitimateBar.style.width =
            (legitimate * 100) + "%";


        // DESKRIPSI

        resultDescription.className =
            "result-description";

        if (isPhishing) {

            resultDescription.classList.add("danger");

            resultDescription.textContent =
                "Peringatan: Model mengklasifikasikan URL ini sebagai phishing. " +
                "Jangan masukkan informasi pribadi atau kredensial pada situs tersebut.";

        } else {

            resultDescription.textContent =
                "Model mengklasifikasikan URL ini sebagai legitimate. " +
                "Tetap berhati-hati karena hasil klasifikasi bukan jaminan keamanan website.";

        }


        // MENAMPILKAN HASIL

        resultSection.classList.add("active");

        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });

    }


    // =====================================
    // 10. SEND REQUEST TO FLASK
    // =====================================

    async function scanURL(url) {

        if (isScanning) {
            return;
        }

        isScanning = true;

        showLoading();

        try {

            const response = await fetch("/api/predict", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    url: url
                })

            });


            const responseData = await response.json();


            if (
                !response.ok ||
                !responseData.success
            ) {

                throw new Error(
                    responseData.message ||
                    "Gagal melakukan deteksi URL."
                );

            }


            // MENAMPILKAN HASIL

            displayResult(responseData.data);


            // MENAMBAHKAN RIWAYAT

            addHistory(responseData.data);


        } catch (error) {

            console.error(
                "Prediction error:",
                error
            );

            showError(
                error.message ||
                "Tidak dapat terhubung ke server."
            );

        } finally {

            hideLoading();

            isScanning = false;

        }

    }


    // =====================================
    // 11. ADD SCAN HISTORY
    // =====================================

    function addHistory(data) {

        const record = {

            url: data.url,

            result: data.prediction === 0
                ? "PHISHING"
                : "LEGITIMATE",

            prediction: data.prediction,

            probability: data.phishing_probability,

            time: new Date()

        };


        // Hasil terbaru berada di atas.

        scanHistory.unshift(record);


        // Maksimal 20 hasil dalam sesi.

        scanHistory = scanHistory.slice(0, 20);


        renderHistory();

    }


    // =====================================
    // 12. RENDER HISTORY
    // =====================================

    function renderHistory() {

        if (!historyRows || !historyEmpty) {
            return;
        }

        historyRows.replaceChildren();


        const filtered = scanHistory.filter(item => {

            if (currentFilter === "all") {
                return true;
            }

            return item.result === currentFilter;

        });


        historyEmpty.style.display =
            filtered.length === 0 ? "block" : "none";


        filtered.forEach(item => {

            const row = document.createElement("tr");


            // URL CELL

            const urlCell = document.createElement("td");

            urlCell.className = "history-url";

            urlCell.textContent = item.url;


            // STATUS CELL

            const statusCell = document.createElement("td");

            const badge = document.createElement("span");

            badge.className =
                "history-status " +
                (
                    item.prediction === 0
                        ? "phishing"
                        : "legitimate"
                );

            badge.textContent = item.result;

            statusCell.appendChild(badge);


            // PROBABILITY CELL

            const probabilityCell =
                document.createElement("td");

            probabilityCell.textContent =
                formatPercentage(item.probability);


            // TIME CELL

            const timeCell =
                document.createElement("td");

            timeCell.textContent =
                item.time.toLocaleTimeString("id-ID", {

                    hour: "2-digit",
                    minute: "2-digit",
                    second: "2-digit"

                });


            // APPEND CELLS

            row.append(
                urlCell,
                statusCell,
                probabilityCell,
                timeCell
            );


            historyRows.appendChild(row);

        });

    }


    // =====================================
    // 13. HISTORY FILTER
    // =====================================

    filterButtons.forEach(button => {

        button.addEventListener("click", () => {

            currentFilter = button.dataset.filter;

            filterButtons.forEach(item => {

                item.classList.remove("active");

            });

            button.classList.add("active");

            renderHistory();

        });

    });


    // =====================================
    // 14. FORM SUBMIT
    // =====================================

    scanForm.addEventListener(
        "submit",
        async (event) => {

            event.preventDefault();

            if (isScanning) {
                return;
            }

            errorMessage.classList.remove("active");

            resultSection.classList.remove("active");

            try {

                const url = validateURL(
                    urlInput.value
                );

                urlInput.value = url;

                await scanURL(url);

            } catch (error) {

                showError(error.message);

            }

        }
    );


    // =====================================
    // 15. CLEAR ERROR
    // =====================================

    urlInput.addEventListener("input", () => {

        errorMessage.classList.remove("active");

        errorMessage.textContent = "";

    });


    // =====================================
    // 16. MOBILE NAVIGATION
    // =====================================

    const navSections = [
        "home",
        "how-it-works",
        "history",
        "statistics"
    ];


    // Aktifkan navigasi ketika diklik.

    mobileNavItems.forEach(item => {

        item.addEventListener("click", () => {

            mobileNavItems.forEach(nav => {

                nav.classList.remove("active");

            });

            item.classList.add("active");

        });

    });


    // Sinkronisasi menu berdasarkan posisi scroll.

    if ("IntersectionObserver" in window) {

        const observer = new IntersectionObserver(

            entries => {

                const visible = entries
                    .filter(entry => entry.isIntersecting)
                    .sort(
                        (a, b) =>
                            b.intersectionRatio - a.intersectionRatio
                    );

                if (!visible.length) {
                    return;
                }

                const currentSection = visible[0].target.id;

                mobileNavItems.forEach(item => {

                    item.classList.toggle(
                        "active",
                        item.dataset.section === currentSection
                    );

                });

            },

            {
                rootMargin: "-15% 0px -65% 0px",
                threshold: [0, 0.1, 0.3]
            }

        );


        navSections.forEach(id => {

            const section = document.getElementById(id);

            if (section) {
                observer.observe(section);
            }

        });

    }


    // =====================================
    // 17. INITIALIZATION
    // =====================================

    renderHistory();

    console.log(
        "PhishGuard AI initialized successfully."
    );

});
