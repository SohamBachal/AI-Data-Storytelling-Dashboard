// ======================================================
// AI DATA STORYTELLING PLATFORM - FULL UPDATED JS
// ======================================================

// ================== FILE UPLOAD ==================

function uploadFile() {

    let fileInput = document.getElementById("fileInput");

    let file = fileInput.files[0];

    let output = document.getElementById("output");

    if (!file) {

        alert("Please select a file first!");

        return;
    }

    let fileName = file.name.toLowerCase();

    if (
        !fileName.endsWith(".csv") &&
        !fileName.endsWith(".xlsx")
    ) {

        alert("Only CSV and Excel files are allowed!");

        return;
    }

    // ================== LOADING ==================

    output.innerHTML = `

        <div class="loading-box">

            <div class="loader"></div>

            <h3>Uploading & Processing Dataset...</h3>

            <p>Generating AI Insights & Charts</p>

        </div>
    `;

    let formData = new FormData();

    formData.append("file", file);

    fetch('/upload', {

        method: 'POST',

        body: formData

    })

    .then(response => response.json())

    .then(data => {

        console.log("FULL RESPONSE:", data);

        // ================== ERROR ==================

        if (data.error) {

            output.innerHTML = `

                <div class="error-box">

                     ${data.error}

                </div>
            `;

            return;
        }

        // ================== SUCCESS ==================

        output.innerHTML = `

            <div class="success-box">

                 Dataset processed successfully

            </div>
        `;

        // ================== SHOW DASHBOARD ==================

        document.getElementById("dashboard").style.display = "block";

        document.querySelector(".upload-box").style.display = "none";

        // ================== KPI ==================

        animateValue("rows", 0, data.rows || 0, 800);

        animateValue("columns", 0, data.columns || 0, 800);

        animateValue("missing", 0, data.missing || 0, 800);

        // ================== SUMMARY ==================

        document.getElementById("summary").innerHTML = `

            <h3>Dataset Summary</h3>

            <div class="summary-scroll">

                ${data.summary || "No summary available"}

            </div>
        `;

        // ================== INSIGHTS ==================

        renderInsights(data.insights);

        // ================== CLEANING ==================

        renderCleaningReport(data.cleaning_report);

        // ================== EDA ==================

        renderEDA(data.eda);

        // ================== ML ==================

        renderMLResults(data.ml_results);

        renderCharts(data.charts);
        console.log("Charts Data:", data.charts);
        // ================== PDF ==================

        if (data.pdf_report) {

            let pdfBtn = document.getElementById("pdf-download");

            if (pdfBtn) {

                pdfBtn.href = "/" + data.pdf_report;
            }
        }

        // ================== CHARTS ==================

        renderCharts(data.charts);

        // ================== RECOMMENDATIONS ==================

        renderChartRecommendations(
            data.chart_recommendations
        );

    })

    .catch(error => {

        console.error(error);

        output.innerHTML = `

            <div class="error-box">

                 Something went wrong!

            </div>
        `;
    });
}

// ======================================================
// AI INSIGHTS
// ======================================================

function renderInsights(insights) {

    let insightsDiv = document.getElementById("insights");

    if (!insightsDiv) return;

    insightsDiv.innerHTML = `

        <h3> AI Insights</h3>
    `;

    if (!insights || insights.length === 0) {

        insightsDiv.innerHTML += `

            <p>No insights generated</p>
        `;

        return;
    }

    let html = `<div class="insight-grid">`;

    insights.forEach(insight => {

        html += `

            <div class="insight-card">

                 ${insight}

            </div>
        `;
    });

    html += `</div>`;

    insightsDiv.innerHTML += html;
}

// ======================================================
// CLEANING REPORT
// ======================================================

function renderCleaningReport(report) {

    let div = document.getElementById("cleaning-report");

    if (!div) return;

    if (!report) {

        div.innerHTML = `

            <p>No cleaning report available</p>
        `;

        return;
    }

    div.innerHTML = `

        <h3> Cleaning Report</h3>

        <div class="report-grid">

            <div class="report-card">

                <h4>Duplicates Removed</h4>

                <p>${report.duplicates_removed}</p>

            </div>

            <div class="report-card">

                <h4>Missing Before</h4>

                <p>${report.missing_before}</p>

            </div>

            <div class="report-card">

                <h4>Missing After</h4>

                <p>${report.missing_after}</p>

            </div>

        </div>
    `;
}

// ======================================================
// EDA
// ======================================================

function renderEDA(eda) {

    if (!eda) return;

    renderOutliers(eda.outliers);

    renderTopCategories(eda.top_categories);

    renderCorrelation(eda.correlation);
}

// ======================================================
// OUTLIERS
// ======================================================

function renderOutliers(outliers) {

    let div = document.getElementById("outliers");

    if (!div) return;

    let html = `

        <h3> Outlier Detection</h3>

        <div class="outlier-grid">
    `;

    if (!outliers || Object.keys(outliers).length === 0) {

        html += `<p>No outliers detected</p>`;
    }

    else {

        for (let col in outliers) {

            let count = outliers[col];

            let status = "";

            if (count === 0) {

                status = " Clean";
            }

            else if (count < 10) {

                status = " Moderate";
            }

            else {

                status = " High";
            }

            html += `

                <div class="outlier-card">

                    <h4>${col}</h4>

                    <p>Outliers: ${count}</p>

                    <small>${status}</small>

                </div>
            `;
        }
    }

    html += `</div>`;

    div.innerHTML = html;
}

// ======================================================
// TOP CATEGORIES
// ======================================================

function renderTopCategories(categories) {

    let div = document.getElementById("top-categories");

    if (!div) return;

    let html = `

        <h3> Top Categories</h3>
    `;

    if (!categories) {

        html += `<p>No category analysis available</p>`;

        div.innerHTML = html;

        return;
    }

    for (let col in categories) {

        html += `

            <div class="category-card">

                <h4>${col}</h4>

                <ul>
        `;

        let vals = categories[col];

        for (let item in vals) {

            html += `

                <li>

                    ${item} : ${vals[item]}

                </li>
            `;
        }

        html += `

                </ul>

            </div>
        `;
    }

    div.innerHTML = html;
}

// ======================================================
// CORRELATION
// ======================================================

function renderCorrelation(correlation) {

    let div = document.getElementById("correlation");

    if (!div) return;

    let html = `

        <h3> Correlation Analysis</h3>

        <div class="correlation-grid">
    `;

    if (
        !correlation ||
        Object.keys(correlation).length === 0
    ) {

        html += `<p>No strong relationships found</p>`;

        div.innerHTML = html;

        return;
    }

    let addedPairs = [];

    for (let col1 in correlation) {

        for (let col2 in correlation[col1]) {

            let value = correlation[col1][col2];

            if (col1 === col2) continue;

            let pair = [col1, col2]
                .sort()
                .join("-");

            if (addedPairs.includes(pair)) continue;

            addedPairs.push(pair);

            if (Math.abs(value) >= 0.4) {

                let type = value > 0
                    ? "Positive"
                    : "Negative";

                html += `

                    <div class="correlation-card">

                        <h4>${col1}  ${col2}</h4>

                        <p>${type} Correlation</p>

                        <h3>${value}</h3>

                    </div>
                `;
            }
        }
    }

    html += `</div>`;

    div.innerHTML = html;
}

// ======================================================
// ML RESULTS
// ======================================================

function renderMLResults(results) {

    let div = document.getElementById("ml-box");

    if (!div) return;

    if (!results) {

        div.innerHTML = `
            <p>No ML results available</p>
        `;

        return;
    }

    let accuracy = results.ml_accuracy || 0;

    let accuracyColor = "#ff4d4d";

    if (accuracy >= 80) {

        accuracyColor = "#00ff99";
    }

    else if (accuracy >= 60) {

        accuracyColor = "#ffd633";
    }

    let featureHTML = "";

    if (
        results.feature_importance &&
        Object.keys(results.feature_importance).length > 0
    ) {

        featureHTML += `

            <h4 style="margin-top:20px;">
                 Important Features
            </h4>

            <ul class="feature-list">
        `;

        for (let feature in results.feature_importance) {

            featureHTML += `

                <li>

                    <b>${feature}</b>

                     ${results.feature_importance[feature]}

                </li>
            `;
        }

        featureHTML += "</ul>";
    }

    div.innerHTML = `

        <h3> ML Prediction Model</h3>

        <div class="ml-grid">

            <div class="ml-card">

                <h4>Accuracy</h4>

                <p style="color:${accuracyColor};">

                    ${accuracy}%

                </p>

            </div>

            <div class="ml-card">

                <h4>Train Score</h4>

                <p>

                    ${results.train_score || 0}%

                </p>

            </div>

            <div class="ml-card">

                <h4>Test Score</h4>

                <p>

                    ${results.test_score || 0}%

                </p>

            </div>

        </div>

        <div class="ml-extra-info">

            <p>

                <b> Model Type:</b>

                ${results.model_type || "N/A"}

            </p>

            <p>

                <b> Target Column:</b>

                ${results.target_column || "N/A"}

            </p>

            <p>

                <b> Sample Prediction:</b>

                ${results.ml_prediction_sample || "N/A"}

            </p>

        </div>

        <p class="ml-message">

            ${results.ml_message || ""}

        </p>

        <p>

            <b> Status:</b>

            ${results.model_warning || "N/A"}

        </p>

        ${featureHTML}
    `;
}

// ======================================================
// CHARTS
// ======================================================
function renderCharts(charts) {

    let chartsDiv = document.getElementById("charts");

    if (!chartsDiv) return;

    chartsDiv.innerHTML = "";

    if (
        !charts ||
        !Array.isArray(charts) ||
        charts.length === 0
    ) {
        chartsDiv.innerHTML = `<p>No charts generated</p>`;
        return;
    }

    charts.forEach((chartObj, index) => {

        let card = document.createElement("div");
        card.className = "chart-clean-card";

        // ==================================================
        // CARD HTML (SEARCH + RESET REMOVED)
        // ==================================================

        card.innerHTML = `
            <div class="chart-wrapper">

                <!-- SIDEBAR -->
                <div class="chart-sidebar">

                    <h4>Controls</h4>

                    <button
                        class="download-btn"
                        id="download_${index}">
                        Download PNG
                    </button>

                    <button
                        class="fullscreen-btn"
                        id="fullscreen_${index}">
                        Fullscreen
                    </button>

                </div>

                <!-- CHART AREA -->
                <div class="chart-main">

                    <div class="chart-header">

                        <div>
                            <h3 class="chart-title">${chartObj.title}</h3>
                            <p class="chart-reason">${chartObj.reason}</p>
                        </div>

                    </div>

                    <div
                        id="chart_${index}"
                        class="chart-plot">
                    </div>

                </div>

            </div>
        `;

        chartsDiv.appendChild(card);

        try {

            let figure = JSON.parse(chartObj.graph);

            // Layout fix for visibility
            figure.layout = figure.layout || {};
            figure.layout.autosize = true;
            figure.layout.height = 380;
            figure.layout.paper_bgcolor = "rgba(0,0,0,0)";
            figure.layout.plot_bgcolor = "rgba(0,0,0,0)";
            figure.layout.font = { color: "white", size: 12 };

            figure.layout.margin = {
                t: 25,
                l: 45,
                r: 20,
                b: 45
            };

            figure.layout.legend = {
                orientation: "h",
                y: -0.2
            };

            Plotly.newPlot(
                `chart_${index}`,
                figure.data,
                figure.layout,
                {
                    responsive: true,
                    displayModeBar: false
                }
            );

            // ==============================
            // DOWNLOAD
            // ==============================
            document.getElementById(`download_${index}`)
                .addEventListener("click", function () {

                    Plotly.downloadImage(`chart_${index}`, {
                        format: "png",
                        filename: chartObj.title,
                        height: 600,
                        width: 900
                    });
                });

            // ==============================
            // FULLSCREEN
            // ==============================
            document.getElementById(`fullscreen_${index}`)
                .addEventListener("click", function () {

                    let chartDiv = document.getElementById(`chart_${index}`);

                    if (chartDiv.requestFullscreen) {
                        chartDiv.requestFullscreen();
                    }
                });

        } catch (err) {
            console.error("Chart Error:", err);
        }
    });
}


//=========================
// CHART RECOMMENDATIONS
// ======================================================

function renderChartRecommendations(recommendations) {

    let div = document.getElementById("chart-recommendations");

    if (!div) return;

    if (!recommendations || recommendations.length === 0) {

        div.innerHTML = `
            <p>No recommendations</p>
        `;

        return;
    }

    let html = `

        <h3> AI Chart Recommendations</h3>

        <ul class="recommendation-list">
    `;

    recommendations.forEach(rec => {

        html += `

            <li class="recommendation-item">

                <b>
                    ${rec.chart.toUpperCase()}
                </b>

                 ${rec.title}

                <br>

                <small>
                    ${rec.reason}
                </small>

            </li>
        `;
    });

    html += "</ul>";

    div.innerHTML = html;
}

// ======================================================
// KPI ANIMATION
// ======================================================

function animateValue(id, start, end, duration) {

    let obj = document.getElementById(id);

    if (!obj) return;

    let range = end - start;

    let startTime = null;

    function step(timestamp) {

        if (!startTime) {

            startTime = timestamp;
        }

        let progress = Math.min(
            (timestamp - startTime) / duration,
            1
        );

        obj.innerText = Math.floor(
            progress * range + start
        );

        if (progress < 1) {

            requestAnimationFrame(step);
        }
    }

    requestAnimationFrame(step);
}

// ======================================================
// FOOTER ANIMATION
// ======================================================

window.addEventListener("scroll", function () {

    const footer = document.querySelector(
        ".contact-footer"
    );

    if (!footer) return;

    const position = footer.getBoundingClientRect().top;

    const screenHeight = window.innerHeight;

    if (position < screenHeight - 100) {

        footer.classList.add("show");
    }
});

