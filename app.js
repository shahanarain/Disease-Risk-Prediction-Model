document.addEventListener('DOMContentLoaded', () => {
    // -------------------------------------------------------------
    // Tab Navigation Logic
    // -------------------------------------------------------------
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');

            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            document.getElementById(`tab-${targetTab}`).classList.add('active');
        });
    });

    // -------------------------------------------------------------
    // Patient Risk Simulator Logic
    // -------------------------------------------------------------
    const sliders = {
        radius: document.getElementById('mean-radius'),
        texture: document.getElementById('mean-texture'),
        perimeter: document.getElementById('mean-perimeter'),
        area: document.getElementById('mean-area'),
        smoothness: document.getElementById('mean-smoothness'),
        concavity: document.getElementById('mean-concavity')
    };

    const valLabels = {
        radius: document.getElementById('val-radius'),
        texture: document.getElementById('val-texture'),
        perimeter: document.getElementById('val-perimeter'),
        area: document.getElementById('val-area'),
        smoothness: document.getElementById('val-smoothness'),
        concavity: document.getElementById('val-concavity')
    };

    // Standard means and standard deviations from Breast Cancer Dataset
    const stats = {
        radius: { mean: 14.127, std: 3.524, weight: 0.8 },
        texture: { mean: 19.289, std: 4.301, weight: 0.5 },
        perimeter: { mean: 91.969, std: 24.29, weight: 0.9 },
        area: { mean: 654.889, std: 351.91, weight: 1.1 },
        smoothness: { mean: 0.096, std: 0.014, weight: 0.4 },
        concavity: { mean: 0.088, std: 0.079, weight: 1.4 }
    };

    function calculateRisk() {
        // Collect z-scores
        let logit = -1.2; // Base intercept for normalized scaling
        
        for (const key in sliders) {
            const val = parseFloat(sliders[key].value);
            valLabels[key].textContent = val.toString();
            
            // Standard scaling z = (x - mean) / std
            const z = (val - stats[key].mean) / stats[key].std;
            logit += z * stats[key].weight;
        }

        // Logistic sigmoid: P = 1 / (1 + e^-logit)
        const probability = 1 / (1 + Math.exp(-logit));
        const riskPercentage = Math.min(Math.max((probability * 100), 1), 99);

        // Update UI Gauge
        updateGauge(riskPercentage);
    }

    function updateGauge(percentage) {
        const scoreText = document.getElementById('risk-score-pct');
        const gaugeFill = document.getElementById('gauge-fill');
        const riskBadge = document.getElementById('risk-badge');
        const riskDesc = document.getElementById('risk-description');
        const lrScore = document.getElementById('lr-score-text');
        const rfScore = document.getElementById('rf-score-text');
        const lrBar = document.getElementById('lr-progress');
        const rfBar = document.getElementById('rf-progress');

        scoreText.textContent = `${percentage.toFixed(1)}%`;
        
        // Gauge stroke-dasharray (max is ~100)
        gaugeFill.setAttribute('stroke-dasharray', `${percentage}, 100`);

        // Model score estimations
        const lrEst = Math.min(Math.max((percentage * 0.95), 0), 100);
        const rfEst = Math.min(Math.max((percentage * 1.05), 0), 100);

        lrScore.textContent = `${lrEst.toFixed(1)}%`;
        rfScore.textContent = `${rfEst.toFixed(1)}%`;
        lrBar.style.width = `${lrEst}%`;
        rfBar.style.width = `${rfEst}%`;

        // Color and badge thresholds
        if (percentage > 50) {
            gaugeFill.setAttribute('stroke', '#ef4444'); // Red
            riskBadge.className = 'risk-badge high-risk';
            riskBadge.innerHTML = '<span class="badge-icon">⚠️</span> High Malignancy / Chronic Disease Risk';
            riskDesc.textContent = 'Biomarkers indicate significantly elevated risk profile. Prompt clinical evaluation and biopsy consultation advised.';
        } else {
            gaugeFill.setAttribute('stroke', '#10b981'); // Green
            riskBadge.className = 'risk-badge low-risk';
            riskBadge.innerHTML = '<span class="badge-icon">✓</span> Low Chronic Disease Risk';
            riskDesc.textContent = 'Based on standard scaled biomarkers, the probability of chronic malignancy is low. Regular routine monitoring recommended.';
        }
    }

    // Slider Listeners
    Object.values(sliders).forEach(slider => {
        slider.addEventListener('input', calculateRisk);
    });

    // Presets
    document.getElementById('btn-preset-healthy').addEventListener('click', () => {
        sliders.radius.value = 11.5;
        sliders.texture.value = 14.2;
        sliders.perimeter.value = 74.0;
        sliders.area.value = 400.0;
        sliders.smoothness.value = 0.08;
        sliders.concavity.value = 0.02;
        calculateRisk();
    });

    document.getElementById('btn-preset-high').addEventListener('click', () => {
        sliders.radius.value = 20.5;
        sliders.texture.value = 25.1;
        sliders.perimeter.value = 138.0;
        sliders.area.value = 1250.0;
        sliders.smoothness.value = 0.12;
        sliders.concavity.value = 0.28;
        calculateRisk();
    });

    document.getElementById('btn-preset-reset').addEventListener('click', () => {
        sliders.radius.value = 14.12;
        sliders.texture.value = 19.29;
        sliders.perimeter.value = 91.97;
        sliders.area.value = 654.88;
        sliders.smoothness.value = 0.096;
        sliders.concavity.value = 0.088;
        calculateRisk();
    });

    // Initial Risk Calculation
    calculateRisk();

    // -------------------------------------------------------------
    // Chart.js Radar Chart
    // -------------------------------------------------------------
    const ctx = document.getElementById('metricsRadarChart').getContext('2d');
    new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            datasets: [
                {
                    label: 'Logistic Regression',
                    data: [0.9737, 0.9683, 0.9916, 0.9794, 0.9953],
                    backgroundColor: 'rgba(56, 189, 248, 0.2)',
                    borderColor: '#38bdf8',
                    borderWidth: 2,
                    pointBackgroundColor: '#38bdf8'
                },
                {
                    label: 'Random Forest Classifier',
                    data: [0.9561, 0.9651, 0.9665, 0.9651, 0.9885],
                    backgroundColor: 'rgba(168, 85, 247, 0.2)',
                    borderColor: '#a855f7',
                    borderWidth: 2,
                    pointBackgroundColor: '#a855f7'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    angleLines: { color: 'rgba(255, 255, 255, 0.1)' },
                    grid: { color: 'rgba(255, 255, 255, 0.1)' },
                    pointLabels: { color: '#94a3b8', font: { size: 12 } },
                    ticks: { color: '#64748b', backdropColor: 'transparent' },
                    min: 0.90,
                    max: 1.00
                }
            },
            plugins: {
                legend: {
                    labels: { color: '#f8fafc', font: { family: 'Inter' } }
                }
            }
        }
    });
});
