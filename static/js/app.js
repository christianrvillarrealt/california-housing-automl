// static/js/app.js
let experimentInterval;
let metricsChart, rmseChart;

// Initialize page
document.addEventListener('DOMContentLoaded', function() {
    loadDatasetStats();
    setupEventListeners();
});

function setupEventListeners() {
    // Show/hide upload section based on data source selection
    document.getElementById('dataSource').addEventListener('change', function() {
        const uploadSection = document.getElementById('uploadSection');
        uploadSection.style.display = this.value === 'upload' ? 'block' : 'none';
    });
}

function startExperiment() {
    const form = document.getElementById('experimentForm');
    const formData = new FormData(form);
    
    // Show progress card
    document.getElementById('progressCard').style.display = 'block';
    document.getElementById('progressBar').style.width = '0%';
    document.getElementById('progressBar').textContent = '0%';
    
    fetch('/start_experiment', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.status === 'started') {
            // Start polling for progress
            experimentInterval = setInterval(checkExperimentStatus, 2000);
        } else {
            alert('Error: ' + data.message);
        }
    })
    .catch(error => {
        console.error('Error:', error);
        alert('Error starting experiment');
    });
}

function checkExperimentStatus() {
    fetch('/experiment_status')
        .then(response => response.json())
        .then(data => {
            const progressBar = document.getElementById('progressBar');
            const currentStep = document.getElementById('currentStep');
            const progressDetails = document.getElementById('progressDetails');
            
            progressBar.style.width = data.progress + '%';
            progressBar.textContent = data.progress + '%';
            currentStep.textContent = data.current_step || 'Processing...';
            
            if (data.status === 'completed') {
                clearInterval(experimentInterval);
                loadExperimentResults();
                showSuccessAlert('Experiment completed successfully!');
            } else if (data.status === 'error') {
                clearInterval(experimentInterval);
                showErrorAlert('Experiment failed: ' + data.error);
            }
        })
        .catch(error => {
            console.error('Error:', error);
            clearInterval(experimentInterval);
        });
}

function loadExperimentResults() {
    fetch('/experiment_results')
        .then(response => response.json())
        .then(data => {
            if (data.status === 'completed') {
                displayResultsSummary(data.results);
                updateModelComparison(data.results);
                document.getElementById('resultsSummaryCard').style.display = 'block';
                document.getElementById('resultsVisualization').style.display = 'block';
                
                // Update prediction approach options
                updateApproachSelect(data.results);
            }
        })
        .catch(error => console.error('Error:', error));
}

function displayResultsSummary(results) {
    const summaryDiv = document.getElementById('resultsSummary');
    let html = '';
    
    for (const [approach, result] of Object.entries(results)) {
        if (result.rmse !== null) {
            const improvement = result.improvement || {};
            html += `
                <div class="mb-3 p-3 border rounded">
                    <h6 class="text-capitalize">${approach} Features</h6>
                    <div class="row">
                        <div class="col-6">
                            <small class="text-muted">RMSE</small><br>
                            <strong>${result.rmse.toFixed(4)}</strong>
                            ${improvement.rmse_decrease ? `<br><small class="text-success">${improvement.rmse_decrease.toFixed(1)}% better</small>` : ''}
                        </div>
                        <div class="col-6">
                            <small class="text-muted">R² Score</small><br>
                            <strong>${result.r2.toFixed(4)}</strong>
                            ${improvement.r2_increase ? `<br><small class="text-success">${improvement.r2_increase.toFixed(1)}% better</small>` : ''}
                        </div>
                    </div>
                    <div class="row mt-2">
                        <div class="col-6">
                            <small class="text-muted">Within 10%</small><br>
                            <strong>${result.within_10pct.toFixed(1)}%</strong>
                        </div>
                        <div class="col-6">
                            <small class="text-muted">Features</small><br>
                            <strong>${result.n_features}</strong>
                        </div>
                    </div>
                    <small class="text-muted">Model: ${result.model_type}</small>
                </div>
            `;
        }
    }
    
    summaryDiv.innerHTML = html;
}

function updateModelComparison(results) {
    const approaches = [];
    const rmseValues = [];
    const r2Values = [];
    const within10Values = [];
    const featureCounts = [];
    
    for (const [approach, result] of Object.entries(results)) {
        if (result.rmse !== null) {
            approaches.push(approach.charAt(0).toUpperCase() + approach.slice(1));
            rmseValues.push(result.rmse);
            r2Values.push(result.r2);
            within10Values.push(result.within_10pct);
            featureCounts.push(result.n_features);
        }
    }
    
    // Create metrics comparison chart
    const metricsCtx = document.getElementById('metricsChart').getContext('2d');
    if (metricsChart) metricsChart.destroy();
    
    metricsChart = new Chart(metricsCtx, {
        type: 'bar',
        data: {
            labels: approaches,
            datasets: [
                {
                    label: 'R² Score',
                    data: r2Values,
                    backgroundColor: 'rgba(54, 162, 235, 0.8)',
                    yAxisID: 'y'
                },
                {
                    label: 'Within 10% (%)',
                    data: within10Values,
                    backgroundColor: 'rgba(75, 192, 192, 0.8)',
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    title: { display: true, text: 'R² Score' }
                },
                y1: {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    title: { display: true, text: 'Within 10% (%)' },
                    grid: { drawOnChartArea: false }
                }
            }
        }
    });
    
    // Create RMSE chart
    const rmseCtx = document.getElementById('rmseChart').getContext('2d');
    if (rmseChart) rmseChart.destroy();
    
    rmseChart = new Chart(rmseCtx, {
        type: 'bar',
        data: {
            labels: approaches,
            datasets: [{
                label: 'RMSE (Lower is Better)',
                data: rmseValues,
                backgroundColor: 'rgba(255, 99, 132, 0.8)'
            }]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true,
                    title: { display: true, text: 'RMSE' }
                }
            }
        }
    });
}

function updateApproachSelect(results) {
    const select = document.getElementById('approachSelect');
    select.innerHTML = '';
    
    for (const [approach, result] of Object.entries(results)) {
        if (result.rmse !== null) {
            const option = document.createElement('option');
            option.value = approach;
            option.textContent = `${approach.charAt(0).toUpperCase() + approach.slice(1)} Features (RMSE: ${result.rmse.toFixed(4)})`;
            select.appendChild(option);
        }
    }
}

function makePrediction() {
    const form = document.getElementById('predictionForm');
    const formData = new FormData(form);
    
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.status === 'success') {
            document.getElementById('predictedPrice').textContent = data.predicted_price.toLocaleString();
            document.getElementById('usedApproach').textContent = data.approach;
            document.getElementById('predictionResult').style.display = 'block';
        } else {
            showErrorAlert('Prediction error: ' + data.message);
        }
    })
    .catch(error => {
        console.error('Error:', error);
        showErrorAlert('Prediction failed');
    });
}

function loadDatasetStats() {
    fetch('/api/dataset_stats')
        .then(response => response.json())
        .then(data => {
            const datasetInfo = document.getElementById('datasetInfo');
            datasetInfo.innerHTML = `
                <p><strong>Records:</strong> ${data.n_records.toLocaleString()}</p>
                <p><strong>Features:</strong> ${data.n_features}</p>
                <p><strong>Price Range:</strong> $${data.price_stats.min.toFixed(1)} - $${data.price_stats.max.toFixed(1)}</p>
                <p><strong>Average Price:</strong> $${data.price_stats.mean.toFixed(1)}</p>
            `;
        })
        .catch(error => {
            console.error('Error loading dataset stats:', error);
        });
}

function showSuccessAlert(message) {
    // Create and show Bootstrap alert
    const alertDiv = document.createElement('div');
    alertDiv.className = 'alert alert-success alert-dismissible fade show position-fixed top-0 end-0 m-3';
    alertDiv.style.zIndex = '1050';
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    document.body.appendChild(alertDiv);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        if (alertDiv.parentNode) {
            alertDiv.parentNode.removeChild(alertDiv);
        }
    }, 5000);
}

function showErrorAlert(message) {
    // Create and show Bootstrap alert
    const alertDiv = document.createElement('div');
    alertDiv.className = 'alert alert-danger alert-dismissible fade show position-fixed top-0 end-0 m-3';
    alertDiv.style.zIndex = '1050';
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    document.body.appendChild(alertDiv);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        if (alertDiv.parentNode) {
            alertDiv.parentNode.removeChild(alertDiv);
        }
    }, 5000);
}