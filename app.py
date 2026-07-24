"""
Flight Price Prediction Dashboard - Single-file Flask Server Application
Launches locally and opens browser automatically.
"""

import sys
import os
import datetime
import webbrowser
from threading import Timer
from flask import Flask, render_template_string, request, jsonify

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.model_helper import load_artifacts, preprocess_input, predict_price, get_dataset_overview

# Initialize Flask App
app = Flask(__name__, static_folder='assets', static_url_path='/assets')

# Load saved ML model and metadata
model, feature_columns, metrics, categories = load_artifacts()
dataset_overview = get_dataset_overview()

# HTML Template (Single-Page Engineering Capstone Dashboard)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Flight Price Prediction - Capstone Dashboard</title>
    <link rel="stylesheet" href="/assets/css/styles.css">
</head>
<body>
    <div class="app-container">
        <!-- Sidebar Navigation -->
        <aside class="sidebar">
            <div class="sidebar-header">
                <div class="sidebar-title">Flight Fare Predictor</div>
                <div class="sidebar-subtitle">Capstone Project Dashboard</div>
            </div>
            <ul class="sidebar-menu">
                <li class="menu-item"><a href="#dashboard" class="menu-link active"><span class="menu-icon">📊</span> Dashboard</a></li>
                <li class="menu-item"><a href="#prediction" class="menu-link"><span class="menu-icon">✈️</span> Prediction Panel</a></li>
                <li class="menu-item"><a href="#overview" class="menu-link"><span class="menu-icon">📑</span> Dataset Overview</a></li>
                <li class="menu-item"><a href="#visualizations" class="menu-link"><span class="menu-icon">📈</span> Visualizations</a></li>
                <li class="menu-item"><a href="#about" class="menu-link"><span class="menu-icon">ℹ️</span> About Project</a></li>
            </ul>
        </aside>

        <!-- Main Content Area -->
        <div class="main-wrapper">
            <!-- Top Navigation Header -->
            <header class="top-nav">
                <div class="nav-title-box">
                    <h1>Flight Price Prediction Dashboard</h1>
                    <p>Machine Learning Based Fare Estimation System</p>
                </div>
                <div class="nav-datetime">
                    <div class="nav-date" id="current-date">July 24, 2026</div>
                    <div class="nav-time" id="current-time">09:10 AM</div>
                </div>
            </header>

            <!-- Dashboard Content Body -->
            <main class="content-body">

                <!-- 1. Key Metrics Cards Row -->
                <section id="dashboard" class="metrics-row">
                    <div class="metric-card">
                        <div class="metric-card-title">Dataset Size</div>
                        <div class="metric-card-value">{{ overview.total_rows }} <span style="font-size:12px; font-weight:normal; color:#64748b;">rows</span></div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-card-title">Best Model</div>
                        <div class="metric-card-value" style="font-size:18px; color:#2563eb;">{{ metrics.algorithm }}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-card-title">R² Score</div>
                        <div class="metric-card-value" style="color:#166534;">{{ metrics.r2_score }}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-card-title">RMSE (Error)</div>
                        <div class="metric-card-value">₹ {{ metrics.rmse }}</div>
                    </div>
                </section>

                <!-- 2. Two-Column Prediction & Model Information Section -->
                <section id="prediction" class="dashboard-grid">
                    
                    <!-- LEFT COLUMN: Prediction Form Panel -->
                    <div class="panel">
                        <div class="panel-header">
                            <div class="panel-title">✈️ Flight Details Input</div>
                        </div>
                        <div class="panel-body">
                            <form id="prediction-form">
                                <div class="form-group">
                                    <label class="form-label">Airline Carrier</label>
                                    <select class="form-select" name="airline" id="airline">
                                        {% for item in categories.airlines %}
                                        <option value="{{ item }}" {% if item == 'Jet Airways' %}selected{% endif %}>{{ item }}</option>
                                        {% endfor %}
                                    </select>
                                </div>

                                <div class="form-row">
                                    <div class="form-group">
                                        <label class="form-label">Source City</label>
                                        <select class="form-select" name="source" id="source">
                                            {% for item in categories.sources %}
                                            <option value="{{ item }}" {% if item == 'Delhi' %}selected{% endif %}>{{ item }}</option>
                                            {% endfor %}
                                        </select>
                                    </div>
                                    <div class="form-group">
                                        <label class="form-label">Destination City</label>
                                        <select class="form-select" name="destination" id="destination">
                                            {% for item in categories.destinations %}
                                            <option value="{{ item }}" {% if item == 'Cochin' %}selected{% endif %}>{{ item }}</option>
                                            {% endfor %}
                                        </select>
                                    </div>
                                </div>

                                <div class="form-group">
                                    <label class="form-label">Date of Journey</label>
                                    <input type="date" class="form-input" name="date_of_journey" id="date_of_journey" value="2019-06-09">
                                </div>

                                <div class="form-row">
                                    <div class="form-group">
                                        <label class="form-label">Departure Time</label>
                                        <input type="time" class="form-input" name="dep_time" id="dep_time" value="09:25">
                                    </div>
                                    <div class="form-group">
                                        <label class="form-label">Arrival Time</label>
                                        <input type="time" class="form-input" name="arrival_time" id="arrival_time" value="04:25">
                                    </div>
                                </div>

                                <div class="form-row">
                                    <div class="form-group">
                                        <label class="form-label">Duration (Hours)</label>
                                        <input type="number" class="form-input" name="duration_hours" id="duration_hours" value="19" min="0" max="50">
                                    </div>
                                    <div class="form-group">
                                        <label class="form-label">Duration (Mins)</label>
                                        <input type="number" class="form-input" name="duration_mins" id="duration_mins" value="0" min="0" max="59">
                                    </div>
                                </div>

                                <div class="form-group">
                                    <label class="form-label">Total Stops</label>
                                    <select class="form-select" name="total_stops" id="total_stops">
                                        <option value="non-stop">non-stop</option>
                                        <option value="1 stop">1 stop</option>
                                        <option value="2 stops" selected>2 stops</option>
                                        <option value="3 stops">3 stops</option>
                                        <option value="4 stops">4 stops</option>
                                    </select>
                                </div>

                                <div class="form-group">
                                    <label class="form-label">Additional Information</label>
                                    <select class="form-select" name="additional_info" id="additional_info">
                                        {% for item in categories.additional_info %}
                                        <option value="{{ item }}">{{ item }}</option>
                                        {% endfor %}
                                    </select>
                                </div>

                                <div class="button-group">
                                    <button type="submit" class="btn btn-primary">Predict Fare</button>
                                    <button type="button" id="btn-reset" class="btn btn-secondary">Reset</button>
                                </div>
                            </form>
                        </div>
                    </div>

                    <!-- RIGHT COLUMN: Prediction Result & Model Info Panels -->
                    <div>
                        <!-- Prediction Result Panel -->
                        <div class="panel">
                            <div class="panel-header">
                                <div class="panel-title">🏷️ Prediction Result</div>
                            </div>
                            <div class="panel-body">
                                <div class="price-display-box">
                                    <div class="price-title">Predicted Flight Fare</div>
                                    <div class="price-amount" id="pred-price">₹ 13,882</div>
                                    <div class="confidence-badge confidence-high" id="pred-confidence">Confidence: High</div>
                                </div>

                                <ul class="info-list">
                                    <li class="info-item">
                                        <span class="info-label">Model Used</span>
                                        <span class="info-value" id="pred-model">{{ metrics.algorithm }}</span>
                                    </li>
                                </ul>

                                <div style="margin-top: 15px;">
                                    <div class="form-label" style="margin-bottom: 8px;">Journey Summary</div>
                                    <div class="summary-grid">
                                        <div class="summary-item">
                                            <span>Airline</span>
                                            <strong id="sum-airline">Jet Airways</strong>
                                        </div>
                                        <div class="summary-item">
                                            <span>Route</span>
                                            <strong id="sum-route">Delhi → Cochin</strong>
                                        </div>
                                        <div class="summary-item">
                                            <span>Stops</span>
                                            <strong id="sum-stops">2 stops</strong>
                                        </div>
                                        <div class="summary-item">
                                            <span>Duration</span>
                                            <strong id="sum-duration">19h 0m</strong>
                                        </div>
                                        <div class="summary-item">
                                            <span>Departure</span>
                                            <strong id="sum-dep">09:25</strong>
                                        </div>
                                        <div class="summary-item">
                                            <span>Arrival</span>
                                            <strong id="sum-arr">04:25</strong>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>

                        <!-- Model Information Panel -->
                        <div class="panel">
                            <div class="panel-header">
                                <div class="panel-title">🤖 Model Metrics Information</div>
                            </div>
                            <div class="panel-body">
                                <ul class="info-list">
                                    <li class="info-item">
                                        <span class="info-label">Algorithm Name</span>
                                        <span class="info-value">{{ metrics.algorithm }}</span>
                                    </li>
                                    <li class="info-item">
                                        <span class="info-label">Training Samples</span>
                                        <span class="info-value">{{ metrics.train_samples }}</span>
                                    </li>
                                    <li class="info-item">
                                        <span class="info-label">Testing Samples</span>
                                        <span class="info-value">{{ metrics.test_samples }}</span>
                                    </li>
                                    <li class="info-item">
                                        <span class="info-label">R² Score</span>
                                        <span class="info-value" style="color: #166534;">{{ metrics.r2_score }}</span>
                                    </li>
                                    <li class="info-item">
                                        <span class="info-label">RMSE Error</span>
                                        <span class="info-value">₹ {{ metrics.rmse }}</span>
                                    </li>
                                    <li class="info-item">
                                        <span class="info-label">MAE Error</span>
                                        <span class="info-value">₹ {{ metrics.mae }}</span>
                                    </li>
                                </ul>
                            </div>
                        </div>

                    </div>
                </section>

                <!-- 3. Dataset Overview Panel -->
                <section id="overview" class="panel">
                    <div class="panel-header">
                        <div class="panel-title">📑 Flight Fare Dataset Overview</div>
                    </div>
                    <div class="panel-body">
                        <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; text-align: center;">
                            <div style="background: var(--bg-secondary); padding: 12px; border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
                                <span style="font-size: 11px; color: var(--text-muted); display: block;">Total Rows</span>
                                <strong style="font-size: 16px; color: var(--text-primary);">{{ overview.total_rows }}</strong>
                            </div>
                            <div style="background: var(--bg-secondary); padding: 12px; border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
                                <span style="font-size: 11px; color: var(--text-muted); display: block;">Total Columns</span>
                                <strong style="font-size: 16px; color: var(--text-primary);">{{ overview.total_columns }}</strong>
                            </div>
                            <div style="background: var(--bg-secondary); padding: 12px; border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
                                <span style="font-size: 11px; color: var(--text-muted); display: block;">Airlines</span>
                                <strong style="font-size: 16px; color: var(--accent-blue);">{{ overview.num_airlines }}</strong>
                            </div>
                            <div style="background: var(--bg-secondary); padding: 12px; border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
                                <span style="font-size: 11px; color: var(--text-muted); display: block;">Source Cities</span>
                                <strong style="font-size: 16px; color: var(--text-primary);">{{ overview.num_sources }}</strong>
                            </div>
                            <div style="background: var(--bg-secondary); padding: 12px; border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
                                <span style="font-size: 11px; color: var(--text-muted); display: block;">Destinations</span>
                                <strong style="font-size: 16px; color: var(--text-primary);">{{ overview.num_destinations }}</strong>
                            </div>
                            <div style="background: var(--bg-secondary); padding: 12px; border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
                                <span style="font-size: 11px; color: var(--text-muted); display: block;">Missing Values</span>
                                <strong style="font-size: 16px; color: var(--success-text);">{{ overview.missing_values }}</strong>
                            </div>
                        </div>
                    </div>
                </section>

                <!-- 4. Visualizations Section -->
                <section id="visualizations" class="panel">
                    <div class="panel-header">
                        <div class="panel-title">📈 Exploratory Data Analysis & Visualizations</div>
                    </div>
                    <div class="panel-body">
                        <div class="charts-grid">
                            <div class="chart-card full-width">
                                <img src="/assets/charts/avg_price_airline.png" alt="Average Price by Airline">
                            </div>
                            <div class="chart-card">
                                <img src="/assets/charts/avg_price_source.png" alt="Average Price by Source">
                            </div>
                            <div class="chart-card">
                                <img src="/assets/charts/avg_price_dest.png" alt="Average Price by Destination">
                            </div>
                            <div class="chart-card">
                                <img src="/assets/charts/price_distribution.png" alt="Price Distribution">
                            </div>
                            <div class="chart-card">
                                <img src="/assets/charts/avg_price_stops.png" alt="Average Price vs Stops">
                            </div>
                            <div class="chart-card">
                                <img src="/assets/charts/monthly_price_trend.png" alt="Monthly Price Trend">
                            </div>
                            <div class="chart-card">
                                <img src="/assets/charts/correlation_heatmap.png" alt="Correlation Heatmap">
                            </div>
                        </div>
                    </div>
                </section>

                <!-- 5. About Project Section -->
                <section id="about" class="panel">
                    <div class="panel-header">
                        <div class="panel-title">ℹ️ About Project</div>
                    </div>
                    <div class="panel-body">
                        <ul class="info-list">
                            <li class="info-item">
                                <span class="info-label">Project Name</span>
                                <span class="info-value">Flight Price Prediction</span>
                            </li>
                            <li class="info-item">
                                <span class="info-label">Objective</span>
                                <span class="info-value" style="max-width: 500px; text-align: right;">Predict flight fares using Machine Learning based on airline, route, stops, duration, travel date and journey details.</span>
                            </li>
                            <li class="info-item">
                                <span class="info-label">Dataset</span>
                                <span class="info-value">Flight Fare Dataset (10,683 rows)</span>
                            </li>
                            <li class="info-item">
                                <span class="info-label">Algorithms Tested</span>
                                <div class="badge-list">
                                    <span class="badge">Linear Regression</span>
                                    <span class="badge">Decision Tree</span>
                                    <span class="badge">Random Forest</span>
                                    <span class="badge">Gradient Boosting</span>
                                    <span class="badge">AdaBoost</span>
                                    <span class="badge">Extra Trees</span>
                                    <span class="badge badge-best">XGBoost (Best)</span>
                                </div>
                            </li>
                            <li class="info-item">
                                <span class="info-label">Best Model Selected</span>
                                <span class="info-value" style="color: var(--accent-blue);">{{ metrics.algorithm }} (R² = {{ metrics.r2_score }})</span>
                            </li>
                        </ul>
                    </div>
                </section>

            </main>

            <!-- Footer -->
            <footer class="footer">
                Created By <strong>Het Kikani</strong> &nbsp;|&nbsp; Project: <strong>Flight Price Prediction</strong>
            </footer>
        </div>
    </div>

    <!-- JavaScript Interactions -->
    <script>
        // Real-time Date and Time display
        function updateDateTime() {
            const now = new Date();
            document.getElementById('current-date').innerText = now.toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' });
            document.getElementById('current-time').innerText = now.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        }
        setInterval(updateDateTime, 1000);
        updateDateTime();

        // Form Submit AJAX Prediction
        document.getElementById('prediction-form').addEventListener('submit', function(e) {
            e.preventDefault();
            
            const formData = new FormData(this);
            const data = {};
            formData.forEach((value, key) => data[key] = value);

            fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            })
            .then(res => res.json())
            .then(res => {
                if(res.success) {
                    document.getElementById('pred-price').innerText = '₹ ' + res.price.toLocaleString();
                    document.getElementById('pred-confidence').innerText = 'Confidence: ' + res.confidence;
                    
                    // Update Summary
                    document.getElementById('sum-airline').innerText = data.airline;
                    document.getElementById('sum-route').innerText = data.source + ' → ' + data.destination;
                    document.getElementById('sum-stops').innerText = data.total_stops;
                    document.getElementById('sum-duration').innerText = data.duration_hours + 'h ' + data.duration_mins + 'm';
                    document.getElementById('sum-dep').innerText = data.dep_time;
                    document.getElementById('sum-arr').innerText = data.arrival_time;
                } else {
                    alert('Prediction Error: ' + res.error);
                }
            })
            .catch(err => alert('Error connecting to server.'));
        });

        // Reset Button
        document.getElementById('btn-reset').addEventListener('click', function() {
            document.getElementById('prediction-form').reset();
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Renders main dashboard UI."""
    return render_template_string(
        HTML_TEMPLATE,
        overview=dataset_overview,
        metrics=metrics,
        categories=categories
    )

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for fare prediction."""
    try:
        data = request.get_json()
        input_df = preprocess_input(data, feature_columns)
        price, confidence = predict_price(model, input_df)
        return jsonify({
            'success': True,
            'price': price,
            'confidence': confidence
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

def open_browser():
    """Automatically opens dashboard in user browser."""
    webbrowser.open_new('http://127.0.0.1:5000/')

if __name__ == '__main__':
    print("=" * 60)
    print("Launching Flight Price Prediction Dashboard...")
    print("Application URL: http://127.0.0.1:5000/")
    print("=" * 60)
    
    # Open browser automatically after 1.5s
    Timer(1.5, open_browser).start()
    app.run(host='127.0.0.1', port=5000, debug=False)
