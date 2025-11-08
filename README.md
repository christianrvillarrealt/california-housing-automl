# 🏠 California Housing Price Prediction - AutoML & Feature Engineering Web Platform

A comprehensive web application that compares different feature engineering approaches combined with AutoML for predicting California housing prices. This platform provides an intuitive interface for running experiments and visualizing results in real-time.

![California Housing Price Prediction](images/web_interface.png)

## 🌟 Features

- 🔬 **Multi-Approach Feature Engineering:** Compare original features, manual domain features, and automated FeatureTools features
- 🤖 **H2O AutoML Integration:** Automated machine learning with model selection and hyperparameter tuning
- 📊 **Real-time Visualization:** Interactive charts and performance metrics
- 🌐 **Web Interface:** User-friendly Flask-based web application
- 📈 **Model Comparison:** Side-by-side evaluation of different feature engineering strategies
- 🔮 **Price Prediction:** Real-time predictions using trained models
- 📁 **Data Flexibility:** Support for both built-in dataset and custom CSV uploads

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- 4GB+ RAM recommended for H2O AutoML

### Installation

1. **Clone the repository**

```bash
git clone <repository-url>
cd california-housing-automl
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Run the experiment or web application**

```bash
python3 housing_automl.py
```

```bash
python3 app.py
```

4. **Access the web interface**

```text
Open http://localhost:5000 in your browser
```

## 📁 Project Structure

```text
california-housing-automl/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── run.sh                # Startup script
├── templates/
│   └── index.html        # Web interface template
├── static/
│   └── js/
│       └── app.js        # Frontend JavaScript
├── data/                 # Uploaded datasets directory
├── models/              # Trained models directory
└── README.md            # This file
```

## 🧠 Methodology

### Feature Engineering Approaches

1. **Original Features (Baseline)**

- **8 core features:** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- **Purpose:** Establish baseline performance

2. **Manual Feature Engineering**

- **+12 domain-informed features:**
    - Geographic indicators: is_northern_ca, is_coastal
    - Distance metrics: dist_to_sf, dist_to_la
    - Household composition: bedrooms_per_room, people_per_room
    - Income ratios: income_per_room, income_per_person
    - Non-linear transforms: medinc_squared, medinc_log
    - Interaction features: income_rooms_interaction, coastal_income_interaction

3. **FeatureTools Automated Features**

- **Up to 50 automatically generated features** using Deep Feature Synthesis (DFS)
- **Algorithm:** Automatically discovers relationships and creates aggregations
- **Pruning:** Top features selected based on correlation with target

## AutoML Implementation

### H2O AutoML Configuration

```bash
aml = H2OAutoML(
    max_runtime_secs=120,    # Configurable runtime
    nfolds=5,               # Cross-validation
    seed=42,                # Reproducibility
    sort_metric='RMSE'      # Optimization metric
)
```

**Model Types Automatically Explored**
- Gradient Boosting Machines (GBM)
- Distributed Random Forest (DRF)
- Generalized Linear Models (GLM)
- Stacked Ensembles
- Deep Learning

## 📊 Evaluation Metrics

The platform evaluates models using multiple metrics:

- **RMSE (Root Mean Square Error):** Primary optimization metric
- **R² Score:** Coefficient of determination
- **Within 10% Tolerance:** Percentage of predictions within 10% of actual values
- **Binned Accuracy:** Classification accuracy after binning continuous prices

## 💻 Usage Guide

### 1. Experiment Configuration

1. **Select Data Source:** Choose between built-in dataset or upload custom CSV

2. **Set Parameters:**
    - AutoML Runtime (30-600 seconds)
    - Test Set Size (10-50%)
    - Maximum FeatureTools Features (10-200)
3. **Choose Approaches:** Select which feature engineering methods to compare
4. **Start Experiment:** Launch the automated comparison

### 2. Real-Time Monitoring

- **Progress Tracking:** Watch experiment progress with detailed step descriptions
- **Live Updates:** Metrics update in real-time as models complete training
- **Error Handling:** Comprehensive error reporting with suggestions

### 3. Results Analysis

- **Performance Comparison:** Side-by-side metrics for all approaches
- **Visualizations:** Interactive bar charts for RMSE and R² scores
- **Improvement Analysis:** Percentage improvements over baseline
- **Leaderboard:** Top 5 models from each AutoML run

### 4. Price Prediction

**Interactive Form:** Input housing characteristics
**Multi-Model Support:** Choose which trained model to use for prediction
**Instant Results:** Get price predictions in real-time


## 🔧 Technical Architecture

### Backend Components

| **Component** | **Technology** | **Purpose**
|----------|--------------|-------------
| **Web Framework** | Flask 2.3+ | REST API and templating
| **AutoML Engine** | H2O 3.42+ | Automated model training and selection
| **Feature Engineering** | FeatureTools 1.30+ | Automated feature generation
| **Data Processing** | Pandas 2.0+, scikit-learn | Data manipulation and splitting
| **Feature Engineering** | Charts.js | Interactive performance charts

### Frontend Stack

- **Bootstrap 5:** Responsive UI components
- **Chart.js:** Data visualization
- **Vanilla JavaScript:** Dynamic interactions
- **Font Awesome:** Icons and UI elements

## 🎯 Key Features in Detail

### Experiment Management

```python
class HousingExperiment:
    def run_experiment(self, params):
        # 1. Data loading and validation
        # 2. Feature engineering (manual + automated)
        # 3. AutoML training for each approach
        # 4. Performance evaluation and comparison
        # 5. Model persistence for predictions
```

### Real-time Prediction

```python
def predict(self, approach_name, input_data):
    # 1. Feature engineering based on selected approach
    # 2. Input validation and transformation
    # 3. Model inference using trained H2O models
    # 4. Result formatting and return
```

## 📈 Performance Insights

### Typical Results Pattern

| **Approach** | **Features** | **RMSE** | **R²** | **Within 10%** 
|----------|--------------|------------- |------------- |-------------
| Original | 8 | ~0.75 | ~0.60 | ~45%
| + Manual | 20 | ~0.68 | ~0.67 | ~52%
| + FeatureTools | ~50 | ~0.65 | ~0.70 | ~55%

### Improvement Factors

1. **Manual Features:** Domain knowledge provides ~10-15% RMSE improvement
2. **Automated Features:** FeatureTools discovers non-obvious relationships
3. **Combined Approach:** Best performance through complementary feature sets

## 🛠️ Configuration Options

### Command Line Arguments

```bash
python app.py --runtime 180 --test-size 0.2 --max-features 50
```

### Web Interface Parameters

- **Runtime:** 30-600 seconds per AutoML run
- **Test Size:** 10-50% of data for testing
- **Max Features:** Limit FeatureTools feature explosion
- **Random Seed:** Ensure reproducible results

## 🔍 Advanced Usage

### Custom Dataset Requirements

For custom CSV uploads, ensure your dataset includes:

- **Required features:** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- **Target variable:** `Price` or `MedHouseVal`
- **Format:** CSV with header row

### Extending Feature Engineering

```python
def create_custom_features(self, X):
    # Add your custom feature engineering logic here
    X_custom = X.copy()
    X_custom['custom_feature'] = X['feature1'] * X['feature2']
    return X_custom
```

## 🐛 Troubleshooting

### Common Issues

1. **H2O Memory Errors**

```bash
# Increase memory allocation
export JAVA_OPTS="-Xmx4g"
```

2. **FeatureTools Installation**

```bash
# Install with specific dependencies
pip install featuretools[complete]
```

3. **Port Already in Use**

```bash
# Use different port
python app.py --port 5001
```

### Performance Tips

- **Runtime:** 120+ seconds for better model exploration
- **Feature Limit:** 50-100 features to avoid overfitting
- **Data Size:** 10,000+ records for meaningful AutoML results

## 📚 Theoretical Background

### Automated Feature Engineering

**FeatureTools** implements **Deep Feature Synthesis (DFS)**, which:
- Automatically generates features from relational data.
- Applies mathematical transformations and aggregations.
- Discovers meaningful feature interactions.
- Reduces manual engineering effort while maintaining interpretability.

### H2O AutoML Advantages

- **Automated Pipeline:** Handles preprocessing, feature selection, model training.
- **Ensemble Methods:** Creates stacked ensembles from top-performing models.
- **Scalability:** Efficiently handles large datasets through distributed training.
- **Reproducibility:** Seed-based random number generation for consistent results.

![FeatureTools & AutoML MindMap](images/mindmap.png)

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **California Housing Dataset:** Scikit-learn contributors
- **[H2O.ai](https://h2o.ai/):** AutoML framework
- **FeatureTools:** Alteryx for automated feature engineering
- **Flask:** Web framework