# Fake News Classification Project 📰

A machine learning project to detect fake news articles using Natural Language Processing and traditional machine learning algorithms.

## 🎯 Problem Statement

In today's digital age, the rapid spread of misinformation and fake news poses a significant threat to society. With the proliferation of social media and online news platforms, distinguishing between authentic and fabricated news articles has become increasingly challenging. This project aims to develop an automated system that can accurately classify news articles as either "Real" or "Fake" using machine learning techniques.

## 📊 Dataset

**Dataset Used:** Fake News Classification Dataset
- **Source:** [Kaggle - Fake News Classification Dataset](http://kaggle.com/datasets/saurabhshahane/fake-news-classification)
- **Original Size:** ~72,000+ articles
- **Used Sample:** 20,000 articles (10,000 real + 10,000 fake)
- **Reason for Sampling:** Computational efficiency and balanced dataset
- **Features:** Text content, labels (0=Real, 1=Fake)

### ⚠️ Important Warning
**You need a powerful computer for full dataset processing!**
- Full dataset preprocessing can take 2-4 hours on average hardware
- Memory requirements: 8GB+ RAM recommended
- Processing time increases exponentially with dataset size
- TF-IDF vectorization on full dataset requires significant memory

## 🧠 My Approach

### 1. Data Preprocessing Pipeline
```python
# Text cleaning and normalization
- Remove special characters and numbers
- Convert to lowercase
- Tokenization
- Remove stopwords
- Lemmatization using WordNet
```

### 2. Feature Engineering
- **TF-IDF Vectorization:** Convert text to numerical features
- **Vocabulary Size:** 10,000 most frequent words
- **Feature Selection:** Automated through TF-IDF scoring
- **Stop Words:** Removed using NLTK English stopwords

### 3. Model Implementation

#### Traditional Machine Learning Approach
- **Logistic Regression** (Primary and only model)
  - Fast training and prediction
  - Interpretable results
  - Excellent performance on text classification
  - Handles high-dimensional sparse data well

### 4. Why This Approach?

#### ✅ Advantages:
- **Balanced Dataset:** Equal samples of real/fake news prevent bias
- **Efficient Processing:** Reduced dataset size for faster experimentation
- **Simple & Effective:** Traditional ML often outperforms complex models on text
- **Production-Ready:** Streamlit web application for real-world usage
- **Interpretable:** Easy to understand model decisions

#### 📝 Design Decisions:
1. **Sampling Strategy:** Stratified sampling maintains class balance
2. **Feature Engineering:** TF-IDF chosen for semantic representation
3. **Model Selection:** Logistic Regression for speed, accuracy, and interpretability
4. **Preprocessing:** Aggressive text cleaning to reduce noise
5. **No Deep Learning:** Traditional ML proved sufficient for this task

## 🎯 Results

### Logistic Regression Performance:
- **Training Accuracy:** ~99.5%
- **Test Accuracy:** ~98.8%
- **Precision (Real):** ~98.9%
- **Precision (Fake):** ~98.7%
- **Recall (Real):** ~98.7%
- **Recall (Fake):** ~98.9%
- **F1-Score:** ~98.8%

### Key Insights:
- Traditional ML (Logistic Regression) performed exceptionally well
- No need for complex deep learning models for this task
- Balanced dataset crucial for unbiased predictions
- Text preprocessing significantly impacts model performance
- TF-IDF vectorization captures semantic meaning effectively

## 🚀 Setup Instructions

### 1. Clone Repository & Get Dataset

```bash
# Clone the repository
git clone <repository-url>
cd "Fake News Classification"

# Download dataset from Kaggle
# Visit: http://kaggle.com/datasets/saurabhshahane/fake-news-classification
# Download and place 'WELFake_Dataset.csv' in the project root
```

### 2. Environment Setup (UV - Recommended)

```bash
# Install UV (Fast Python package installer)
pip install uv

# Create virtual environment
uv venv .venv

# Activate environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

### 3. Alternative Setup (Standard pip)

```bash
# Create virtual environment
python -m venv .venv

# Activate environment
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 4. Download NLTK Data

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## 📁 Project Structure

```
d:\Fake News Classification\
├── app.py                          # Streamlit web application
├── fake_news_classifier.ipynb      # Main training notebook
├── WELFake_Dataset.csv             # Dataset (download from Kaggle)
├── requirements.txt                # Dependencies
├── README.md                       # This file
├── .gitignore                      # Git ignore file
├── saved_models/                   # Trained models
│   ├── logistic_regression_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_results.pkl
└── .venv/                          # Virtual environment
```

## 🖥️ Usage

### 1. Train the Model

```bash
# Open Jupyter notebook
jupyter lab fake_news_classifier.ipynb

# Or run all cells in the notebook
# This will train the Logistic Regression model
```

### 2. Run Web Application

```bash
# Start Streamlit app
streamlit run app.py

# Open browser and go to: http://localhost:8501
```

### 3. Using the Web App

1. **Input Methods:**
   - Type/paste news article text
   - Upload text files
   - Use sample articles for testing

2. **Features:**
   - Real-time prediction
   - Confidence scoring
   - Text preprocessing preview
   - Debug information
   - Article statistics

## 💻 System Requirements

### Minimum Requirements:
- **CPU:** Intel i5 or equivalent
- **RAM:** 8GB
- **Storage:** 2GB free space
- **Python:** 3.8+

### Recommended for Full Dataset:
- **CPU:** Intel i7/AMD Ryzen 7 or better
- **RAM:** 16GB+
- **Storage:** 5GB+ SSD

## 🔧 Troubleshooting

### Common Issues:

1. **Dataset Not Found:**
   ```
   Download WELFake_Dataset.csv from Kaggle and place in project root
   ```

2. **NLTK Download Errors:**
   ```python
   import nltk
   nltk.download('all')  # Download all NLTK data
   ```

3. **Memory Issues:**
   - Reduce dataset sample size in notebook
   - Close other applications
   - Use batch processing for large datasets

4. **Model Loading Errors:**
   - Ensure models are trained and saved
   - Check file paths in `saved_models/` directory

5. **Streamlit Issues:**
   ```bash
   # Clear cache
   streamlit cache clear
   ```

## 🚀 Future Improvements

1. **Model Enhancements:**
   - Ensemble methods (Random Forest, SVM)
   - Cross-validation
   - Hyperparameter tuning

2. **Feature Engineering:**
   - N-gram analysis
   - Sentiment analysis features
   - Named entity recognition
   - Source credibility scoring

3. **Deployment:**
   - Docker containerization
   - Cloud deployment (AWS/GCP)
   - REST API development

4. **Data:**
   - Larger, more diverse datasets
   - Multi-language support
   - Real-time news feed integration

## 📊 Performance Monitoring

### Metrics Tracked:
- **Accuracy:** Overall correctness
- **Precision:** Fake news detection rate
- **Recall:** True fake news identification
- **F1-Score:** Balanced performance measure
- **Inference Time:** Prediction speed

### Model Performance:
| Metric | Score |
|--------|-------|
| Training Accuracy | 99.5% |
| Test Accuracy | 98.8% |
| Precision (Fake) | 98.7% |
| Recall (Fake) | 98.9% |
| F1-Score | 98.8% |
| Speed | Very Fast |
| Memory Usage | Low |
| Interpretability | High |

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Dataset:** [Saurabh Shahane - Fake News Classification Dataset](http://kaggle.com/datasets/saurabhshahane/fake-news-classification)
- **Libraries:** scikit-learn, NLTK, Streamlit, Pandas, NumPy
- **Community:** Open source ML community for tools and resources


---

**Note:** This project is for educational and research purposes. Always verify news from multiple reliable sources.
