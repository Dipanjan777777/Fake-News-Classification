import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# Download required NLTK data with proper error handling
@st.cache_resource
def download_nltk_data():
    """Download required NLTK data with caching"""
    try:
        # Force download of required data
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        nltk.download('punkt', quiet=True)
        return True
    except Exception as e:
        st.error(f"Error downloading NLTK data: {e}")
        return False

# Initialize NLTK data
download_nltk_data()

# Initialize lemmatizer and stopwords globally after download
@st.cache_resource
def init_nltk_tools():
    """Initialize NLTK tools with caching"""
    try:
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))
        return lemmatizer, stop_words
    except Exception as e:
        st.error(f"Error initializing NLTK tools: {e}")
        return None, None

def lemmatizing(content):
    """Preprocess text exactly as done during training"""
    try:
        lemmatizer, stop_words = init_nltk_tools()
        if lemmatizer is None or stop_words is None:
            return content  # Return original if tools failed to initialize
        
        # Exact same preprocessing as training
        lemmatized_content = re.sub('[^a-zA-Z]', ' ', str(content))
        lemmatized_content = lemmatized_content.lower()
        lemmatized_content = lemmatized_content.split()
        
        # Download stopwords if not available
        try:
            stop_words_list = stopwords.words('english')
        except:
            nltk.download('stopwords')
            stop_words_list = stopwords.words('english')
        
        lemmatized_content = [lemmatizer.lemmatize(word) 
                             for word in lemmatized_content 
                             if word not in stop_words_list and len(word) > 2]  # Filter very short words
        lemmatized_content = ' '.join(lemmatized_content)
        return lemmatized_content
    except Exception as e:
        st.error(f"Error in text preprocessing: {e}")
        return content  # Return original text if preprocessing fails

@st.cache_resource
def load_model():
    """Load the saved model and vectorizer with caching for performance"""
    try:
        with open('saved_models/logistic_regression_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('saved_models/tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found! Please ensure the model is trained and saved.")
        return None, None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def predict_news(text, model, vectorizer):
    """Make prediction on the input text"""
    if not text.strip():
        return None, None
    
    try:
        # Preprocess the text
        processed_text = lemmatizing(text)
        
        if not processed_text.strip():
            return None, None
        
        # Transform using saved vectorizer
        text_vector = vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = model.predict(text_vector)[0]
        confidence = model.predict_proba(text_vector)[0].max()
        
        result = "Fake News" if prediction == 1 else "Real News"
        return result, confidence
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None, None

def main():
    # Page configuration
    st.set_page_config(
        page_title="Fake News Detector",
        page_icon="📰",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .fake-news {
        background-color: #ffebee;
        color: #c62828;
        border: 2px solid #c62828;
    }
    .real-news {
        background-color: #e8f5e8;
        color: #2e7d32;
        border: 2px solid #2e7d32;
    }
    .confidence-meter {
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">📰 Fake News Detector</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("About This App")
        st.write("""
        This application uses a machine learning model to detect fake news articles.
        
        **How it works:**
        1. Enter a news article text
        2. The text is preprocessed (cleaned, lemmatized)
        3. TF-IDF vectorization is applied
        4. Logistic Regression model makes prediction
        
        **Model Performance:**
        - Trained on 20,000 news articles
        - Uses TF-IDF + Logistic Regression
        """)
        
        st.header("Instructions")
        st.write("""
        1. Paste or type a news article in the text area
        2. Click 'Analyze Article' to get prediction
        3. View the result and confidence score
        """)
    
    # Load model
    model, vectorizer = load_model()
    
    if model is None or vectorizer is None:
        st.error("❌ Unable to load the model. Please check if the model files exist.")
        st.stop()
    
    # Check NLTK tools initialization
    lemmatizer, stop_words = init_nltk_tools()
    if lemmatizer is None or stop_words is None:
        st.error("❌ Unable to initialize NLTK tools. Some features may not work properly.")
    
    # Main content area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.header("Enter News Article")
        
        # Text input options
        input_method = st.radio("Choose input method:", ["Type/Paste Text", "Upload File"])
        
        article_text = ""
        
        if input_method == "Type/Paste Text":
            # Check for sample text in session state
            default_text = st.session_state.get('sample_text', '')
            article_text = st.text_area(
                "Paste your news article here:",
                value=default_text,
                height=300,
                placeholder="Enter the news article text here..."
            )
        else:
            uploaded_file = st.file_uploader("Choose a text file", type=['txt'])
            if uploaded_file is not None:
                try:
                    article_text = str(uploaded_file.read(), "utf-8")
                    st.text_area("File content:", article_text, height=200, disabled=True)
                except Exception as e:
                    st.error(f"Error reading file: {e}")
        
        # Prediction button
        if st.button("🔍 Analyze Article", type="primary", use_container_width=True):
            if article_text.strip():
                with st.spinner("Analyzing article..."):
                    result, confidence = predict_news(article_text, model, vectorizer)
                
                if result is not None:
                    # Display result
                    if result == "Fake News":
                        st.markdown(
                            f'<div class="prediction-box fake-news">⚠️ FAKE NEWS DETECTED</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f'<div class="prediction-box real-news">✅ REAL NEWS DETECTED</div>',
                            unsafe_allow_html=True
                        )
                    
                    # Confidence meter
                    st.markdown('<div class="confidence-meter">', unsafe_allow_html=True)
                    st.metric("Confidence Score", f"{confidence:.2%}")
                    st.progress(confidence)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Additional info
                    st.info(f"**Prediction:** {result} with {confidence:.2%} confidence")
                    
                    # Debug information
                    with st.expander("🔍 Debug Information"):
                        processed_text = lemmatizing(article_text)
                        st.write("**Processed text:**")
                        st.text_area("After preprocessing:", processed_text, height=100, disabled=True)
                        
                        # Show prediction probabilities
                        text_vector = vectorizer.transform([processed_text])
                        probabilities = model.predict_proba(text_vector)[0]
                        st.write("**Prediction Probabilities:**")
                        st.write(f"Real News: {probabilities[0]:.4f} ({probabilities[0]*100:.2f}%)")
                        st.write(f"Fake News: {probabilities[1]:.4f} ({probabilities[1]*100:.2f}%)")
                        
                        # Text statistics
                        st.write("**Text Statistics:**")
                        st.write(f"Original length: {len(article_text)} characters")
                        st.write(f"Processed length: {len(processed_text)} characters")
                        st.write(f"Words after processing: {len(processed_text.split())}")
                    
                else:
                    st.warning("Unable to analyze the text. Please check if the text contains meaningful content.")
            else:
                st.warning("Please enter some text to analyze.")
    
    with col2:
        st.header("Article Stats")
        
        if article_text.strip():
            # Basic text statistics
            word_count = len(article_text.split())
            char_count = len(article_text)
            
            st.metric("Word Count", word_count)
            st.metric("Character Count", char_count)
            
            # Processed text preview
            if word_count > 0:
                processed_preview = lemmatizing(article_text)
                st.subheader("Processed Text Preview")
                st.text_area(
                    "After preprocessing:",
                    processed_preview[:200] + "..." if len(processed_preview) > 200 else processed_preview,
                    height=150,
                    disabled=True
                )
        
        # Sample articles for testing
        st.header("Sample Articles")
        st.subheader("Try these examples:")
        
        # More realistic samples
        sample_fake = """SHOCKING: Government officials caught hiding cancer cure from public! Big Pharma doesn't want you to know about this ONE simple trick that doctors HATE! This miracle plant found in your backyard can cure ALL diseases! Share before they delete this!"""
        
        sample_real = """Reuters - The Federal Reserve announced Wednesday it would maintain its current interest rate policy following a two-day meeting of the Federal Open Market Committee. Fed Chair Jerome Powell cited ongoing economic uncertainty and inflation concerns as key factors in the decision. The central bank will continue monitoring economic indicators closely."""
        
        if st.button("Load Fake News Sample", use_container_width=True):
            st.session_state.sample_text = sample_fake
            st.rerun()
        
        if st.button("Load Real News Sample", use_container_width=True):
            st.session_state.sample_text = sample_real
            st.rerun()
        
        if st.button("Clear Text", use_container_width=True):
            if 'sample_text' in st.session_state:
                del st.session_state.sample_text
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using Streamlit | Model: Logistic Regression + TF-IDF",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
