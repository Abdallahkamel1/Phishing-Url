# AI-Powered Cybersecurity Threat Detection

An end-to-end Machine Learning project that leverages **Deep Learning** and **Natural Language Processing (NLP)** to analyze and classify URLs, identifying phishing attempts, malicious websites, and cyber threats in real-time. This repository contains the complete ML pipeline—from feature engineering and model training to evaluation—along with the Flask-based web application serving as the production environment for the model.

## Machine Learning Architecture & Pipeline

### 1. Robust Feature Engineering Strategy
The core of this AI model relies on an extensive, custom-built feature extraction pipeline that deeply analyzes incoming URLs. Rather than relying solely on raw text, the model computes **34 distinct topological and lexical features**, including:
* **Lexical Analysis**: URL character probability, continuation rates, digit/letter ratios, and special character frequencies.
* **Structural Metrics**: Subdomain counts, TLD extraction, and query parameter complexity.
* **Content & DOM Analysis**: The pipeline actively crawls the target URL to extract features like iframe counts, external form submissions, presence of password fields, social network links, and copyright info.
* **Semantic Matching**: Utilizes Jaccard Similarity to compare domain tokens against webpage titles to detect typosquatting and domain spoofing.

### 2. Deep Learning Model & Embeddings
* **NLP Tokenization**: The URL string itself is preprocessed, tokenized, and padded into fixed-length sequences to be fed into the neural network, capturing sequential patterns of malicious URLs.
* **Multi-Modal Input Architecture**: The neural network is designed to accept two distinct inputs:
  1. The tokenized sequential data of the URL string.
  2. The 34-dimensional dense feature vector representing the statistical and content-based properties of the URL.
* **Model Checkpoints**: The final trained model (`my_model.h5`), tokenizer (`tokenizer.pkl`), and label encoders (`label_encoder.pkl`) are serialized for efficient edge deployment.

### 3. Model Training & Validation (`threat_detection.ipynb`)
* Explored multiple network topologies to balance computational efficiency with detection accuracy.
* Addressed class imbalances in threat detection datasets through robust sampling strategies.
* Analyzed loss and accuracy curves to prevent overfitting while ensuring maximum recall for malicious URLs.

## Application & Edge Deployment

While the core of the project is the deep learning model, it includes a fully functional, database-backed **Flask application** demonstrating how the AI can be deployed in a real-world security product.

* **Real-time Inference Engine**: The Flask backend directly hooks into the TensorFlow/Keras prediction pipeline. When a user submits a URL, the system dynamically crawls the URL, computes the 34 features on the fly, and runs the inference engine in milliseconds.
* **Role-Based Access Control (RBAC)**: A comprehensive dashboard system separating standard users from Security Administrators.
* **Threat Intelligence Database**: A MySQL integration allowing administrators to manually review flagged URLs, approve legitimate sites, and expand the known-threat database.

## Repository Structure

* **`/ml_model`**: The core AI engineering workspace. Contains the training notebooks, the inference script (`predict.py`), the trained `.h5` model, serialized tokenizers, and the `requirements.txt` for the data science environment.
* **`main.py`**: The Flask application entry point, handling routing, database connections, and triggering the ML inference pipeline.
* **`/templates` & `/static`**: Frontend assets and Jinja2 templates for the user and admin dashboards.

## Getting Started

### 1. Machine Learning Environment
To run or fine-tune the model, navigate to the `ml_model` directory and install the required data science dependencies:
```bash
cd ml_model
pip install -r requirements.txt
```

### 2. Running the Production App
Ensure you have MySQL running and a database named `besave` configured. Then install the backend requirements and run the Flask server:
```bash
pip install Flask flask-table mysql-connector-python requests beautifulsoup4 tldextract tensorflow
python main.py
```
