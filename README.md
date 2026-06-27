# Phishing URL Detection System

A comprehensive full-stack web application and deep learning pipeline designed to detect phishing and malicious URLs. This project integrates a custom-trained neural network with a Flask-based web interface and a MySQL database to manage users, track URL verification requests, and provide real-time security analysis.

## Project Overview

The primary goal of this project is to enhance web security by accurately classifying URLs as either legitimate or threats. It achieves this by employing a dual-input deep learning model that combines character-level URL sequence analysis (using LSTM layers and FastText embeddings) with extensive numerical feature extraction (such as character continuation rates, special character ratios, and structural web properties).

## Features & Functionality

- **Real-Time URL Prediction:** Users can enter any URL into the system to instantly analyze its safety based on live feature extraction and model inference.
- **Dual-Input Deep Learning Model:** A robust TensorFlow/Keras model that utilizes Recurrent Neural Networks (LSTM) with Attention mechanisms for sequential character data, combined with dense layers for engineered numerical features.
- **Advanced Feature Engineering:** Dynamically extracts over 30 features from live URLs using `BeautifulSoup` and `requests`. Features include HTTPS presence, domain-title match scores, external references, iframe counts, and the presence of sensitive keywords (e.g., bank, pay).
- **Web Portal with Role Management:** A Flask web application supporting user authentication (login/signup) with distinct dashboards for Admins and regular Users.
- **Threat Database:** Admins can manually add known threats to the MySQL database, bypassing model inference for known malicious sites. Users can submit URLs for review and track their request status.

## Pipeline & Architecture

1. **Data Preprocessing & Training (`threat_detection.py`)**
   - Trained on the PhiUSIIL Phishing URL Dataset.
   - Implements text normalization (removing TLDs, HTML entities, and non-ASCII characters).
   - Utilizes statistical feature selection via ANOVA and Chi-Square tests to eliminate noisy or uninformative features.
   - Performs character-level tokenization and applies FastText embeddings.
   - Addresses class imbalance using Random Under-Sampling to ensure robust model performance.

2. **Inference Engine (`predict.py`)**
   - Contains live feature extraction functions that parse the live webpage structure and URL syntax on the fly.
   - Processes and pads the text sequences to match the training distribution.
   - Feeds the preprocessed data into the saved Keras `.h5` model for binary classification.

3. **Web Application (`main.py`)**
   - Built with Flask to serve the user interface and handle routing.
   - Uses a MySQL backend (`besave` database) for persistent storage of user credentials, site requests, and a blacklist of verified threats.

## Technologies Used

- **Machine Learning & NLP:** TensorFlow, Keras, Scikit-Learn, Gensim (FastText), Imbalanced-learn
- **Backend & Web:** Python, Flask, MySQL (`mysql-connector-python`)
- **Data Scraping & Parsing:** BeautifulSoup (`bs4`), `tldextract`, Requests, `urllib`
- **Data Manipulation:** Pandas, NumPy
