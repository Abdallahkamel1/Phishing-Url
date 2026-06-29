import os
import pickle
import string
import sklearn
import requests
import tldextract

with open(os.path.join(os.path.dirname(__file__), 'tokenizer.pkl'), 'rb') as handle:
       loaded_tokenizer = pickle.load(handle)
with open(os.path.join(os.path.dirname(__file__), 'label_encoder.pkl'), 'rb') as file:
    loaded_label_encoder = pickle.load(file)       

import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from tensorflow.keras.utils import pad_sequences # type: ignore
from urllib.parse import urljoin, urlparse
from collections import Counter
from bs4 import BeautifulSoup # type: ignore

model = tf.keras.models.load_model(os.path.join(os.path.dirname(__file__), 'my_model.h5'))

def preprocess_text(Domain):
    if "www." in Domain:
      text = Domain.replace("www.","")
    else:
        text = Domain    
    return text

def tokenize_pad(text,tokenizer):
    sequence = tokenizer.texts_to_sequences(text)
    padded_sequence = pad_sequences(sequence , maxlen = 104 , padding = "post")
    return padded_sequence

def char_continuation_rate(url):
    # Parse the URL
    parsed_url = urlparse(url)
    # Extract the full URL string (excluding scheme)
    url_string = parsed_url.netloc + parsed_url.path
    if len(url_string) < 2:
        return 0.0
    # Calculate continuation rate
    continuation_count = 0
    for i in range(1, len(url_string)):
        if url_string[i] == url_string[i - 1]:
            continuation_count += 1

    continuation_rate = continuation_count / (len(url_string) - 1)
    return continuation_rate

def calculate_char_prob(url):
    # Count the frequency of each character in the URL
    char_count = Counter(url)
    # Calculate the total number of characters in the URL
    total_chars = len(url)
    # Calculate the probability of each character
    char_probabilities = {char: count / total_chars for char, count in char_count.items()}
    # Calculate the average probability of characters
    average_prob = sum(char_probabilities.values()) / len(char_probabilities)
    return average_prob

def count_subdomains(url):
    parsed_url = urlparse(url)
    # Extract the domain part
    domain = parsed_url.netloc
    # Split the domain by '.'
    domain_parts = domain.split('.')
    # Exclude the top-level domain (TLD) and second-level domain (SLD)
    num_subdomains = len(domain_parts) - 2 if len(domain_parts) > 2 else 0
    return num_subdomains

def count_letters_in_url(url):
    # Parse the URL
    parsed_url = urlparse(url)
    # Combine the netloc and path parts of the URL
    url_string = parsed_url.netloc + parsed_url.path
    # Count the number of letters in the URL string
    num_letters = sum(1 for char in url_string if char.isalpha())
    return num_letters

def calculate_letter_ratio(url):
    # Parse the URL
    parsed_url = urlparse(url)
    # Combine the netloc and path parts of the URL
    url_string = parsed_url.netloc + parsed_url.path
    # Count the number of letters in the URL string
    num_letters = sum(1 for char in url_string if char.isalpha())
    # Calculate the letter ratio
    letter_ratio = num_letters / len(url_string) if len(url_string) > 0 else 0
    return letter_ratio

def calculate_digit_ratio(url):
    # Parse the URL
    parsed_url = urlparse(url)
    # Combine the netloc and path parts of the URL
    url_string = parsed_url.netloc + parsed_url.path
    # Count the number of digits in the URL string
    num_digits = sum(1 for char in url_string if char.isdigit())
    # Calculate the digit ratio
    digit_ratio = num_digits / len(url_string) if len(url_string) > 0 else 0
    return digit_ratio

def count_question_marks(url):
    # Parse the URL
    parsed_url = urlparse(url)
    # Combine the netloc and path parts of the URL, including query and fragment
    url_string = parsed_url.geturl()
    # Count the number of question marks in the URL string
    num_question_marks = url_string.count('?')
    return num_question_marks

def count_special_chars(url):
    # Define a set of special characters
    special_chars = set(string.punctuation) - {'.', '/', ':'}
    # Parse the URL
    parsed_url = urlparse(url)
    # Combine the netloc and path parts of the URL
    url_string = parsed_url.geturl()
    # Count the number of special characters in the URL string
    num_special_chars = sum(1 for char in url_string if char in special_chars)
    return num_special_chars

def calculate_special_char_ratio(url):
    # Define a set of special characters
    special_chars = set(string.punctuation) - {'.', '/', ':'}
    # Parse the URL
    parsed_url = urlparse(url)
    # Combine the netloc and path parts of the URL
    url_string = parsed_url.geturl()
    # Count the number of special characters in the URL string
    num_special_chars = sum(1 for char in url_string if char in special_chars)
    # Calculate the special character ratio
    special_char_ratio = num_special_chars / len(url_string) if len(url_string) > 0 else 0
    return special_char_ratio

def is_https(url):
    # Parse the URL
    parsed_url = urlparse(url)
    # Check if the scheme is 'https'
    if parsed_url.scheme == 'https':
        return 1
    else:
        return 0

def count_lines_of_code(url):
    try:
        # Send a GET request to the URL
        response = requests.get(url)
        # Check if the request was successful
        if response.status_code == 200:
            # Get the content of the response (HTML of the page)
            page_content = response.text
            # Split the content into lines
            lines = page_content.splitlines()
            # Return the number of lines in the page content
            return len(lines)
        else:
            print(f"Failed to retrieve content from URL: {url}")
            return 0
    except Exception as e:
        print(f"An error occurred: {e}")
        return 0
    
    
def has_title(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Check for the presence of the <title> tag
        title_tag = soup.title
        if title_tag is not None and title_tag.string is not None:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def jaccard_similarity(set1, set2):
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    return len(intersection) / len(union)

def calculate_domain_title_match_score(url):
    try:
        # Parse the URL to extract the domain
        parsed_url = urlparse(url)
        domain = parsed_url.netloc

        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        # Extract the title of the webpage
        title_tag = soup.title
        if title_tag is None or title_tag.string is None:
            return 0.0

        title = title_tag.string

        # Tokenize the domain and title
        domain_tokens = set(domain.split('.'))
        title_tokens = set(title.lower().split())

        # Calculate the Jaccard similarity index
        score = jaccard_similarity(domain_tokens, title_tokens)
        return score
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0.0
    
def calculate_url_title_match_score(url):
    try:
        # Parse the URL to extract the path
        parsed_url = urlparse(url)
        url_path = parsed_url.path.strip('/').replace('-', ' ').replace('_', ' ')

        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        # Extract the title of the webpage
        title_tag = soup.title
        if title_tag is None or title_tag.string is None:
            return 0.0

        title = title_tag.string.lower()

        # Tokenize the URL path and title
        path_tokens = set(url_path.split())
        title_tokens = set(title.split())

        # Calculate the Jaccard similarity index
        score = jaccard_similarity(path_tokens, title_tokens)
        return score
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0.0
    
def has_favicon(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Check for the presence of <link> tag with rel="icon" or rel="shortcut icon"
        favicon = soup.find('link', rel=lambda rel: rel and 'icon' in rel.lower())
        if favicon is not None:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def check_robots_txt(url):
    try:
        # Parse the URL to get the domain
        parsed_url = urlparse(url)
        domain = f"{parsed_url.scheme}://{parsed_url.netloc}"
        # Construct the robots.txt URL
        robots_txt_url = f"{domain}/robots.txt"
        # Fetch the content of the robots.txt file
        response = requests.get(robots_txt_url)
        # Check if the robots.txt file exists
        if response.status_code == 200:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching robots.txt: {e}")
        return 0

def is_responsive(url):
    try:
        # Send a GET request to the URL
        response = requests.get(url)
        # Check if the status code is in the range 200-299
        if 200 <= response.status_code < 300:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def has_description(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Check for the presence of <meta> tag with name="description"
        description_meta = soup.find('meta', attrs={'name': 'description'})
        if description_meta is not None and description_meta.get('content') is not None:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def count_iframes(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Count the number of <iframe> tags
        iframes = soup.find_all('iframe')
        return len(iframes)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def has_external_form_submit(url):
    try:
        # Parse the domain of the input URL
        parsed_url = urlparse(url)
        base_domain = parsed_url.netloc

        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Check for <form> tags with external action attributes
        forms = soup.find_all('form')
        for form in forms:
            action = form.get('action')
            if action:
                action_url = urlparse(action)
                if action_url.netloc and action_url.netloc != base_domain:
                    return 1
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def has_social_net_links(url):
    try:
        # List of common social network domain names
        social_networks = ["facebook.com", "twitter.com", "linkedin.com", "instagram.com", "youtube.com", "pinterest.com"]

        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Check for links containing social network domain names
        links = soup.find_all('a', href=True)
        for link in links:
            href = link['href']
            if any(social in href for social in social_networks):
                return 1
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def has_submit_button(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Check for <input> tags with type="submit"
        input_submit = soup.find_all('input', {'type': 'submit'})
        # Check for <button> tags with type="submit"
        button_submit = soup.find_all('button', {'type': 'submit'})
        # Return True if any submit buttons are found, False otherwise
        if len(input_submit) > 0 or len(button_submit) > 0:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def has_hidden_fields(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Check for <input> tags with type="hidden"
        hidden_fields = soup.find_all('input', {'type': 'hidden'})
        if len(hidden_fields) > 0:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def has_password_field(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Check for <input> tags with type="password"
        password_fields = soup.find_all('input', {'type': 'password'})
        if len(password_fields) > 0:
            return 1
        else:
            return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def has_bank_keyword(url):
    try:
        # List of common bank-related keywords
        bank_keywords = ["bank", "account", "credit", "debit", "loan", "savings", "finance", "mortgage"]
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Check if any bank-related keywords are present in the text content
        text_content = soup.get_text().lower()
        for keyword in bank_keywords:
            if keyword in text_content:
                return 1
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def has_pay_keywords(url):
    try:
        # List of common payment-related keywords
        pay_keywords = ["payment", "credit card", "debit card", "pay", "billing", "checkout", "invoice", "transaction"]
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Check if any payment-related keywords are present in the text content
        text_content = soup.get_text().lower()
        for keyword in pay_keywords:
            if keyword in text_content:
                return 1
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def has_copyright_info(url):
    try:
        # List of common copyright-related keywords
        copyright_keywords = ["copyright", "©", "all rights reserved"]

        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Check if any copyright-related keywords are present in the text content
        text_content = soup.get_text().lower()
        for keyword in copyright_keywords:
            if keyword in text_content:
                return 1
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def count_images(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Count the number of <img> tags
        images = soup.find_all('img')
        return len(images)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0

def count_js_files(url):
    try:
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')
        # Count the number of <script> tags with a src attribute
        js_files = soup.find_all('script', src=True)
        return len(js_files)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0 
    
def count_self_references(url):
    try:
        # Parse the domain of the input URL
        parsed_url = urlparse(url)
        base_domain = parsed_url.netloc
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Check for <a> tags with href attributes pointing to the same domain
        links = soup.find_all('a', href=True)
        self_references = [link['href'] for link in links if urlparse(urljoin(url, link['href'])).netloc == base_domain]
        return len(self_references)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def count_external_references(url):
    try:
        # Parse the domain of the input URL
        parsed_url = urlparse(url)
        base_domain = parsed_url.netloc
        # Fetch the content of the webpage
        response = requests.get(url)
        response.raise_for_status()
        # Parse the HTML content
        soup = BeautifulSoup(response.text, 'html.parser')

        # Check for <a> tags with href attributes pointing to a different domain
        links = soup.find_all('a', href=True)
        external_references = [link['href'] for link in links if urlparse(urljoin(url, link['href'])).netloc != base_domain]
        return len(external_references)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return 0
    
def extract_tld(url):
    # Extract the TLD using tldextract
    extracted = tldextract.extract(url)
    # Combine the suffix and domain to get the TLD
    tld = extracted.suffix
    return tld

def predict(URLtoCheck ,TLD = 231 , URLSimilarityIndex =  100.0 , CharContinuationRate= 1.0 ,  URLCharProb = 0.057973821999999994 , NoOfSubDomain = 1.0 , NoOfLettersInURL = 14.0 ,LetterRatioInURL = 0.519 ,DegitRatioInURL = 0.0 ,NoOfQMarkInURL = 0 , NoOfOtherSpecialCharsInURL = 1.0 , SpacialCharRatioInURL = 0.05 , IsHTTPS = 1, LineOfCode = 430.0 , HasTitle = 1 , DomainTitleMatchScore = 75.0 , URLTitleMatchScore = 100.0 , HasFavicon = 0 , Robots = 0 , IsResponsive = 1 , HasDescription = 0 , NoOfiFrame = 0.0 , HasExternalFormSubmit = 0 , HasSocialNet = 0 , HasSubmitButton = 0 , HasHiddenFields = 0 , HasPasswordField = 0 ,Bank = 0 , Pay = 0 , HasCopyrightInfo = 0 , NoOfImage = 9.0 , NoOfJS = 6.0 , NoOfSelfRef = 12.0 , NoOfExternalRef = 10.0 , has_https = 1):
# 1. Preprocess text input

    CharContinuationRate = char_continuation_rate(URLtoCheck)
    URLCharProb = calculate_char_prob(URLtoCheck)
    NoOfSubDomain = count_subdomains(URLtoCheck)
    NoOfLettersInURL = count_letters_in_url(URLtoCheck)
    LetterRatioInURL = calculate_letter_ratio(URLtoCheck)
    DegitRatioInURL = calculate_digit_ratio(URLtoCheck)
    NoOfQMarkInURL = count_question_marks(URLtoCheck)
    NoOfOtherSpecialCharsInURL = count_special_chars(URLtoCheck)
    SpacialCharRatioInURL = calculate_special_char_ratio(URLtoCheck)
    IsHTTPS = is_https(URLtoCheck)
    has_https = is_https(URLtoCheck)
    LineOfCode = count_lines_of_code(URLtoCheck)
    HasTitle = has_title(URLtoCheck);
    DomainTitleMatchScore = calculate_domain_title_match_score(URLtoCheck)
    URLTitleMatchScore = calculate_url_title_match_score(URLtoCheck)
    HasFavicon = has_favicon(URLtoCheck)
    Robots = check_robots_txt(URLtoCheck)
    IsResponsive = is_responsive(URLtoCheck)
    HasDescription = has_description(URLtoCheck)
    NoOfiFrame = count_iframes(URLtoCheck)
    HasExternalFormSubmit = has_external_form_submit(URLtoCheck)
    HasSocialNet = has_social_net_links(URLtoCheck)
    HasSubmitButton = has_submit_button(URLtoCheck)
    HasHiddenFields = has_hidden_fields(URLtoCheck)
    HasPasswordField = has_password_field(URLtoCheck)
    Bank = has_bank_keyword(URLtoCheck)
    Pay = has_pay_keywords(URLtoCheck)
    HasCopyrightInfo = has_copyright_info(URLtoCheck)
    NoOfImage = count_images(URLtoCheck)
    NoOfJS = count_js_files(URLtoCheck)
    NoOfSelfRef = count_self_references(URLtoCheck)
    NoOfExternalRef = count_external_references(URLtoCheck)
    
    parsed_url = urlparse(URLtoCheck)
    # Combine the netloc and path parts of the URL
    Domain =  parsed_url.netloc
    processed_text = preprocess_text(Domain)
    tld = extract_tld(URLtoCheck)
    #TLD = loaded_label_encoder.transform(tld)
    TLD = 231
    print(f"CharContinuationRate: {CharContinuationRate}\n")
    print(f"URLCharProb: {URLCharProb}\n")
    print(f"NoOfSubDomain: {NoOfSubDomain}\n")
    print(f"NoOfLettersInURL: {NoOfLettersInURL}\n")
    print(f"LetterRatioInURL: {LetterRatioInURL}\n")
    print(f"DegitRatioInURL: {DegitRatioInURL}\n")
    print(f"NoOfQMarkInURL: {NoOfQMarkInURL}\n")
    print(f"NoOfOtherSpecialCharsInURL: {NoOfOtherSpecialCharsInURL}\n")
    print(f"SpacialCharRatioInURL: {SpacialCharRatioInURL}\n")
    print(f"IsHTTPS: {IsHTTPS}\n")
    print(f"LineOfCode: {LineOfCode}\n")
    print(f"HasTitle: {HasTitle}\n")
    print(f"DomainTitleMatchScore: {DomainTitleMatchScore}\n")
    print(f"URLTitleMatchScore: {URLTitleMatchScore}\n")
    print(f"HasFavicon: {HasFavicon}\n")
    print(f"Robots: {Robots}\n")
    print(f"IsResponsive: {IsResponsive}\n")
    print(f"HasDescription: {HasDescription}\n")
    print(f"NoOfiFrame: {NoOfiFrame}\n")
    print(f"HasExternalFormSubmit: {HasExternalFormSubmit}\n")
    print(f"HasSocialNet: {HasSocialNet}\n")
    print(f"HasSubmitButton: {HasSubmitButton}\n")
    print(f"HasHiddenFields: {HasHiddenFields}\n")
    print(f"HasPasswordField: {HasPasswordField}\n")
    print(f"Bank: {Bank}\n")
    print(f"Pay: {Pay}\n")
    print(f"HasCopyrightInfo: {HasCopyrightInfo}\n")
    print(f"NoOfImage: {NoOfImage}\n")
    print(f"NoOfJS: {NoOfJS}\n")
    print(f"NoOfSelfRef: {NoOfSelfRef}\n")
    print(f"NoOfExternalRef: {NoOfExternalRef}\n")
    # 2. Tokenize and pad text input
    # Fix: Wrap `processed_text` in a list
    sequence = loaded_tokenizer.texts_to_sequences([processed_text])  # Fix shape issue
    padded_sequence = pad_sequences(sequence, maxlen=104, padding="post")

    # Ensure `padded_sequence` has correct batch shape (1, sequence_length)
    padded_sequence = np.array(padded_sequence)  # Ensuring correct format

    # 3. Convert additional numerical features into NumPy array
    other_features_input = np.array([TLD, URLSimilarityIndex, CharContinuationRate,
       URLCharProb, NoOfSubDomain, NoOfLettersInURL, LetterRatioInURL,
       DegitRatioInURL, NoOfQMarkInURL, NoOfOtherSpecialCharsInURL,
       SpacialCharRatioInURL, IsHTTPS, LineOfCode, HasTitle,
       DomainTitleMatchScore, URLTitleMatchScore, HasFavicon, Robots,
       IsResponsive, HasDescription, NoOfiFrame, HasExternalFormSubmit,
       HasSocialNet, HasSubmitButton, HasHiddenFields,
       HasPasswordField, Bank, Pay, HasCopyrightInfo, NoOfImage,
       NoOfJS, NoOfSelfRef, NoOfExternalRef,  has_https]).reshape(1,-1)  # Shape: (1, num_features)
    
    # 4. Prepare inputs for the model
    model_input = [padded_sequence, other_features_input]

    # 5. Make prediction
    prediction = model.predict(model_input)

    return prediction