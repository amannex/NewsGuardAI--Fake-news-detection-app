# NewsGuard AI: Fake News Detection using Explainable AI (XAI)

NewsGuard AI is an end-to-end web platform and browser extension designed to detect fake news using Deep Learning. Going beyond a simple "Fake" or "Real" binary classification, this system utilizes **Explainable AI (LIME)** to visualize *why* the model made its decision, highlighting specific words that influenced the prediction.

## 🌐 Demo
**The live demo is currently offline.** The [web page](https://news-guard-ai-fake-news-detection-a.vercel.app/) opens, but its prediction backend is not running, so it cannot check articles. To try the project, run the backend locally with the steps below.

## 🌟 Key Features
- **Deep Learning Core**: Built on a Bidirectional LSTM (BiLSTM) model trained on about 30,000 English news articles.
- **Explainable AI (XAI)**: Uses LIME (Local Interpretable Model-Agnostic Explanations) to provide human-readable visualizations of the model's decision-making process.
- **Modern Web Interface**: A beautifully designed, responsive Light Theme frontend with real-time text analysis.
- **Browser Extension**: Includes a Chrome/Edge extension that allows users to seamlessly analyze text highlighted on any webpage.

## 🛠️ Tech Stack
- **Backend**: Python, FastAPI, TensorFlow/Keras, LIME, Pandas
- **Frontend**: Vanilla HTML5, CSS3, JavaScript (No complex build tools required)
- **Extension**: Chrome Manifest V3, HTML/JS/CSS
- **Model**: Bidirectional LSTM (BiLSTM)
- **Dataset**: [GonzaloA/fake_news](https://huggingface.co/datasets/GonzaloA/fake_news), cleaned

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed. 

### 2. Backend Setup
1. Open your terminal and navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 3. Model Training (Optional, if you need to retrain)
1. Download `train`, `validation` and `test` from the [fake_news dataset](https://huggingface.co/datasets/GonzaloA/fake_news/tree/main/data) (about 65 MB).
2. Save them as `train.parquet`, `validation.parquet` and `test.parquet` in `backend/data/`.
3. Run `python model/train.py`. It saves the model, the tokenizer and `metrics.json`.

### 4. Running the Application
1. **Start the FastAPI Backend**:
   Ensure your virtual environment is activated, then run:
   ```bash
   uvicorn app:app --reload
   ```
   The API will be available at `http://127.0.0.1:8000`.

2. **Serve the Frontend**:
   In `frontend/script.js`, set `API_URL` to `http://127.0.0.1:8000/predict`. For the extension, do the same in `extension/popup.js`.

   Open a new terminal, navigate to the `frontend/` directory, and run a simple HTTP server:
   ```bash
   python -m http.server 8080
   ```
   Visit `http://localhost:8080` in your browser to view the app!

---

## 🧩 Installing the Browser Extension
1. Open Google Chrome or Microsoft Edge.
2. Navigate to `chrome://extensions/` (or `edge://extensions/`).
3. Enable **Developer mode** in the top right corner.
4. Click **Load unpacked** and select the `extension/` folder located in this repository.
5. The NewsGuard AI icon will appear in your browser. Click it to paste and analyze news seamlessly! (Ensure the FastAPI backend is running for it to work).

---

## 📊 Results and Limits

Tested on 3,767 articles kept out of training:

| Model | Accuracy | Fake caught | Real kept |
|---|---|---|---|
| BiLSTM | 98.0% | 97.3% | 98.5% |
| Simple baseline (TF-IDF + logistic regression) | 97.0% | 96.3% | 97.5% |

**The first version had learned a shortcut.** Nearly every real article in the data comes from Reuters and says so. Adding "WASHINGTON (Reuters) -" to a fake article made that model call it real every time, and removing it left only 10% of real articles recognised. Publisher marks are now removed before training and prediction, and the same test no longer changes the results.

**It judges writing style, not truth.** The real articles all come from one news agency, so the model learned "sounds like a news agency" against "sounds like a partisan blog". A false claim written in a formal news style can still be called real, and a true story written casually can be called fake. Do not use it to decide whether a story is true.

## 🧠 How the XAI Works
When text is submitted, the BiLSTM generates a confidence score for whether the text is Real or Fake. Simultaneously, the LIME explainer perturbs the text (removes words systematically) to see how the prediction changes. 
* Words highlighted in **Green** pushed the model towards "REAL".
* Words highlighted in **Red** pushed the model towards "FAKE".
* The darker the opacity, the stronger the influence of that word.

---
**Developed by the NewsGuard AI Team** 
*(Aditya Tiwari, Aman, Apoorv Chaturvedi, Anuj Pandey)*
