# Scam Detector BD

A Streamlit chat app for checking suspicious Bangla, Banglish, and English
messages, including text extracted from PNG/JPG screenshots. Predictions are
experimental and should be verified through official channels.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The first screenshot check downloads EasyOCR's Bangla and English CPU models.
Model A and Model C are loaded on the first message check. Screenshot uploads
are limited to 5 MB.

The classifier combines Model A (20%) and Model C (80%); scores at or above
0.53 are labeled SCAM. A SAFE label is not a guarantee.