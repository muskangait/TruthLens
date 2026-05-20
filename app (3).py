from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle, string, requests, os
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

app = Flask(__name__, static_folder='static')
CORS(app)

# ── Load trained model ────────────────────────────────────────────────
model      = pickle.load(open("model.pkl",      "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ── API KEY (loaded from environment, never hardcoded) ────────────────
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")

# ── Text cleaner (same as train.py) ──────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return " ".join(w for w in text.split() if w not in stop_words)

# ════════════════════════════════════════════════════
# LAYER 1 — Rule-based fact check
# ════════════════════════════════════════════════════
KNOWN_FACTS = {
    "pm of india":                 "narendra modi",
    "prime minister of india":     "narendra modi",
    "president of india":          "droupadi murmu",
    "president of usa":            "donald trump",
    "president of united states":  "donald trump",
    "capital of india":            "new delhi",
    "capital of usa":              "washington",
    "capital of france":           "paris",
    "capital of japan":            "tokyo",
    "capital of china":            "beijing",
    "capital of russia":           "moscow",
    "capital of uk":               "london",
    "capital of australia":        "canberra",
    "ceo of tesla":                "elon musk",
    "ceo of apple":                "tim cook",
    "founder of microsoft":        "bill gates",
    "largest democracy":           "india",
}

FAKE_PATTERNS = [
    "cure for all diseases", "miracle cure",
    "they don't want you to know", "secret society",
    "government hiding", "deep state exposed",
    "doctors are shocked", "you won't believe",
    "illuminati confirmed", "alien invasion",
    "end of the world confirmed", "wake up sheeple",
    "free iphone", "click to claim", "you have won",
]

def rule_check(text):
    low = text.lower()
    for key, val in KNOWN_FACTS.items():
        if key in low and val not in low:
            return {"verdict": "fake", "confidence": 95, "source": "Fact Check"}
    for p in FAKE_PATTERNS:
        if p in low:
            return {"verdict": "fake", "confidence": 90, "source": "Pattern Match"}
    return None

# ════════════════════════════════════════════════════
# LAYER 2 — Wikipedia check
# ════════════════════════════════════════════════════
def wiki_check(text):
    try:
        words = [w for w in text.split() if len(w) > 3]
        query = "_".join(words[:4])
        r = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{query}",
            timeout=4,
            headers={"User-Agent": "FakeNewsDetector/1.0"}
        )
        if r.status_code == 200:
            summary = r.json().get("extract", "")
            if len(summary) > 80:
                iw = set(clean_text(text).split())
                ww = set(clean_text(summary).split())
                if len(iw & ww) >= 3:
                    return {"verdict": "real", "confidence": 80, "source": "Wikipedia"}
    except:
        pass
    return None

# ════════════════════════════════════════════════════
# LAYER 3 — NewsAPI similarity check
# ════════════════════════════════════════════════════
def newsapi_check(text):
    if not NEWS_API_KEY:
        return None
    try:
        query = " ".join(text.split()[:7])
        r = requests.get("https://newsapi.org/v2/everything", params={
            "q":        query,
            "language": "en",
            "pageSize": 5,
            "sortBy":   "relevancy",
            "apiKey":   NEWS_API_KEY
        }, timeout=5)
        if r.status_code != 200:
            return None
        articles = r.json().get("articles", [])
        if not articles:
            return {"verdict": "fake", "confidence": 72, "source": "NewsAPI (no match)"}
        iw = set(clean_text(text).split())
        best = 0
        for a in articles:
            aw = set(clean_text(
                a.get("title", "") + " " + a.get("description", "")
            ).split())
            score = len(iw & aw) / max(len(iw), 1)
            if score > best:
                best = score
        if best > 0.35:
            return {"verdict": "real", "confidence": min(93, int(best * 160)), "source": "NewsAPI"}
        elif best > 0.15:
            return {"verdict": "fake", "confidence": 68, "source": "NewsAPI (low match)"}
    except:
        pass
    return None

# ════════════════════════════════════════════════════
# LAYER 4 — ML Model (always gives result)
# ════════════════════════════════════════════════════
def ml_check(text):
    vec  = vectorizer.transform([clean_text(text)])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    return {
        "verdict":    "real" if pred == 1 else "fake",
        "confidence": round(float(max(prob)) * 100, 1),
        "source":     "ML Model"
    }

# ════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    text = data['text'].strip()
    if len(text) < 5:
        return jsonify({'error': 'Text too short'}), 400
    result = (
        rule_check(text) or
        wiki_check(text) or
        newsapi_check(text) or
        ml_check(text)
    )
    return jsonify(result)

@app.route('/live-news', methods=['GET'])
def live_news():
    if not NEWS_API_KEY:
        return jsonify({'error': 'no_key'}), 400

    category = request.args.get('category', '')
    country  = request.args.get('country',  '')

    params = {"language": "en", "pageSize": 20, "apiKey": NEWS_API_KEY}
    if category:
        params["category"] = category
    if country:
        params["country"] = country

    try:
        r = requests.get(
            "https://newsapi.org/v2/top-headlines",
            params=params,
            timeout=6
        )
        if r.status_code != 200:
            return jsonify({'error': r.json().get('message', 'NewsAPI error')}), 400

        articles = [
            a for a in r.json().get("articles", [])
            if a.get("title") and a["title"] != "[Removed]"
        ]

        results = []
        for a in articles:
            text = (a.get("title", "") + " " + (a.get("description") or "")).strip()
            analysis = rule_check(text) or ml_check(text)
            results.append({
                "title":        a.get("title", ""),
                "description":  a.get("description", "") or "",
                "source":       a.get("source", {}).get("name", "Unknown"),
                "url":          a.get("url", ""),
                "publishedAt":  a.get("publishedAt", ""),
                "verdict":      analysis["verdict"],
                "confidence":   analysis["confidence"],
                "check_source": analysis["source"],
            })

        return jsonify({"articles": results, "total": len(results)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({
        'status':  'running',
        'newsapi': bool(NEWS_API_KEY)
    })

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

if __name__ == '__main__':
    print("\n✅ Server started!")
    print("👉 Open this in your browser: http://localhost:5000\n")
    app.run(debug=True, port=5000)
