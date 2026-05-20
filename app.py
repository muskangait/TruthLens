from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle, string, requests, os, re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

app = Flask(__name__, static_folder='static')
CORS(app)

# ── Load trained model ────────────────────────────────────────────────
model      = pickle.load(open("model.pkl",      "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ── API KEYS ──────────────────────────────────────────────────────────
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "22f3c0a4962f42c1b290cf95544a9806")

# ── Text cleaner ──────────────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words and len(w) > 2]
    return " ".join(words)

def word_overlap(text_a, text_b):
    a = set(clean_text(text_a).split())
    b = set(clean_text(text_b).split())
    if not a:
        return 0
    return len(a & b) / len(a)

# ════════════════════════════════════════════════════
# LAYER 1 — NewsAPI real-time check
# ════════════════════════════════════════════════════
def newsapi_check(text):
    if not NEWS_API_KEY:
        return None
    try:
        words = [w for w in text.split() if len(w) > 3]
        query = " ".join(words[:6])

        r = requests.get("https://newsapi.org/v2/top-headlines", params={
            "q":        query,
            "language": "en",
            "pageSize": 10,
            "apiKey":   NEWS_API_KEY
        }, timeout=6)

        if r.status_code != 200:
            return None

        articles = r.json().get("articles", [])

        if not articles:
            return {
                "verdict":    "fake",
                "confidence": 65,
                "source":     "NewsAPI",
                "reason":     "No matching articles found in real news sources"
            }

        best_score = 0
        best_title = ""
        for a in articles:
            combined = (a.get("title") or "") + " " + (a.get("description") or "")
            score = word_overlap(text, combined)
            if score > best_score:
                best_score = score
                best_title = a.get("title", "")[:80]

        if best_score >= 0.30:
            return {
                "verdict":    "real",
                "confidence": min(93, int(50 + best_score * 140)),
                "source":     "NewsAPI",
                "reason":     f"Matched real news: '{best_title}'"
            }
        elif best_score >= 0.10:
            return {
                "verdict":    "fake",
                "confidence": 65,
                "source":     "NewsAPI",
                "reason":     "Low similarity to verified news articles"
            }
        else:
            return {
                "verdict":    "fake",
                "confidence": 70,
                "source":     "NewsAPI",
                "reason":     "Could not find this story in any real news source"
            }

    except Exception as e:
        print(f"[NewsAPI error] {e}")
        return None

# ════════════════════════════════════════════════════
# LAYER 2 — Wikipedia fact check
# ════════════════════════════════════════════════════
def wiki_check(text):
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action":   "query",
                "list":     "search",
                "srsearch": text,
                "format":   "json",
                "srlimit":  3,
            },
            timeout=5,
            headers={"User-Agent": "TruthLens/1.0 (student project)"}
        )

        if r.status_code != 200:
            return None

        results = r.json().get("query", {}).get("search", [])
        if not results:
            return None

        best_score = 0
        best_title = ""
        for res in results:
            snippet = re.sub(r'<[^>]+>', '', res.get("snippet", ""))
            score   = word_overlap(text, snippet)
            if score > best_score:
                best_score = score
                best_title = res.get("title", "")

        if best_score >= 0.30:
            return {
                "verdict":    "real",
                "confidence": min(88, int(50 + best_score * 120)),
                "source":     "Wikipedia",
                "reason":     f"Verified against Wikipedia: '{best_title}'"
            }

    except Exception as e:
        print(f"[Wikipedia error] {e}")

    return None

# ════════════════════════════════════════════════════
# LAYER 3 — Combined NewsAPI + Wikipedia scoring
# ════════════════════════════════════════════════════
def combined_check(text):
    if not NEWS_API_KEY:
        return None
    try:
        words = [w for w in text.split() if len(w) > 3]
        query = " ".join(words[:6])

        r1 = requests.get("https://newsapi.org/v2/top-headlines", params={
            "q": query, "language": "en", "pageSize": 10, "apiKey": NEWS_API_KEY
        }, timeout=6)

        r2 = requests.get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "list": "search",
            "srsearch": query, "format": "json", "srlimit": 3
        }, timeout=5, headers={"User-Agent": "TruthLens/1.0"})

        news_score = 0
        wiki_score = 0
        news_title = ""
        wiki_title = ""

        if r1.status_code == 200:
            for a in r1.json().get("articles", []):
                combined = (a.get("title") or "") + " " + (a.get("description") or "")
                s = word_overlap(text, combined)
                if s > news_score:
                    news_score = s
                    news_title = a.get("title", "")[:60]

        if r2.status_code == 200:
            for res in r2.json().get("query", {}).get("search", []):
                snippet = re.sub(r'<[^>]+>', '', res.get("snippet", ""))
                s = word_overlap(text, snippet)
                if s > wiki_score:
                    wiki_score = s
                    wiki_title = res.get("title", "")

        combined_score = (news_score * 0.6) + (wiki_score * 0.4)

        if combined_score >= 0.25:
            confidence = min(94, int(50 + combined_score * 150))
            reason = []
            if news_score >= 0.20:
                reason.append(f"News: '{news_title}'")
            if wiki_score >= 0.20:
                reason.append(f"Wiki: '{wiki_title}'")
            return {
                "verdict":    "real",
                "confidence": confidence,
                "source":     "NewsAPI + Wikipedia",
                "reason":     " | ".join(reason) if reason else "Matched verified sources"
            }
        elif combined_score >= 0.10:
            return {
                "verdict":    "fake",
                "confidence": 65,
                "source":     "NewsAPI + Wikipedia",
                "reason":     "Low match with verified news and Wikipedia sources"
            }
        else:
            return {
                "verdict":    "fake",
                "confidence": 72,
                "source":     "NewsAPI + Wikipedia",
                "reason":     "Could not verify this claim in any trusted source"
            }

    except Exception as e:
        print(f"[Combined check error] {e}")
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
        "source":     "ML Model",
        "reason":     "Classified by trained Naive Bayes model"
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
        newsapi_check(text)  or
        wiki_check(text)     or
        combined_check(text) or
        ml_check(text)
    )

    print(f"[predict] source={result['source']} verdict={result['verdict']} conf={result['confidence']}")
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
            text     = (a.get("title", "") + " " + (a.get("description") or "")).strip()
            analysis = ml_check(text)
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
