"""
SentimentScope - NLP-powered sentiment analysis tool.
Analyzes text sentiment using lexicon-based approach with negation handling.
Supports batch processing and confidence scoring.
"""

import re
import json
from collections import Counter
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)


class SentimentAnalyzer:
    """Lexicon-based sentiment analyzer with negation and intensifier handling."""

    def __init__(self):
        self.positive_words = {
            "good": 1.0, "great": 1.5, "excellent": 2.0, "amazing": 2.0, "awesome": 2.0,
            "fantastic": 2.0, "wonderful": 2.0, "love": 1.5, "like": 0.8, "happy": 1.5,
            "joy": 1.5, "joyful": 1.5, "best": 1.8, "better": 1.2, "beautiful": 1.5,
            "perfect": 2.0, "brilliant": 1.8, "superb": 1.8, "delightful": 1.5,
            "pleasant": 1.2, "enjoy": 1.3, "enjoyable": 1.3, "positive": 1.0,
            "success": 1.3, "successful": 1.3, "win": 1.2, "winning": 1.2,
            "recommend": 1.2, "recommended": 1.2, "impressive": 1.5, "outstanding": 2.0,
            "remarkable": 1.5, "fabulous": 1.8, "marvelous": 1.8, "terrific": 1.5,
            "glad": 1.2, "pleased": 1.2, "satisfied": 1.3, "grateful": 1.5,
            "thankful": 1.3, "appreciate": 1.2, "exciting": 1.5, "excited": 1.5,
            "fun": 1.0, "cool": 1.0, "nice": 1.0, "sweet": 1.0, "lovely": 1.5,
            "incredible": 1.8, "magnificent": 1.8, "stunning": 1.5, "gorgeous": 1.5,
            "help": 0.5, "helpful": 1.2, "easy": 0.8, "fast": 0.8, "efficient": 1.2,
            "smooth": 1.0, "clean": 0.8, "fresh": 0.8, "bright": 0.8, "warm": 0.8,
        }

        self.negative_words = {
            "bad": -1.0, "terrible": -2.0, "awful": -2.0, "horrible": -2.0, "hate": -1.5,
            "dislike": -1.0, "sad": -1.5, "angry": -1.5, "mad": -1.2, "worst": -1.8,
            "worse": -1.2, "poor": -1.3, "disappointing": -1.5, "disappointed": -1.5,
            "frustrating": -1.5, "frustrated": -1.5, "annoying": -1.3, "annoyed": -1.3,
            "boring": -1.2, "bored": -1.0, "dull": -1.0, "ugly": -1.3, "broken": -1.2,
            "fail": -1.3, "failed": -1.3, "failure": -1.5, "losing": -1.2, "lost": -1.0,
            "negative": -1.0, "wrong": -1.0, "error": -1.2, "bug": -1.0, "slow": -0.8,
            "difficult": -1.0, "hard": -0.8, "confusing": -1.2, "confused": -1.0,
            "painful": -1.5, "pain": -1.2, "sick": -1.2, "tired": -0.8, "exhausted": -1.2,
            "stressed": -1.3, "worried": -1.2, "anxious": -1.3, "depressed": -1.8,
            "lonely": -1.3, "unhappy": -1.5, "miserable": -1.8, "pathetic": -1.5,
            "useless": -1.5, "worthless": -1.5, "boring": -1.2, "ridiculous": -1.3,
            "stupid": -1.3, "dumb": -1.2, "mess": -1.2, "messy": -1.0, "dirty": -1.0,
            "dark": -0.5, "cold": -0.5, "noisy": -1.0, "expensive": -0.8, "cheap": -0.8,
        }

        self.negations = {"not", "no", "never", "n't", "cannot", "dont", "doesnt", "didnt", "isnt", "wasnt", "arent", "wont", "cant"}

        self.intensifiers = {"very": 1.5, "really": 1.3, "extremely": 1.8, "so": 1.2, "too": 1.2, "quite": 1.1, "incredibly": 1.6, "absolutely": 1.5, "totally": 1.3, "completely": 1.3}

    def preprocess(self, text):
        text = text.lower()
        text = re.sub(r"n't", " not", text)
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def analyze(self, text):
        tokens = self.preprocess(text)
        if not tokens:
            return {"sentiment": "neutral", "score": 0.0, "confidence": 0.0, "details": []}

        total_score = 0.0
        details = []
        positive_count = 0
        negative_count = 0

        for i, token in enumerate(tokens):
            score = 0.0
            word = token

            # Check for negation in previous 2 words
            negated = False
            for j in range(max(0, i - 2), i):
                if tokens[j] in self.negations:
                    negated = True
                    break

            # Check for intensifier in previous word
            multiplier = 1.0
            if i > 0 and tokens[i - 1] in self.intensifiers:
                multiplier = self.intensifiers[tokens[i - 1]]

            if word in self.positive_words:
                score = self.positive_words[word] * multiplier
                if negated:
                    score = -score * 0.7
                positive_count += 1 if not negated else 0
                negative_count += 1 if negated else 0
                details.append({"word": word, "type": "positive" if not negated else "negative (negated)", "score": round(score, 2)})
            elif word in self.negative_words:
                score = self.negative_words[word] * multiplier
                if negated:
                    score = -score * 0.7
                negative_count += 1 if not negated else 0
                positive_count += 1 if negated else 0
                details.append({"word": word, "type": "negative" if not negated else "positive (negated)", "score": round(score, 2)})

            total_score += score

        # Normalize score to [-1, 1]
        max_possible = len(tokens) * 2.0
        normalized = total_score / max_possible if max_possible > 0 else 0.0
        normalized = max(-1.0, min(1.0, normalized))

        # Determine sentiment
        if normalized > 0.1:
            sentiment = "positive"
        elif normalized < -0.1:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        # Confidence based on signal words found
        signal_words = positive_count + negative_count
        confidence = min(1.0, signal_words / max(len(tokens) * 0.3, 1))

        return {
            "sentiment": sentiment,
            "score": round(normalized, 3),
            "confidence": round(confidence, 3),
            "positive_words": positive_count,
            "negative_words": negative_count,
            "total_words": len(tokens),
            "details": details,
        }

    def analyze_batch(self, texts):
        results = [self.analyze(t) for t in texts]
        pos = sum(1 for r in results if r["sentiment"] == "positive")
        neg = sum(1 for r in results if r["sentiment"] == "negative")
        neu = sum(1 for r in results if r["sentiment"] == "neutral")
        return {
            "results": results,
            "summary": {"positive": pos, "negative": neg, "neutral": neu, "total": len(results)},
        }


analyzer = SentimentAnalyzer()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    text = data.get("text", "")
    result = analyzer.analyze(text)
    return jsonify(result)


@app.route("/analyze_batch", methods=["POST"])
def analyze_batch():
    data = request.json
    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "No texts provided"}), 400
    result = analyzer.analyze_batch(texts)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5003)
