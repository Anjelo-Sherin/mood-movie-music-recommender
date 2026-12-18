"""Hybrid Affective NLP Engine (AuraMatch v2.0).

Maps free-form natural language mood sentences onto Russell's 2D Circumplex Model of Affect
(Valence in [0, 1], Arousal/Energy in [0, 1]) by combining:
1. Contrastive & desire clause segmentation (separating current state vs. target state).
2. Rich affective lexicon with 180+ emotional words, slang, metaphors, negation & intensifier scope.
3. Zero-shot TF-IDF Affective Prototype matching for unseen/figurative sentences.
4. Optional pretrained Hugging Face emotion transformer (`ENABLE_HF_EMOTION=true`).
"""
import os
import re
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Affective Lexicon mapping words & idioms -> (Valence, Energy, Primary Emotion)
AFFECTIVE_LEXICON: Dict[str, Tuple[float, float, str]] = {
    # High Valence, High Energy (Joy, Excitement, Uplift, Celebration)
    "happy": (0.88, 0.76, "Joy"),
    "joy": (0.92, 0.80, "Joy"),
    "joyful": (0.92, 0.80, "Joy"),
    "ecstatic": (0.96, 0.92, "Joy"),
    "cheerful": (0.86, 0.72, "Joy"),
    "excited": (0.88, 0.86, "Excitement"),
    "hyped": (0.86, 0.95, "Excitement"),
    "pumped": (0.84, 0.94, "Excitement"),
    "energetic": (0.82, 0.90, "Excitement"),
    "party": (0.88, 0.90, "Excitement"),
    "euphoric": (0.95, 0.88, "Joy"),
    "uplifting": (0.88, 0.75, "Uplift"),
    "uplifted": (0.88, 0.75, "Uplift"),
    "uplift": (0.88, 0.75, "Uplift"),
    "celebrate": (0.92, 0.86, "Joy"),
    "celebrating": (0.92, 0.86, "Joy"),
    "dancing": (0.88, 0.86, "Excitement"),
    "thrilled": (0.90, 0.88, "Excitement"),
    "fun": (0.86, 0.76, "Joy"),
    "exhilarated": (0.88, 0.92, "Excitement"),
    "main character": (0.88, 0.82, "Excitement"),
    "unstoppable": (0.88, 0.92, "Excitement"),
    "compiled": (0.86, 0.78, "Joy"),
    "shipped": (0.86, 0.80, "Joy"),
    "promoted": (0.92, 0.85, "Joy"),
    "floating": (0.80, 0.45, "Joy"),
    "sunny": (0.88, 0.70, "Joy"),
    "bright": (0.85, 0.72, "Joy"),
    "recharge": (0.84, 0.65, "Uplift"),
    "boost": (0.84, 0.78, "Uplift"),
    "inspired": (0.86, 0.76, "Uplift"),
    "inspiring": (0.86, 0.74, "Uplift"),
    "adventure": (0.84, 0.84, "Excitement"),
    "laugh": (0.90, 0.78, "Joy"),
    "funny": (0.88, 0.76, "Joy"),
    "hilarious": (0.90, 0.80, "Joy"),
    "feel good": (0.90, 0.72, "Uplift"),
    "feel-good": (0.90, 0.72, "Uplift"),
    "cheer me up": (0.88, 0.74, "Uplift"),
    "victory": (0.92, 0.88, "Joy"),
    "triumphant": (0.90, 0.88, "Joy"),

    # High Valence, Low Energy (Calm, Cozy, Peaceful, Mindful)
    "calm": (0.80, 0.25, "Calm"),
    "peaceful": (0.85, 0.22, "Calm"),
    "relaxed": (0.82, 0.28, "Calm"),
    "relax": (0.82, 0.28, "Calm"),
    "unwind": (0.82, 0.30, "Calm"),
    "chill": (0.78, 0.34, "Calm"),
    "cozy": (0.86, 0.30, "Calm"),
    "warm": (0.82, 0.35, "Calm"),
    "serene": (0.86, 0.20, "Calm"),
    "tranquil": (0.85, 0.18, "Calm"),
    "content": (0.80, 0.30, "Calm"),
    "grateful": (0.84, 0.34, "Calm"),
    "soothing": (0.84, 0.24, "Calm"),
    "gentle": (0.82, 0.28, "Calm"),
    "dreamy": (0.76, 0.32, "Calm"),
    "meditative": (0.78, 0.16, "Calm"),
    "mellow": (0.76, 0.30, "Calm"),
    "coffee": (0.80, 0.36, "Calm"),
    "sunday morning": (0.85, 0.32, "Calm"),
    "blanket": (0.84, 0.26, "Calm"),
    "comfort": (0.86, 0.34, "Calm"),
    "comforting": (0.86, 0.34, "Calm"),
    "healing": (0.80, 0.34, "Calm"),
    "study": (0.68, 0.30, "Calm"),
    "deep focus": (0.58, 0.38, "Calm"),
    "focus": (0.60, 0.45, "Calm"),
    "zen": (0.82, 0.20, "Calm"),
    "wholesome": (0.90, 0.40, "Calm"),

    # Romance / Tenderness
    "romantic": (0.85, 0.44, "Romance"),
    "romance": (0.85, 0.44, "Romance"),
    "love": (0.88, 0.50, "Romance"),
    "tender": (0.82, 0.34, "Romance"),
    "in love": (0.92, 0.58, "Romance"),
    "sweet": (0.84, 0.40, "Romance"),
    "date night": (0.86, 0.52, "Romance"),
    "crush": (0.84, 0.60, "Romance"),

    # Low Valence, Low Energy (Sad, Melancholy, Lonely, Exhausted, Burnt Out)
    "sad": (0.20, 0.28, "Sadness"),
    "melancholy": (0.28, 0.28, "Melancholy"),
    "melancholic": (0.28, 0.28, "Melancholy"),
    "depressed": (0.14, 0.18, "Sadness"),
    "lonely": (0.22, 0.26, "Sadness"),
    "loneliness": (0.22, 0.26, "Sadness"),
    "exhausted": (0.28, 0.16, "Exhaustion"),
    "tired": (0.34, 0.20, "Exhaustion"),
    "fatigued": (0.30, 0.18, "Exhaustion"),
    "drained": (0.24, 0.15, "Exhaustion"),
    "burnt out": (0.22, 0.18, "Exhaustion"),
    "burned out": (0.22, 0.18, "Exhaustion"),
    "burnout": (0.22, 0.18, "Exhaustion"),
    "heartbroken": (0.14, 0.34, "Sadness"),
    "heartbreak": (0.16, 0.34, "Sadness"),
    "breakup": (0.18, 0.36, "Sadness"),
    "grief": (0.14, 0.24, "Sadness"),
    "grieving": (0.14, 0.24, "Sadness"),
    "hopeless": (0.12, 0.20, "Sadness"),
    "somber": (0.26, 0.24, "Sadness"),
    "wistful": (0.40, 0.28, "Melancholy"),
    "nostalgic": (0.58, 0.34, "Nostalgia"),
    "nostalgia": (0.58, 0.34, "Nostalgia"),
    "bittersweet": (0.42, 0.34, "Melancholy"),
    "pensive": (0.44, 0.28, "Melancholy"),
    "crying": (0.16, 0.38, "Sadness"),
    "catharsis": (0.26, 0.34, "Melancholy"),
    "cathartic": (0.28, 0.36, "Melancholy"),
    "rainy": (0.36, 0.28, "Melancholy"),
    "rain": (0.38, 0.30, "Melancholy"),
    "3am": (0.32, 0.28, "Melancholy"),
    "insomnia": (0.30, 0.34, "Melancholy"),
    "sleepy": (0.45, 0.12, "Exhaustion"),
    "sunday scaries": (0.28, 0.56, "Anxiety"),
    "homesick": (0.30, 0.28, "Melancholy"),
    "empty": (0.20, 0.20, "Sadness"),
    "numb": (0.22, 0.18, "Sadness"),

    # Low Valence, High Energy (Angry, Stressed, Anxious, Intense, Cyberpunk, Workout)
    "angry": (0.18, 0.92, "Anger"),
    "anger": (0.18, 0.92, "Anger"),
    "furious": (0.12, 0.98, "Anger"),
    "rage": (0.14, 0.96, "Anger"),
    "mad": (0.20, 0.86, "Anger"),
    "stressed": (0.24, 0.80, "Stress"),
    "stress": (0.24, 0.80, "Stress"),
    "anxious": (0.22, 0.78, "Anxiety"),
    "anxiety": (0.22, 0.78, "Anxiety"),
    "nervous": (0.30, 0.72, "Anxiety"),
    "overwhelmed": (0.22, 0.82, "Stress"),
    "overstimulated": (0.26, 0.84, "Stress"),
    "frustrated": (0.20, 0.86, "Anger"),
    "irritated": (0.25, 0.76, "Anger"),
    "tense": (0.25, 0.80, "Stress"),
    "panicked": (0.15, 0.95, "Anxiety"),
    "screaming": (0.18, 0.95, "Anger"),
    "hate": (0.15, 0.85, "Anger"),
    "dark": (0.28, 0.68, "Dark/Intense"),
    "intense": (0.36, 0.90, "Dark/Intense"),
    "cyberpunk": (0.36, 0.82, "Dark/Intense"),
    "neon": (0.44, 0.76, "Dark/Intense"),
    "night drive": (0.38, 0.76, "Dark/Intense"),
    "workout": (0.36, 0.94, "Dark/Intense"),
    "gym": (0.36, 0.94, "Dark/Intense"),
    "beast mode": (0.26, 0.96, "Anger"),
    "adrenaline": (0.42, 0.95, "Dark/Intense"),
    "thriller": (0.30, 0.82, "Dark/Intense"),
    "gritty": (0.28, 0.84, "Dark/Intense"),
    "coding": (0.46, 0.60, "Dark/Intense"),
    "hacker": (0.34, 0.82, "Dark/Intense"),
}

# Zero-shot prototype anchors for figurative / unseen sentences
EMOTION_PROTOTYPES = [
    ("Joy", 0.90, 0.82, "happy joyful ecstatic dancing celebrating sunlight good news smiling laughing winning bright energy"),
    ("Excitement", 0.86, 0.90, "pumped hyped thrilled party adrenaline adventure fast soaring unstoppable epic celebration"),
    ("Uplift", 0.88, 0.74, "uplifting inspiring feel good hope recharge cheer me up fresh start optimistic warm smile"),
    ("Calm", 0.82, 0.26, "calm peaceful relaxed chill cozy warm coffee morning blanket gentle quiet zen soft serene study"),
    ("Romance", 0.84, 0.44, "romantic love tender sweetheart date night intimate candlelit heart warm crush holding hands"),
    ("Nostalgia", 0.56, 0.36, "nostalgic memories childhood summer days old photos bittersweet throwback vintage missing home"),
    ("Melancholy", 0.28, 0.28, "melancholic wistful rainy window 3am lonely reflective pensive poetic blue quiet twilight"),
    ("Sadness", 0.18, 0.28, "sad crying heartbroken grief breakup devastated empty hollow mourning hurting tears"),
    ("Exhaustion", 0.28, 0.16, "exhausted burnt out drained fatigued tired sleepy long week zero energy need rest"),
    ("Anxiety", 0.24, 0.78, "anxious worried nervous sunday scaries overwhelmed racing thoughts stressed tense panic"),
    ("Anger", 0.16, 0.94, "angry furious rage frustrated mad screaming heavy workout beast mode aggressive metal"),
    ("Dark/Intense", 0.34, 0.84, "dark intense neon midnight cyberpunk driving rain moody thriller gritty suspense hacker coding"),
]

# Optional Hugging Face GoEmotions -> (Valence, Energy, Label) mapping
HF_LABEL_MAP = {
    "joy": (0.92, 0.80, "Joy"),
    "amusement": (0.88, 0.76, "Joy"),
    "excitement": (0.88, 0.90, "Excitement"),
    "optimism": (0.86, 0.72, "Uplift"),
    "admiration": (0.82, 0.62, "Uplift"),
    "gratitude": (0.84, 0.42, "Calm"),
    "relief": (0.82, 0.36, "Calm"),
    "love": (0.88, 0.52, "Romance"),
    "caring": (0.82, 0.40, "Calm"),
    "desire": (0.76, 0.64, "Romance"),
    "curiosity": (0.66, 0.60, "Excitement"),
    "surprise": (0.68, 0.78, "Excitement"),
    "neutral": (0.52, 0.48, "Neutral"),
    "sadness": (0.20, 0.26, "Sadness"),
    "grief": (0.14, 0.24, "Sadness"),
    "disappointment": (0.26, 0.32, "Melancholy"),
    "remorse": (0.24, 0.30, "Melancholy"),
    "fear": (0.20, 0.82, "Anxiety"),
    "nervousness": (0.26, 0.76, "Anxiety"),
    "anger": (0.16, 0.92, "Anger"),
    "annoyance": (0.24, 0.76, "Anger"),
    "disgust": (0.20, 0.70, "Dark/Intense"),
}

INTENSIFIERS = {
    "very": 1.25, "super": 1.35, "extremely": 1.45, "so": 1.25, "deeply": 1.30,
    "really": 1.20, "completely": 1.30, "insanely": 1.40, "immensely": 1.35, "brutal": 1.30
}

DIMINISHERS = {
    "a bit": 0.75, "slightly": 0.70, "somewhat": 0.80, "a little": 0.75, "mildly": 0.70
}

NEGATIONS = {"not", "never", "no", "hardly", "barely", "scarcely", "without", "don't", "dont"}
CONTRAST_CONJUNCTIONS = ["but", "however", "yet", "although", "though", "nonetheless", "still"]
DESIRE_KEYWORDS = ["want", "need", "wish", "looking for", "craving", "hoping for", "cheer me up", "unwind", "lift", "help me"]


class MoodAnalyzer:
    """Hybrid Affective NLP Analyzer mapping free-text mood to Russell's 2D Valence-Arousal space."""

    def __init__(self, enable_hf: Optional[bool] = None):
        self.lexicon = AFFECTIVE_LEXICON
        self._hf_pipeline = None
        self.backend_name = "hybrid_lexicon_prototype"

        # Pre-fit lightweight zero-shot TF-IDF prototype vectorizer
        self._proto_labels = [(e, v, en) for e, v, en, _ in EMOTION_PROTOTYPES]
        self._proto_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._proto_matrix = self._proto_vectorizer.fit_transform([txt for _, _, _, txt in EMOTION_PROTOTYPES])

        # Optional Hugging Face transformer (only enabled explicitly via env/flag so startup stays instant)
        use_hf = enable_hf if enable_hf is not None else (os.getenv("ENABLE_HF_EMOTION", "false").lower() == "true")
        if use_hf:
            try:
                from transformers import pipeline  # type: ignore
                model_id = os.getenv("HF_EMOTION_MODEL", "j-hartmann/emotion-english-distilroberta-base")
                self._hf_pipeline = pipeline("text-classification", model=model_id, top_k=3)
                self.backend_name = f"huggingface:{model_id}"
            except Exception:
                self._hf_pipeline = None

    def analyze(self, text: str) -> Dict[str, Any]:
        """Maps free-text mood to target & current valence/energy, primary emotion, intent, and explanation."""
        clean_text = text.lower().strip()
        if not clean_text:
            return {
                "valence": 0.50,
                "energy": 0.50,
                "current_valence": 0.50,
                "current_energy": 0.50,
                "current_emotion": "Neutral",
                "dominant_emotion": "Neutral",
                "intent": "balanced",
                "trajectory": "Neutral exploration",
                "confidence": 0.50,
                "nlp_backend": self.backend_name,
                "explanation": "No text provided; default neutral valence and energy applied.",
                "input_text": text,
            }

        target_clause, current_clause, has_contrast = self._split_clauses(clean_text)

        cur_v, cur_e, cur_emotions, cur_conf = self._score_clause(current_clause)
        cur_label = cur_emotions[0][0] if cur_emotions else self._infer_quadrant_emotion(cur_v, cur_e)

        if has_contrast and target_clause:
            tgt_v, tgt_e, tgt_emotions, tgt_conf = self._score_clause(target_clause)
            tgt_label = tgt_emotions[0][0] if tgt_emotions else self._infer_quadrant_emotion(tgt_v, tgt_e)

            final_valence = tgt_v
            final_energy = tgt_e
            dominant_emotion = tgt_label
            confidence = round(float(max(cur_conf, tgt_conf)), 2)
            intent = "mood_regulation"
            trajectory = f"From {cur_label} -> {dominant_emotion}"
            explanation = (
                f"Detected contrastive mood: currently feeling {cur_label} "
                f"(V:{cur_v:.2f}, E:{cur_e:.2f}), transitioning toward {dominant_emotion} "
                f"(Target Valence: {final_valence:.2f}, Energy: {final_energy:.2f})."
            )
        else:
            final_valence = cur_v
            final_energy = cur_e
            dominant_emotion = cur_label
            confidence = round(float(cur_conf), 2)

            if final_valence < 0.42 and final_energy < 0.55:
                intent = "catharsis"
                trajectory = f"Conforming to {dominant_emotion}"
                explanation = f"Detected {dominant_emotion.lower()} sentiment. Recommending deep, resonant, and empathetic content."
            elif final_energy > 0.70:
                intent = "amplification"
                trajectory = f"Amplifying {dominant_emotion}"
                explanation = f"Detected high-energy {dominant_emotion.lower()} mood. Recommending kinetic, high-tempo media."
            else:
                intent = "immersion"
                trajectory = f"Aligning with {dominant_emotion}"
                explanation = f"Detected {dominant_emotion.lower()} atmosphere with balanced valence ({final_valence:.2f}) and energy ({final_energy:.2f})."

        return {
            "valence": float(round(final_valence, 3)),
            "energy": float(round(final_energy, 3)),
            "current_valence": float(round(cur_v, 3)),
            "current_energy": float(round(cur_e, 3)),
            "current_emotion": cur_label,
            "dominant_emotion": dominant_emotion,
            "intent": intent,
            "trajectory": trajectory,
            "confidence": confidence,
            "nlp_backend": self.backend_name,
            "explanation": explanation,
            "input_text": text,
        }

    def _split_clauses(self, text: str) -> Tuple[str, str, bool]:
        """Splits sentences with contrastive or desire conjunctions."""
        for conj in CONTRAST_CONJUNCTIONS:
            pattern = rf"\b{conj}\b"
            if re.search(pattern, text):
                parts = re.split(pattern, text, maxsplit=1)
                return parts[1].strip(), parts[0].strip(), True

        for desire in DESIRE_KEYWORDS:
            pattern = rf"\b(and\s+)?{re.escape(desire)}\b"
            match = re.search(pattern, text)
            if match and match.start() > 5:
                current_part = text[:match.start()].strip()
                target_part = text[match.start():].strip()
                return target_part, current_part, True

        return "", text, False

    def _score_clause(self, clause: str) -> Tuple[float, float, List[Tuple[str, float]], float]:
        """Scores a clause using optional HF transformer, lexicon+idioms, and TF-IDF prototypes."""
        # 1. Optional Hugging Face transformer scoring
        if self._hf_pipeline is not None and clause.strip():
            try:
                preds = self._hf_pipeline(clause[:512])[0]
                v_sum, e_sum, w_sum = 0.0, 0.0, 0.0
                emotions: Dict[str, float] = {}
                for p in preds:
                    lbl = p["label"].lower()
                    score = float(p["score"])
                    if lbl in HF_LABEL_MAP:
                        v, e, mapped_lbl = HF_LABEL_MAP[lbl]
                        v_sum += v * score
                        e_sum += e * score
                        w_sum += score
                        emotions[mapped_lbl] = emotions.get(mapped_lbl, 0.0) + score
                if w_sum > 0:
                    sorted_em = sorted(emotions.items(), key=lambda x: x[1], reverse=True)
                    return (
                        max(0.05, min(0.98, v_sum / w_sum)),
                        max(0.05, min(0.98, e_sum / w_sum)),
                        sorted_em,
                        min(0.98, float(preds[0]["score"])),
                    )
            except Exception:
                pass

        # 2. Lexicon + Multi-word Idiom Matching
        words = re.findall(r"\b[a-z0-9'-]+\b", clause)
        matches = []
        emotion_weights: Dict[str, float] = {}

        i = 0
        while i < len(words):
            word = words[i]
            two_word = f"{word} {words[i + 1]}" if i + 1 < len(words) else ""
            three_word = f"{two_word} {words[i + 2]}" if i + 2 < len(words) else ""
            matched_key = None
            step = 1

            if three_word in self.lexicon:
                matched_key = three_word
                step = 3
            elif two_word in self.lexicon:
                matched_key = two_word
                step = 2
            elif word in self.lexicon:
                matched_key = word
                step = 1

            if matched_key:
                val, en, emotion = self.lexicon[matched_key]
                multiplier = 1.0
                negated = False
                for prev in words[max(0, i - 3):i]:
                    if prev in NEGATIONS:
                        negated = True
                    if prev in INTENSIFIERS:
                        multiplier *= INTENSIFIERS[prev]
                    elif prev in DIMINISHERS:
                        multiplier *= DIMINISHERS[prev]

                if negated:
                    val = 1.0 - val
                    en = max(0.20, en * 0.70)
                    emotion = self._infer_quadrant_emotion(val, en)

                matches.append((val, en, multiplier))
                emotion_weights[emotion] = emotion_weights.get(emotion, 0.0) + multiplier

            i += step

        # 3. Zero-shot TF-IDF Affective Prototype similarity (captures unseen/metaphorical phrasing)
        proto_v, proto_e, proto_label, proto_sim = self._score_prototypes(clause)

        if matches:
            total_w = sum(m[2] for m in matches)
            lex_v = sum(m[0] * m[2] for m in matches) / total_w
            lex_e = sum(m[1] * m[2] for m in matches) / total_w

            # Blend prototype softly if prototype similarity is meaningful
            if proto_sim > 0.15:
                avg_v = 0.85 * lex_v + 0.15 * proto_v
                avg_e = 0.85 * lex_e + 0.15 * proto_e
            else:
                avg_v, avg_e = lex_v, lex_e

            sorted_em = sorted(emotion_weights.items(), key=lambda x: x[1], reverse=True)
            confidence = min(0.96, 0.72 + 0.08 * min(len(matches), 3))
            return max(0.05, min(0.98, avg_v)), max(0.05, min(0.98, avg_e)), sorted_em, confidence

        # No exact lexicon hit — rely on TF-IDF Affective Prototypes
        if proto_sim > 0.05:
            return proto_v, proto_e, [(proto_label, proto_sim)], min(0.82, 0.55 + proto_sim)

        return 0.50, 0.50, [("Neutral", 1.0)], 0.50

    def _score_prototypes(self, clause: str) -> Tuple[float, float, str, float]:
        """Computes cosine similarity against 12 affective prototype documents."""
        vec = self._proto_vectorizer.transform([clause])
        sims = cosine_similarity(vec, self._proto_matrix)[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim <= 0.0:
            return 0.50, 0.50, "Neutral", 0.0

        # Weighted blend of top-2 closest prototypes
        top_indices = np.argsort(sims)[::-1][:2]
        w_sum = sum(float(sims[idx]) for idx in top_indices if sims[idx] > 0)
        v = sum(self._proto_labels[idx][1] * float(sims[idx]) for idx in top_indices if sims[idx] > 0) / w_sum
        e = sum(self._proto_labels[idx][2] * float(sims[idx]) for idx in top_indices if sims[idx] > 0) / w_sum
        label = self._proto_labels[best_idx][0]
        return float(v), float(e), label, best_sim

    @staticmethod
    def _infer_quadrant_emotion(v: float, e: float) -> str:
        """Determines emotion label from Russell's 2D Circumplex coordinates."""
        if v >= 0.5 and e >= 0.5:
            return "Joy"
        if v >= 0.5 and e < 0.5:
            return "Calm"
        if v < 0.5 and e >= 0.5:
            return "Dark/Intense"
        return "Melancholy"
