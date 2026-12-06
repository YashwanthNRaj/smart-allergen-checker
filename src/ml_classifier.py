"""
Interpretable Classical NLP / Machine Learning Allergen Cross-Check Baseline
Implements TF-IDF (Word + Character N-grams) + L2-Regularized Logistic Regression in pure NumPy.
Directly honors Phase 1 Slide 3 (Kına 2025 baseline comparison) & Slide 4 (No Deep Learning Models).
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import math
import re
from collections import Counter
from typing import Dict, List, Tuple, Any
import numpy as np


class ClassicalAllergenMLClassifier:
    """
    Lightweight, deterministic Classical ML baseline (TF-IDF + One-vs-Rest Logistic Regression)
    for ingredient-level allergen probability estimation and Literature Review benchmarking.
    """

    TARGET_CATEGORIES = ["milk", "peanuts", "tree_nuts", "eggs", "soy", "wheat_gluten", "sesame", "mustard", "fish", "crustaceans", "sulfites"]

    TRAINING_CORPUS: List[Tuple[str, List[str]]] = [
        ("refined wheat flour maida sugar skimmed milk powder whey protein sodium caseinate soya lecithin", ["milk", "soy", "wheat_gluten"]),
        ("whole milk cream butterfat lactose buttermilk powder sugar cocoa", ["milk"]),
        ("paneer ghee khoya mawa condensed milk sugar cardamom", ["milk"]),
        ("demineralized whey calcium caseinate lactalbumin hydrolyzed milk protein", ["milk"]),
        ("roasted peanuts peanut butter arachis oil glucose syrup honey sea salt", ["peanuts"]),
        ("groundnut meal moongphali singdana peanut flour vegetable oil salt", ["peanuts"]),
        ("almond flour badam cashew paste walnut pieces hazelnut marzipan sugar", ["tree_nuts"]),
        ("roasted pistachios kaju pecan macadamia almond butter honey", ["tree_nuts"]),
        ("liquid egg yolk whole egg powder ovalbumin ovomucoid mayonnaise", ["eggs"]),
        ("egg white lysozyme albumin sugar vanilla baking powder", ["eggs"]),
        ("soybean oil soya lecithin edamame tofu soy protein isolate tamari", ["soy"]),
        ("textured vegetable protein tvp miso fermented soya bean flour", ["soy"]),
        ("enriched wheat flour malted barley vital wheat gluten semolina suji rava", ["wheat_gluten"]),
        ("wholemeal wheat atta spelt rye malt extract wheat starch", ["wheat_gluten"]),
        ("hulled sesame seeds tahini gingelly oil til halva salt", ["sesame"]),
        ("prepared mustard mustard flour sarson raai vinegar turmeric", ["mustard"]),
        ("anchovy extract fish sauce salmon cod surimi worcestershire sauce", ["fish"]),
        ("dried shrimp powder prawn paste crab extract lobster broth", ["crustaceans"]),
        ("preservative ins 220 e220 sodium metabisulfite sulfur dioxide dried apricots", ["sulfites"]),
        ("potassium metabisulfite e224 sulfites vinegar wine", ["sulfites"]),
        # Crucial negative & disambiguation samples (no false positives!)
        ("cocoa mass sugar cocoa butter vanilla emulsifier sunflower lecithin", []),
        ("100% organic dried mango cane sugar ascorbic acid citric acid", []),
        ("water oats rapeseed oil dipotassium phosphate calcium carbonate sea salt", []),
        ("oat milk coconut milk coconut cream shea butter mango butter", []),
        ("rice flour tapioca starch water salt buckwheat flour", []),
        ("eggplant tomato onion garlic olive oil basil oregano salt", []),
        ("nutmeg cinnamon cloves butternut squash cream of tartar", []),
        ("100% pressed apple juice vitamin c ascorbic acid", []),
        ("rolled oats roasted peanuts almond butter honey cocoa mass", ["peanuts", "tree_nuts"]),
        ("canola oil water egg yolk ovalbumin vinegar mustard flour", ["eggs", "mustard"]),
        ("water lemongrass chili shrimp powder fish sauce anchovy", ["crustaceans", "fish"]),
        ("wheat flour sugar palm oil soya lecithin", ["wheat_gluten", "soy"]),
        ("refined wheat flour maida clarified butter ghee kaju cashew moongphali ins 220", ["wheat_gluten", "milk", "tree_nuts", "peanuts", "sulfites"]),
    ]

    def __init__(self, reg_lambda: float = 0.008, lr: float = 1.8, epochs: int = 320):
        self.reg_lambda = reg_lambda
        self.lr = lr
        self.epochs = epochs
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.weights: Dict[str, np.ndarray] = {}
        self.biases: Dict[str, float] = {}
        self._fit_default_corpus()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        clean = re.sub(r'[^a-z0-9\s]', ' ', text.lower())
        stop = {"ingredients", "contains", "allergy", "advice", "mfd", "mfg", "pkd", "exp", "best", "before", "use", "by", "net", "wt", "batch", "free", "from"}
        words = [w for w in clean.split() if len(w) >= 2 and w not in stop]
        grams = list(words)
        # Add word bigrams for disambiguating phrases like "cocoa butter" vs "peanut butter"
        for i in range(len(words) - 1):
            grams.append(f"{words[i]}_{words[i + 1]}")
        # Add 4-char subword n-grams to resist minor OCR typos
        for w in words:
            if len(w) >= 5:
                for i in range(len(w) - 3):
                    grams.append(f"#{w[i:i + 4]}#")
        return grams

    def _vectorize_batch(self, docs: List[List[str]]) -> np.ndarray:
        mat = np.zeros((len(docs), len(self.vocab)), dtype=np.float64)
        for row_idx, tokens in enumerate(docs):
            counts = Counter(tokens)
            for tok, cnt in counts.items():
                col_idx = self.vocab.get(tok)
                if col_idx is not None:
                    mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * self.idf[col_idx]
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        return mat

    def _fit_default_corpus(self) -> None:
        tokenized_docs = [self._tokenize(text) for text, _ in self.TRAINING_CORPUS]
        df: Counter = Counter()
        for toks in tokenized_docs:
            for tok in set(toks):
                df[tok] += 1

        sorted_terms = sorted(df.keys())
        self.vocab = {term: i for i, term in enumerate(sorted_terms)}
        n_docs = len(tokenized_docs)
        self.idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in sorted_terms], dtype=np.float64)

        X = self._vectorize_batch(tokenized_docs)

        for cat in self.TARGET_CATEGORIES:
            y = np.array([1.0 if cat in labels else 0.0 for _, labels in self.TRAINING_CORPUS], dtype=np.float64)
            pos_count = max(1.0, float(np.sum(y)))
            neg_count = max(1.0, float(n_docs - pos_count))
            # Class-balanced weights so minority allergen classes learn strong positive decision boundaries
            sample_w = np.where(y == 1.0, neg_count / pos_count, 1.0)
            w = np.zeros(X.shape[1], dtype=np.float64)
            b = 0.0
            for _ in range(self.epochs):
                z = X @ w + b
                preds = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
                err = (preds - y) * sample_w
                grad_w = (X.T @ err) / np.sum(sample_w) + self.reg_lambda * w
                grad_b = float(np.sum(err) / np.sum(sample_w))
                w -= self.lr * grad_w
                b -= self.lr * grad_b
            self.weights[cat] = w
            self.biases[cat] = b

    def predict_probabilities(self, text: str, active_categories: List[str] = None) -> Dict[str, float]:
        """Return calibrated probability [0..1] for each supported allergen category."""
        if not text or not text.strip():
            return {}
        toks = self._tokenize(text)
        x = self._vectorize_batch([toks])[0]
        cats = active_categories if active_categories is not None else self.TARGET_CATEGORIES
        probs: Dict[str, float] = {}
        for cat in cats:
            if cat not in self.weights:
                continue
            z = float(np.dot(x, self.weights[cat]) + self.biases[cat])
            p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
            probs[cat] = round(p, 4)
        return probs

    def predict_labels(self, text: str, active_categories: List[str], threshold: float = 0.45) -> List[str]:
        """Predict positive allergen categories above decision threshold."""
        probs = self.predict_probabilities(text, active_categories)
        return [cat for cat, p in probs.items() if p >= threshold]
