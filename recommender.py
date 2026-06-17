"""
recommender.py
--------------
Content-based filtering engine using TF-IDF vectorization and cosine similarity.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity


class FoodRecommender:
    def __init__(self, data_path: str = "data/food_dataset.csv"):
        self.df = pd.read_csv(data_path)
        self._preprocess()
        self._build_feature_matrix()

    # ------------------------------------------------------------------ #
    #  Preprocessing                                                       #
    # ------------------------------------------------------------------ #
    def _preprocess(self):
        """Clean data and engineer a combined text feature column."""
        self.df.fillna("", inplace=True)

        # Combine textual attributes into one rich string for TF-IDF
        self.df["text_features"] = (
            self.df["name"].str.lower() + " " +
            self.df["category"].str.lower() + " " +
            self.df["cuisine"].str.lower() + " " +
            self.df["tags"].str.lower()
        )

        # Boolean flags → repeated words boost TF-IDF weight
        self.df["text_features"] += self.df["veg"].apply(
            lambda x: " vegetarian veg" if x == 1 else " non-vegetarian meat"
        )
        self.df["text_features"] += self.df["spicy"].apply(
            lambda x: " spicy hot" if x == 1 else ""
        )
        self.df["text_features"] += self.df["sweet"].apply(
            lambda x: " sweet dessert" if x == 1 else ""
        )

    def _build_feature_matrix(self):
        """Build the combined similarity matrix (TF-IDF + scaled numerics)."""
        # --- TF-IDF on text features ---
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = tfidf.fit_transform(self.df["text_features"])

        # --- Scaled numeric features ---
        numeric_cols = ["calories", "protein", "carbs", "fat", "fiber"]
        scaler = MinMaxScaler()
        numeric_matrix = scaler.fit_transform(self.df[numeric_cols])

        # --- Weighted combination (70% text, 30% numeric) ---
        from scipy.sparse import hstack, csr_matrix
        numeric_sparse = csr_matrix(numeric_matrix * 0.3)
        text_weighted  = tfidf_matrix * 0.7

        self.feature_matrix = hstack([text_weighted, numeric_sparse])
        self.similarity_matrix = cosine_similarity(self.feature_matrix, self.feature_matrix)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #
    def recommend(
        self,
        preferences: dict,
        top_n: int = 6,
    ) -> list[dict]:
        """
        Return top_n food recommendations based on user preferences.

        preferences dict keys (all optional):
            cuisine     : str   – e.g. "Indian", "Italian"
            category    : str   – e.g. "Main Course", "Snack"
            veg         : bool  – True = vegetarian only
            spicy       : bool  – True = spicy preferred
            sweet       : bool  – True = sweet preferred
            max_calories: int   – upper calorie limit
            keyword     : str   – free-text keyword search
        """
        filtered = self.df.copy()

        # Hard filters
        if preferences.get("veg") is True:
            filtered = filtered[filtered["veg"] == 1]
        if preferences.get("max_calories"):
            filtered = filtered[filtered["calories"] <= int(preferences["max_calories"])]
        if preferences.get("cuisine") and preferences["cuisine"] != "Any":
            filtered = filtered[
                filtered["cuisine"].str.lower() == preferences["cuisine"].lower()
            ]
        if preferences.get("category") and preferences["category"] != "Any":
            filtered = filtered[
                filtered["category"].str.lower() == preferences["category"].lower()
            ]

        if filtered.empty:
            filtered = self.df.copy()   # fall back to full dataset

        # Build a query vector from preferences
        query_text = ""
        if preferences.get("keyword"):
            query_text += preferences["keyword"] + " "
        if preferences.get("spicy"):
            query_text += "spicy hot "
        if preferences.get("sweet"):
            query_text += "sweet dessert "
        if preferences.get("cuisine") and preferences["cuisine"] != "Any":
            query_text += preferences["cuisine"] + " "
        if preferences.get("category") and preferences["category"] != "Any":
            query_text += preferences["category"] + " "

        if query_text.strip():
            # Score filtered items by similarity to the query
            tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf.fit(self.df["text_features"])
            query_vec   = tfidf.transform([query_text])
            corpus_vecs = tfidf.transform(filtered["text_features"])
            scores      = cosine_similarity(query_vec, corpus_vecs).flatten()
            top_indices = np.argsort(scores)[::-1][:top_n]
            results     = filtered.iloc[top_indices]
        else:
            results = filtered.head(top_n)

        return self._format_results(results)

    def get_similar(self, food_name: str, top_n: int = 5) -> list[dict]:
        """Return items most similar to a given food name."""
        matches = self.df[self.df["name"].str.lower() == food_name.lower()]
        if matches.empty:
            return []
        idx    = matches.index[0]
        scores = list(enumerate(self.similarity_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        similar_indices = [i for i, _ in scores[1: top_n + 1]]
        return self._format_results(self.df.iloc[similar_indices])

    def get_all_cuisines(self) -> list[str]:
        return sorted(self.df["cuisine"].unique().tolist())

    def get_all_categories(self) -> list[str]:
        return sorted(self.df["category"].unique().tolist())

    def get_all_foods(self) -> list[str]:
        return sorted(self.df["name"].tolist())

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #
    def _format_results(self, df_slice: pd.DataFrame) -> list[dict]:
        results = []
        emoji_map = {
            "Main Course": "🍽️", "Breakfast": "🌅", "Snack": "🍿",
            "Dessert": "🍮", "Beverage": "🥤", "Street Food": "🛺",
            "Salad": "🥗", "Soup": "🍵", "Side Dish": "🥙", "Fast Food": "🍔"
        }
        for _, row in df_slice.iterrows():
            results.append({
                "name":     row["name"],
                "category": row["category"],
                "cuisine":  row["cuisine"],
                "calories": int(row["calories"]),
                "protein":  int(row["protein"]),
                "carbs":    int(row["carbs"]),
                "fat":      int(row["fat"]),
                "fiber":    int(row["fiber"]),
                "veg":      bool(row["veg"]),
                "spicy":    bool(row["spicy"]),
                "sweet":    bool(row["sweet"]),
                "tags":     row["tags"],
                "emoji":    emoji_map.get(row["category"], "🍴"),
            })
        return results
