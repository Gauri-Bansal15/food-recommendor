"""
app.py
------
Flask web server for the AI Food Recommendation System.
"""

from flask import Flask, render_template, request, jsonify
from recommender import FoodRecommender

app = Flask(__name__)
recommender = FoodRecommender()


@app.route("/")
def index():
    cuisines   = ["Any"] + recommender.get_all_cuisines()
    categories = ["Any"] + recommender.get_all_categories()
    foods      = recommender.get_all_foods()
    return render_template("index.html", cuisines=cuisines, categories=categories, foods=foods)


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    preferences = {
        "cuisine":      data.get("cuisine", "Any"),
        "category":     data.get("category", "Any"),
        "veg":          data.get("veg", False),
        "spicy":        data.get("spicy", False),
        "sweet":        data.get("sweet", False),
        "max_calories": data.get("max_calories") or None,
        "keyword":      data.get("keyword", ""),
    }
    results = recommender.recommend(preferences, top_n=6)
    return jsonify({"results": results})


@app.route("/similar", methods=["POST"])
def similar():
    data    = request.get_json()
    food    = data.get("food_name", "")
    results = recommender.get_similar(food, top_n=5)
    return jsonify({"results": results})


@app.route("/add-food", methods=["POST"])
def add_food():
    data = request.get_json()
    required = ["name", "category", "cuisine", "calories", "protein", "carbs", "fat", "fiber", "veg", "spicy", "sweet", "tags"]
    for field in required:
        if field not in data:
            return jsonify({"error": f"Missing field: {field}"}), 400
    try:
        import csv, os
        path = os.path.join(os.path.dirname(__file__), "data", "food_dataset.csv")
        # Check duplicate
        existing = [r["name"].lower() for r in recommender.df.to_dict("records")]
        if data["name"].lower() in existing:
            return jsonify({"error": "Food item already exists in dataset."}), 409
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=required)
            writer.writerow({k: data[k] for k in required})
        # Reload recommender
        recommender.__init__()
        return jsonify({"message": f"'{data['name']}' added successfully!", "total": len(recommender.df)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
