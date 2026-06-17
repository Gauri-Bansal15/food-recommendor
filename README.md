# 🍽️ AI-Based Food Recommendation System

A content-based filtering recommendation engine that suggests personalized food options based on user dietary preferences, cuisine type, and nutritional goals — powered by **TF-IDF vectorization** and **cosine similarity**.

> Built as part of my B.Tech CSE coursework at Bennett University | Python · Scikit-learn · Flask · Pandas

---

## 🚀 Live Demo

![Demo Screenshot](docs/screenshot.png)

---

## 🧠 How It Works

This system uses a **hybrid content-based filtering approach**:

1. **Feature Engineering** — Each food item's textual attributes (name, cuisine, category, tags, dietary flags) are combined into a rich feature string.
2. **TF-IDF Vectorization** — The text features are vectorized using `TfidfVectorizer` with bigram support, capturing meaningful term relationships.
3. **Numeric Normalization** — Nutritional features (calories, protein, carbs, fat, fiber) are scaled using `MinMaxScaler` and combined with text vectors.
4. **Cosine Similarity** — A weighted similarity matrix (70% text, 30% nutrition) computes relevance scores between items and user queries.
5. **Hard Filtering** — User constraints (vegetarian, calorie limits, cuisine) are applied before similarity scoring.

```
User Preferences → Feature Vector → Cosine Similarity → Top-N Results
```

---

## 📁 Project Structure

```
food-recommender/
├── app.py                  # Flask web server & API routes
├── recommender.py          # Core ML engine (TF-IDF + cosine similarity)
├── requirements.txt        # Python dependencies
├── data/
│   └── food_dataset.csv    # Dataset of 40+ food items with nutritional info
└── templates/
    └── index.html          # Frontend UI
```

---

## ⚙️ Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/food-recommender.git
cd food-recommender
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:5000
```

---

## 🔧 API Endpoints

### `POST /recommend`
Returns personalized food recommendations based on preferences.

**Request Body:**
```json
{
  "keyword": "healthy protein",
  "cuisine": "Indian",
  "category": "Any",
  "veg": true,
  "spicy": false,
  "sweet": false,
  "max_calories": 400
}
```

**Response:**
```json
{
  "results": [
    {
      "name": "Dal Makhani",
      "category": "Main Course",
      "cuisine": "Indian",
      "calories": 310,
      "protein": 14,
      "carbs": 35,
      "fat": 12,
      "fiber": 8,
      "veg": true,
      "spicy": true,
      "sweet": false
    }
  ]
}
```

### `POST /similar`
Returns dishes similar to a selected food item.

**Request Body:**
```json
{ "food_name": "Paneer Butter Masala" }
```

---

## 📊 Dataset

The dataset (`data/food_dataset.csv`) contains **40+ food items** across Indian, South Indian, Italian, Chinese, Thai, and Continental cuisines with the following attributes:

| Column | Description |
|--------|-------------|
| `name` | Food item name |
| `category` | Main Course, Snack, Dessert, etc. |
| `cuisine` | Indian, Italian, Chinese, etc. |
| `calories` | Caloric value (kcal) |
| `protein` | Protein content (g) |
| `carbs` | Carbohydrate content (g) |
| `fat` | Fat content (g) |
| `fiber` | Dietary fiber (g) |
| `veg` | 1 = Vegetarian, 0 = Non-Vegetarian |
| `spicy` | 1 = Spicy, 0 = Not Spicy |
| `sweet` | 1 = Sweet, 0 = Not Sweet |
| `tags` | Descriptive keywords for TF-IDF |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| ML / Data | Scikit-learn, Pandas, NumPy, SciPy |
| Web Framework | Flask |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Algorithm | TF-IDF + Cosine Similarity |

---

## 🔮 Future Improvements

- [ ] Collaborative filtering using user interaction history
- [ ] User accounts with saved preferences
- [ ] Expanded dataset with 500+ food items
- [ ] Nutritional goal tracking (weight loss, muscle gain)
- [ ] Recipe integration with step-by-step instructions

---

## 👩‍💻 Author

**Gauri Bansal**  
B.Tech CSE, Bennett University (2024–2028)  
📧 bansalgauri104@gmail.com

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
