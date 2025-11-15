from flask import Flask, request, render_template_string
import joblib

app = Flask(__name__)

# Load model yang sudah ditraining
print("Loading model...")
model = joblib.load('gender_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
print("✅ Model loaded successfully!")

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Gender Predictor</title>
    <style>
        body { 
            font-family: Arial, sans-serif; 
            max-width: 500px; 
            margin: 50px auto; 
            padding: 20px; 
            background: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h2 { 
            color: #333; 
            text-align: center;
            margin-bottom: 30px;
        }
        input { 
            padding: 12px; 
            margin: 10px 0; 
            width: 100%; 
            border: 1px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
        }
        button { 
            padding: 12px; 
            margin: 10px 0; 
            width: 100%; 
            background: #007bff;
            color: white;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
        }
        button:hover {
            background: #0056b3;
        }
        .result { 
            background: #f0f8ff; 
            padding: 20px; 
            border-radius: 5px; 
            margin-top: 20px;
            border-left: 4px solid #007bff;
        }
        .gender-male { color: #007bff; font-weight: bold; }
        .gender-female { color: #e83e8c; font-weight: bold; }
    </style>
</head>
<body>
    <div class="container">
        <h2>🔮 Gender Predictor by Name</h2>
        <form method="post">
            <input type="text" name="name" placeholder="Masukkan nama..." value="{{ name }}" required>
            <button type="submit">Predict Gender</button>
        </form>
        
        {% if result %}
        <div class="result">
            <h3>Hasil Prediksi:</h3>
            <p><strong>Nama:</strong> {{ name }}</p>
            <p><strong>Gender:</strong> 
                <span class="gender-{{ result.gender_class }}">{{ result.gender }}</span>
            </p>
            <p><strong>Tingkat Kepercayaan:</strong> {{ result.confidence }}%</p>
            <p><strong>Probabilitas Laki-laki:</strong> {{ result.prob_m }}%</p>
            <p><strong>Probabilitas Perempuan:</strong> {{ result.prob_f }}%</p>
        </div>
        {% endif %}
    </div>
</body>
</html>
'''

def predict_gender(name):
    name_clean = name.lower().strip()
    name_vec = vectorizer.transform([name_clean])
    
    prediction = model.predict(name_vec)[0]
    probability = model.predict_proba(name_vec)[0]
    
    prob_male = probability[0] if model.classes_[0] == 'M' else probability[1]
    prob_female = probability[1] if model.classes_[1] == 'F' else probability[0]
    
    return prediction, max(prob_male, prob_female), prob_male, prob_female

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    input_name = ""
    
    if request.method == 'POST':
        input_name = request.form['name']
        
        pred, confidence, prob_m, prob_f = predict_gender(input_name)
        gender = "Laki-laki" if pred == "M" else "Perempuan"
        gender_class = "male" if pred == "M" else "female"
        
        result = {
            'gender': gender,
            'gender_class': gender_class,
            'confidence': f"{confidence*100:.1f}",
            'prob_m': f"{prob_m*100:.1f}",
            'prob_f': f"{prob_f*100:.1f}"
        }
    
    return render_template_string(HTML_TEMPLATE, result=result, name=input_name)

if __name__ == '__main__':
    print("🌐 Web app running at: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)