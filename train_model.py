import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
df = pd.read_csv('data.csv')

# Lihat 5 baris pertama
print("Data preview:")
print(df.head())

# Info dataset
print("\nDataset info:")
print(df.info())

# Cek nilai unik di kolom Gender
print("\nUnique genders:")
print(df['Gender'].unique())

# Cek jumlah data
print(f"\nTotal rows: {len(df)}")

print("\n=== HANDLING AMBIGUOUS NAMES ===")

# Group by name dan hitung total count per gender
name_stats = df.groupby(['Name', 'Gender']).agg({'Count': 'sum'}).reset_index()

# Cari nama yang punya kedua gender
name_gender_count = name_stats.groupby('Name')['Gender'].nunique()
ambiguous_names = name_gender_count[name_gender_count > 1]

print(f"Jumlah nama ambiguous (punya kedua gender): {len(ambiguous_names)}")

if len(ambiguous_names) > 0:
    print("\nContoh 5 nama ambiguous:")
    for name in list(ambiguous_names.index[:5]):
        gender_data = name_stats[name_stats['Name'] == name]
        total_count = gender_data['Count'].sum()
        print(f"  {name}:")
        for _, row in gender_data.iterrows():
            percentage = (row['Count'] / total_count) * 100
            print(f"    {row['Gender']}: {row['Count']} ({percentage:.1f}%)")

# Strategy: pilih gender dengan count tertinggi per nama
print("\nMembuat dataset final...")
final_data = name_stats.loc[name_stats.groupby('Name')['Count'].idxmax()]
print(f"Final dataset rows: {len(final_data)}")

# Cek distribusi gender final
final_gender_stats = final_data['Gender'].value_counts()
print("\nGender distribution di final data:")
print(final_gender_stats)

print("\n=== FEATURE EXTRACTION ===")

# Feature Extraction: ubah nama jadi n-gram karakter
vectorizer = CountVectorizer(
    analyzer='char',
    ngram_range=(2, 3),
    max_features=1000,
    lowercase=False
)

X = vectorizer.fit_transform(final_data['Name'])
y = final_data['Gender']
feature_names = vectorizer.get_feature_names_out()

print(f"Shape of features: {X.shape}")
print(f"Contoh fitur: {feature_names[:20]}")

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

print("\n=== TRAINING STACKING ENSEMBLE MODEL ===")

# Define base models (model dasar)
base_models = [
    ('naive_bayes', MultinomialNB()),
    ('random_forest', RandomForestClassifier(n_estimators=50, random_state=42)),
    ('logistic', LogisticRegression(random_state=42, max_iter=1000))
]

# Stacking dengan Logistic Regression sebagai meta-classifier
model = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(random_state=42, max_iter=1000),
    cv=5,  # 5-fold cross validation
    n_jobs=-1  # pakai semua core
)

print("Training Stacking Ensemble...")
model.fit(X_train, y_train)
print("Stacking Ensemble training completed!")

print("\n=== EVALUATION ===")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature importance dari final estimator
print("\nTop 10 most important features dari meta-classifier:")
final_model = model.final_estimator_
if hasattr(final_model, 'coef_'):
    # Untuk Logistic Regression
    coef = final_model.coef_[0]
    feature_imp_df = pd.DataFrame({
        'feature': [f'meta_feature_{i}' for i in range(len(coef))],
        'importance': abs(coef)
    }).sort_values('importance', ascending=False)
    print(feature_imp_df.head(10))
else:
    print("Final estimator tidak memiliki feature importance")

print("\n=== PREDICTION FUNCTION ===")

def predict_gender(name):
    name_clean = name.lower().strip()
    name_vec = vectorizer.transform([name_clean])
    
    prediction = model.predict(name_vec)[0]
    probability = model.predict_proba(name_vec)[0]
    
    # Probability untuk masing-masing class
    prob_male = probability[0] if model.classes_[0] == 'M' else probability[1]
    prob_female = probability[1] if model.classes_[1] == 'F' else probability[0]
    
    return prediction, max(prob_male, prob_female), prob_male, prob_female

# Test dengan beberapa nama
test_names = [
    "james", "mary", "john", "elizabeth", "michael", 
    "emma", "david", "sophia", "robert", "olivia",
    "william", "ava", "richard", "isabella", "charles"
]

print("Test predictions:")
for name in test_names:
    pred, confidence, prob_m, prob_f = predict_gender(name)
    gender_str = "Male" if pred == "M" else "Female"
    print(f"{name:10} -> {gender_str:6} (confidence: {confidence:.3f}) [M: {prob_m:.3f}, F: {prob_f:.3f}]")

print("\n=== MODEL INFO ===")
print("Base models yang digunakan:")
for name, base_model in base_models:
    print(f"- {name}: {base_model.__class__.__name__}")
print(f"Meta-model: {model.final_estimator.__class__.__name__}")

print("\n" + "="*50)
print("SAVING MODEL FOR WEB APP...")
print("="*50)

import joblib

# Save model dan vectorizer yang SUDAH DITRAINING
joblib.dump(model, 'gender_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("✅ Model saved as 'gender_model.pkl'")
print("✅ Vectorizer saved as 'vectorizer.pkl'")
print("🎯 Now you can create web app using these files!")
print("📁 Files created: gender_model.pkl, vectorizer.pkl")
