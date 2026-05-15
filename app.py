from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
import os

# Prevent pandas downcasting warnings from cluttering terminal
pd.set_option('future.no_silent_downcasting', True)

app = Flask(__name__)

# Dictionaries to hold our trained models and accuracies globally
models = {}
accuracies = {}

def train_models():
    print("🤖 Initializing and training Machine Learning models...")

    # ==========================================
    # 1. DIABETES MODEL
    # Expects 8 features exactly matching your CSV structure
    # ==========================================
    if os.path.exists("static/Diabetes.csv"):
        df = pd.read_csv("static/Diabetes.csv")
        df.columns = df.columns.str.strip()
        
        # Preprocessing text to numbers
        df['gender'] = df['gender'].replace(['female', 'male', 'other', 'Female', 'Male', 'Other'], [0, 1, 2, 0, 1, 2])
        df['smoking_history'] = df['smoking_history'].replace(
            ['never', 'No Info', 'current', 'former', 'ever', 'not current'], [0, 1, 2, 3, 4, 5]
        )
        
        features = ['gender','age','hypertension','heart_disease','smoking_history','bmi','HbA1c_level','blood_glucose_level']
        target = 'diabetes'
        
        df = df[features + [target]].apply(pd.to_numeric, errors='coerce').dropna()
        
        X, Y = df[features], df[target]
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        model = LogisticRegression(max_iter=1000, random_state=0)
        model.fit(X_train, Y_train)
        models['diabetic'] = model
        accuracies['diabetic'] = accuracy_score(Y_test, model.predict(X_test))
        print("💉 Diabetes model trained successfully.")
    else:
        print("❌ Missing static/Diabetes.csv")

    # ==========================================
    # 2. HEART MODEL
    # Expects 13 features matching your exact column sequence
    # ==========================================
    if os.path.exists("static/Heart.csv"):
        df = pd.read_csv("static/Heart.csv")
        df.columns = df.columns.str.strip()
        
        features = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
        target = 'target'
        
        df = df[features + [target]].apply(pd.to_numeric, errors='coerce').dropna()
        
        X, Y = df[features], df[target]
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        model = LogisticRegression(max_iter=1000, random_state=0)
        model.fit(X_train, Y_train)
        models['heart'] = model
        accuracies['heart'] = accuracy_score(Y_test, model.predict(X_test))
        print("❤️ Heart model trained successfully.")
    else:
        print("❌ Missing static/Heart.csv")

    # ==========================================
    # 3. LUNG MODEL
    # Expects 15 features matching your exact column sequence
    # ==========================================
    if os.path.exists("static/Lungcancer.csv"):
        df = pd.read_csv("static/Lungcancer.csv")
        df.columns = df.columns.str.strip()
        
        # Preprocess text values if present in the data
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.strip().str.upper()
                df[col] = df[col].map({'YES': 1, 'NO': 0, 'MALE': 1, 'FEMALE': 0, 'M': 1, 'F': 0})
        
        features = ['Gender','Age','Smoking','Yellow_Fingers','Anxity','Peer_Pressure','Chronic_ Disease',
                    'Fatigue','Allergy','Wheezing','Alcohol_Consuming','Coughing','Shortness_of_breathing',
                    'Swallowing_Difficulty','Chest_Pain']
        target = 'LUNG_CANCER'
        
        df = df[features + [target]].apply(pd.to_numeric, errors='coerce').dropna()
        
        X, Y = df[features], df[target]
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        model = LogisticRegression(max_iter=1000, random_state=0)
        model.fit(X_train, Y_train)
        models['lung'] = model
        accuracies['lung'] = accuracy_score(Y_test, model.predict(X_test))
        print("🫁 Lung Cancer model trained successfully.")
    else:
        print("❌ Missing static/Lungcancer.csv")

    # ==========================================
    # 4. LIVER MODEL
    # Expects 10 features matching your exact column sequence
    # ==========================================
    if os.path.exists("static/Liver.csv"):
        df = pd.read_csv("static/Liver.csv")
        df.columns = df.columns.str.strip()
        
        # Handle gender string mappings safely
        if 'Gender' in df.columns:
            df['Gender'] = df['Gender'].replace(['Male', 'Female', 'male', 'female'], [1, 0, 1, 0])
            
        features = ['Age','Gender','Total_Bilirubin','Direct_Bilirubin','Alkaline_Phosphotase',
                    'Alamine_Aminotransferase','Aspartate_Aminotransferase','Total_Proteins','Albumin',
                    'Albumin_and_Globulin_Ratio']
        target = 'Dataset'
        
        # ILPD target formats use 1 for positive, 2 for negative; normalize to 1 and 0 standard
        if target in df.columns:
            if df[target].min() == 1 and df[target].max() == 2:
                df[target] = df[target].map({1: 1, 2: 0})
                
        df = df[features + [target]].apply(pd.to_numeric, errors='coerce').dropna()
        
        X, Y = df[features], df[target]
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        model = LogisticRegression(max_iter=1000, random_state=0)
        model.fit(X_train, Y_train)
        models['liver'] = model
        accuracies['liver'] = accuracy_score(Y_test, model.predict(X_test))
        print("🧪 Liver model trained successfully.")
    else:
        print("❌ Missing static/Liver.csv")

    # ==========================================
    # 5. KIDNEY MODEL
    # Expects 10 features. Handled natively via modern boosting trees
    # ==========================================
    if os.path.exists("static/kidney.csv"):
        df = pd.read_csv("static/kidney.csv")
        df.columns = df.columns.str.strip()
        
        features = ['Age','BloodPressure','SpecificGravity','Albumin','Sugar','BloodUrea',
                    'SerumCreatinine','Sodium','Potassium','Hemoglobin']
        target = 'KidneyDisease'
        
        # Preprocess target classification string clean-ups
        if df[target].dtype == 'object':
            df[target] = df[target].astype(str).str.strip().str.lower().map({'yes': 1, 'no': 0, 'ckd': 1, 'notckd': 0})
            
        df = df.dropna(subset=[target])
        
        X = df[features].apply(pd.to_numeric, errors='coerce')
        Y = df[target]
        
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        # Uses Tree Boosting which handles missing NaNs smoothly
        model = HistGradientBoostingClassifier(random_state=0)
        model.fit(X_train, Y_train)
        models['kidney'] = model
        accuracies['kidney'] = accuracy_score(Y_test, model.predict(X_test))
        print("🧼 Kidney model trained successfully.")
    else:
        print("❌ Missing static/kidney.csv")

@app.route('/')
def home():
    return render_template('dashboard.html')

@app.route('/predict/<disease_type>', methods=['POST'])
def predict(disease_type):
    if disease_type not in models:
        return jsonify({"error": f"Model for {disease_type} is not available."}), 400

    try:
        data = request.get_json()
        input_features = [float(val) for val in data.get('features', [])]
        
        model = models[disease_type]
        prediction = model.predict([input_features])[0]
        accuracy_val = accuracies.get(disease_type, 0.85)
        
        output_messages = {
            "heart": ("Heart Disease Detected", "No Heart Disease Detected"),
            "diabetic": ("Diabetes Detected", "No Diabetes Detected"),
            "lung": ("Lung Cancer Warning Confirmed", "No Lung Cancer Features Detected"),
            "liver": ("Liver Disease Detected", "No Liver Disease Detected"),
            "kidney": ("Kidney Disease Detected", "No Kidney Disease Detected")
        }

        pos_msg, neg_msg = output_messages.get(disease_type, ("Condition Detected", "Condition Not Detected"))
        result_text = pos_msg if prediction == 1 else neg_msg

        return jsonify({
            "success": True,
            "prediction": int(prediction),
            "result": result_text,
            "accuracy": f"{accuracy_val * 100:.2f}%"
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    train_models()
    app.run(port=5000, debug=True)