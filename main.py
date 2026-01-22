from flask import Flask,render_template,request,jsonify
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Disease + Symptoms Data

disease_data = {
    "Fever": ["fever", "high temperature", "chills", "sweating", "headache"],
    "Flu": [ "cough", "sore throat", "runny nose", "body aches"],
    "Common Cold": ["sneezing", "stuffy nose", "sore throat", "cough"],
    "Migraine": ["headache", "nausea", "sensitivity to light", "sensitivity to sound"],
    "Chickenpox": ["itchy rash", "fever", "tiredness", "loss of appetite"],
    "Diabetes": ["increased thirst", "frequent urination", "fatigue", "blurred vision"],
    "Hypertension": ["headache", "dizziness", "blurred vision", "chest pain"],
    "Asthma": ["shortness of breath", "chest tightness", "wheezing", "coughing"],
    "Allergy": ["sneezing", "itchy eyes", "runny nose", "rash"],
    "Depression": ["persistent sadness", "loss of interest", "fatigue", "difficulty concentrating"],
    "Anxiety": ["nervousness", "restlessness", "rapid heartbeat", "sweating"],
    "Food Poisoning": ["nausea", "vomiting", "diarrhea", "abdominal pain"],
    "Strep Throat": ["sore throat", "fever", "swollen lymph nodes", "headache"],
    "Bronchitis": ["cough", "mucus production", "fatigue", "shortness of breath"]

}
# Medical Advice Data
advice_data = {
    "Fever": "Stay hydrated, rest, and take over-the-counter fever reducers like acetaminophen or ibuprofen.",
    "Flu": "Rest, stay hydrated, and take over-the-counter medications to reduce fever and alleviate symptoms.",
    "Common Cold": "Get plenty of rest, drink fluids, and use over-the-counter cold remedies to relieve symptoms.",
    "Migraine": "Rest in a dark, quiet room, apply cold compresses, and take prescribed medications to manage pain.",
    "Chickenpox": "Keep the skin clean, avoid scratching, and use calamine lotion to relieve itching.",
    "Diabetes": "Maintain a healthy diet, exercise regularly, monitor blood sugar levels, and take prescribed medications.",
    "Hypertension": "Adopt a healthy lifestyle with a balanced diet, regular exercise, and take prescribed medications as directed.",
    "Asthma": "Avoid triggers, use inhalers as prescribed, and follow an asthma action plan developed with your healthcare provider.",
    "Allergy": "Avoid allergens, take antihistamines or other allergy medications as recommended by your doctor.",
    "Depression": "Seek professional help, consider therapy or counseling, and discuss medication options with a healthcare provider.",
    "Anxiety": "Practice relaxation techniques, consider therapy or counseling, and discuss medication options with a healthcare provider.",
    "Food Poisoning": "Stay hydrated with fluids, rest, and avoid solid foods until symptoms improve. Seek medical attention if necessary.",
    "Strep Throat": "Take prescribed antibiotics, rest, and use over-the-counter pain relievers to alleviate symptoms.",
    "Bronchitis": "Rest, stay hydrated, use a humidifier, and take over-the-counter medications to relieve symptoms."
}

# Medicine Advice Data
medicine_data = {
    "Fever":{
        "medicines":["Acetaminophen(500mg)", "Ibuprofen(200mg)"],
        "dosage":"Take one tablet of Acetaminophen or Ibuprofen every 6 hours as needed for fever."
    },
    "Flu":{
        "medicines":["Paracetamol(50mg)", "Ibuprofen(200mg)"],
        "dosage":"Take one tablet every 6 hours as needed for fever and pain."
    },
    "Common Cold":{
        "medicines":["Cetirizine(10mg)", "Pseudoephedrine(30mg)"],
        "dosage":"Take one tablet of Cetirizine daily and Pseudoephedrine every 12 hours as needed for congestion."
    },  
    "Migraine":{
        "medicines":["Sumatriptan(50mg)", "Naproxen(250mg)"],
        "dosage":"Take one tablet of Sumatriptan at the onset of migraine and Naproxen every 8 hours as needed for pain."
    },
    "Chickenpox":{
        "medicines":["Acyclovir(200mg)", "Calamine Lotion"],
        "dosage":"Take Acyclovir five times daily for 7 days and apply Calamine Lotion to the rash as needed."
    },
    "Diabetes":{
        "medicines":["Metformin(500mg)", "Glipizide(5mg)"],
        "dosage":"Take Metformin twice daily with meals and Glipizide once daily before breakfast."
    },
    "Hypertension":{
        "medicines":["Lisinopril(10mg)", "Amlodipine(5mg)"],
        "dosage":"Take one tablet of Lisinopril and Amlodipine once daily."
    },
    "Asthma":{
        "medicines":["Albuterol Inhaler", "Fluticasone Inhaler"],
        "dosage":"Use Albuterol Inhaler as needed for wheezing and Fluticasone Inhaler twice daily."
    },
    "Allergy":{
        "medicines":["Loratadine(10mg)", "Diphenhydramine(25mg)"],
        "dosage":"Take one tablet of Loratadine daily and Diphenhydramine every 6 hours as needed for severe symptoms."
    },
    "Depression":{
        "medicines":["Sertraline(50mg)", "Fluoxetine(20mg)"],
        "dosage":"Take one tablet of Sertraline or Fluoxetine once daily."
    },
    "Anxiety":{
        "medicines":["Alprazolam(0.5mg)", "Buspirone(10mg)"],
        "dosage":"Take Alprazolam as needed for acute anxiety and Buspirone twice daily."
    },
    "Food Poisoning":{
        "medicines":["Loperamide(2mg)", "Oral Rehydration Salts"],
        "dosage":"Take Loperamide after each loose stool and drink Oral Rehydration Salts as needed to prevent dehydration."
    },
    "Strep Throat":{
        "medicines":["Amoxicillin(500mg)", "Ibuprofen(200mg)"],
        "dosage":"Take Amoxicillin three times daily for 10 days and Ibuprofen every 6 hours as needed for pain."
    },
    "Bronchitis":{
        "medicines":["Dextromethorphan(10mg)", "Guaifenesin(200mg)"],
        "dosage":"Take Dextromethorphan every 6 hours as needed for cough and Guaifenesin every 12 hours."
    }
}

# Training the Model
texts, labels = [], []
for disease, symptoms in disease_data.items():
    for s in symptoms:
        texts.append(s)
        labels.append(disease)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)

# Routes
@app.route('/')
def home(): 
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    symptoms = request.json.get('symptoms', [])
    
    # First, check if user entered a disease name directly
    for symptom in symptoms:
        if symptom.lower() in [disease.lower() for disease in disease_data.keys()]:
            # Find the matching disease (case-insensitive)
            predicted_disease = next(disease for disease in disease_data.keys() if disease.lower() == symptom.lower())
            advice = advice_data.get(predicted_disease, "No advice available.")
            medicine_info = medicine_data.get(predicted_disease, {"medicines": [], "dosage": "No dosage information available."})
            response = {
                "disease": predicted_disease,
                "advice": advice,
                "medicines": medicine_info["medicines"],
                "dosage": medicine_info["dosage"]
            }
            return jsonify(response)
    
    # If no disease name matched, try exact symptom matching
    symptom_matches = {}
    for disease, disease_symptoms in disease_data.items():
        matches = 0
        for symptom in symptoms:
            if symptom.lower() in [s.lower() for s in disease_symptoms]:
                matches += 1
        if matches > 0:
            symptom_matches[disease] = matches
    
    # If we have exact matches, use the disease with most matching symptoms
    if symptom_matches:
        predicted_disease = max(symptom_matches, key=symptom_matches.get)
    else:
        # Fall back to ML model if no exact matches
        input_text = ' '.join(symptoms)
        input_vector = vectorizer.transform([input_text])
        predicted_disease = model.predict(input_vector)[0]
    
    advice = advice_data.get(predicted_disease, "No advice available.")
    medicine_info = medicine_data.get(predicted_disease, {"medicines": [], "dosage": "No dosage information available."})
    response = {
        "disease": predicted_disease,
        "advice": advice,
        "medicines": medicine_info["medicines"],
        "dosage": medicine_info["dosage"]
    }
    return jsonify(response)
if __name__ == '__main__':
    app.run(debug=True)


