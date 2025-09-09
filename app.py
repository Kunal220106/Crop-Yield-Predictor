from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle

app = Flask(__name__)

# Load the trained model and scaler
model = pickle.load(open('crop_recommendation_model.pkl', 'rb'))
scaler = pickle.load(open('crop_recommendation_scaler.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # Extract and convert form inputs
            input_features = [[
                float(request.form['N']),
                float(request.form['P']),
                float(request.form['K']),
                float(request.form['temperature']),
                float(request.form['humidity']),
                float(request.form['ph']),
                float(request.form['rainfall'])
            ]]
        except ValueError:
            return render_template('result.html', prediction="❌ Invalid input. Please enter numeric values.")
        except KeyError:
            return render_template('result.html', prediction="❌ Missing input field(s). Please fill in all values.")

        # Optional: Convert to DataFrame to avoid sklearn warning
        columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        input_df = pd.DataFrame(input_features, columns=columns)

        # Scale and predict
        input_scaled = scaler.transform(input_df)
        predicted_crop = model.predict(input_scaled)[0]

        return render_template('result.html', prediction=f"✅ Recommended Crop: {predicted_crop}")

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
