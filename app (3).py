from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle

app = Flask(__name__)
CORS(app)

model        = pickle.load(open('model.pkl', 'rb'))
preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))
columns      = pickle.load(open('columns.pkl', 'rb'))

# Real dataset G3 range (from student-mat.csv)
G3_MIN = 4    # realistic minimum (ignoring 0s which mean dropout)
G3_MAX = 20   # maximum possible

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    studytime = int(data['studytime'])
    failures  = int(data['failures'])
    absences  = int(data['absences'])
    internet  = int(data['internet'])
    medu      = int(data['medu'])
    fedu      = int(data['fedu'])

    # Estimate G1 and G2 from user inputs
    g = 10.0
    g += (studytime - 1) * 2.5   # study time boosts grade
    g -= failures * 3.5           # failures hurt a lot
    g -= absences * 0.15          # absences reduce grade
    g += internet * 1.0           # internet helps
    g += (medu / 4.0) * 2.0       # mother edu helps
    g += (fedu / 4.0) * 1.0       # father edu helps
    g = max(3, min(19, round(g)))

    row = {
        'school'    : 'GP',
        'sex'       : 'M',
        'age'       : 17,
        'address'   : 'U',
        'famsize'   : 'GT3',
        'Pstatus'   : 'T',
        'Medu'      : medu,
        'Fedu'      : fedu,
        'Mjob'      : 'other',
        'Fjob'      : 'other',
        'reason'    : 'course',
        'guardian'  : 'mother',
        'traveltime': 1,
        'studytime' : studytime,
        'failures'  : failures,
        'schoolsup' : 'no',
        'famsup'    : 'yes',
        'paid'      : 'no',
        'activities': 'no',
        'nursery'   : 'yes',
        'higher'    : 'yes' if studytime >= 3 else 'no',
        'internet'  : 'yes' if internet == 1 else 'no',
        'romantic'  : 'no',
        'famrel'    : 4,
        'freetime'  : 3,
        'goout'     : 3,
        'Dalc'      : 1,
        'Walc'      : 1,
        'health'    : 3,
        'absences'  : absences,
        'G1'        : g,
        'G2'        : g
    }

    input_df   = pd.DataFrame([row], columns=columns)
    prediction = model.predict(preprocessor.transform(input_df))[0]

    # Normalize G3 (4 to 20) → percentage (25% to 100%)
    # This maps real student range to meaningful percentage
    prediction = max(G3_MIN, min(G3_MAX, prediction))
    score = round(((prediction - G3_MIN) / (G3_MAX - G3_MIN)) * 75 + 25)
    score = max(0, min(100, score))

    return jsonify({'score': score})

if __name__ == '__main__':
    app.run(debug=True)
