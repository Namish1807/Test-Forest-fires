import pickle
import numpy as np
import pandas as pd
from flask import Flask,request,jsonify,render_template


application = Flask(__name__)
app = application

#import Ridge regressor and standard scaler pickle
ridge_model = pickle.load(open('Models/ridge.pkl','rb'))
scaler = pickle.load(open('Models/scaler.pkl','rb'))

@app.route("/")
def index():
    return render_template('index.html')

@app.route("/predict",methods=['GET','POST'])
def predict_data():
    if request.method=='POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMS = float(request.form.get('DMS'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        data = scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMS,ISI,Classes,Region]])
        result = ridge_model.predict(data)

        return render_template('home.html',results=result[0])
    else:
        return render_template('home.html')

if __name__=='__main__':
    app.run(host="0.0.0.0")