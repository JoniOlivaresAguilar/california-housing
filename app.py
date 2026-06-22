from flask import Flask, request, render_template
import joblib
import pandas as pd
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.DEBUG)

model = joblib.load('model_pipeline.pkl')

OCEAN_OPTIONS = ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']

@app.route('/')
def home():
    return render_template('index.html', ocean_options=OCEAN_OPTIONS)

@app.route('/predict', methods=['POST'])
def predict():
    form_values = {
        'median_income': request.form.get('median_income', ''),
        'latitude': request.form.get('latitude', ''),
        'longitude': request.form.get('longitude', ''),
        'housing_median_age': request.form.get('housing_median_age', ''),
        'ocean_proximity': request.form.get('ocean_proximity', '')
    }

    try:
        median_income      = float(form_values['median_income'])
        latitude           = float(form_values['latitude'])
        longitude          = float(form_values['longitude'])
        housing_median_age = float(form_values['housing_median_age'])
        ocean_proximity    = form_values['ocean_proximity']

        if ocean_proximity not in OCEAN_OPTIONS:
            return render_template('index.html', ocean_options=OCEAN_OPTIONS,
                                   error='Categoría de proximidad al océano inválida.',
                                   form_values=form_values)

        if not (-124.5 <= longitude <= -114.0):
            return render_template('index.html', ocean_options=OCEAN_OPTIONS,
                                   error='Longitud fuera del rango de California (-124.5 a -114.0).',
                                   form_values=form_values)

        if not (32.0 <= latitude <= 42.0):
            return render_template('index.html', ocean_options=OCEAN_OPTIONS,
                                   error='Latitud fuera del rango de California (32.0 a 42.0).',
                                   form_values=form_values)

        if not (0 < median_income <= 15):
            return render_template('index.html', ocean_options=OCEAN_OPTIONS,
                                   error='Ingreso mediano debe estar entre 0 y 15 (decenas de miles de USD).',
                                   form_values=form_values)

        if not (1 <= housing_median_age <= 52):
            return render_template('index.html', ocean_options=OCEAN_OPTIONS,
                                   error='Edad mediana de viviendas debe estar entre 1 y 52 años.',
                                   form_values=form_values)

        data = pd.DataFrame([{
            'median_income': median_income,
            'latitude': latitude,
            'longitude': longitude,
            'housing_median_age': housing_median_age,
            'ocean_proximity': ocean_proximity
        }])

        prediction = model.predict(data)[0]
        result = f"${prediction:,.0f} USD"

        return render_template('index.html',
                               ocean_options=OCEAN_OPTIONS,
                               prediction=result,
                               form_values=form_values)

    except ValueError:
        return render_template('index.html', ocean_options=OCEAN_OPTIONS,
                               error='Por favor ingresa valores numéricos válidos en todos los campos.',
                               form_values=form_values)
    except Exception as e:
        app.logger.error(f'Error: {str(e)}')
        return render_template('index.html', ocean_options=OCEAN_OPTIONS,
                               error=f'Error interno: {str(e)}',
                               form_values=form_values)

if __name__ == '__main__':
    app.run(debug=True)