from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import joblib
import numpy as np
import json
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Load the model and label encoder
model = joblib.load('crop_prediction_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')

# Get API key from environment variable
API_KEY = os.getenv('API_KEY')
genai.configure(api_key=API_KEY)
gemini_model = genai.GenerativeModel('gemini-1.5-flash')

@csrf_exempt
def predict(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        N = data['N']
        P = data['P']
        K = data['K']
        temperature = data['temperature']
        humidity = data['humidity']
        ph = data['ph']
        rainfall = data['rainfall']

        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        predicted_label = model.predict(input_data)[0]
        predicted_crop = label_encoder.inverse_transform([predicted_label])[0]

        return JsonResponse({'predicted_crop': predicted_crop})

@csrf_exempt
def get_crop_info(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            crop_name = data.get('crop_name')
            customer_prompt = f"Provide detailed information about {crop_name}, including the uses, health benefits, and trends in selling this crop."
            
            response = gemini_model.generate_content(customer_prompt)
            gemini_output = response.text
            
            return JsonResponse({'crop_info': gemini_output})
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)