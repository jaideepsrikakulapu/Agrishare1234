from fastai.vision.all import load_learner
import pathlib

# Force pathlib to use WindowsPath if you're on a Windows machine
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# Load your model
learn = load_learner('D:\D Drive Data\AgriShare\export.pkl')

def predict_image(image):
    pred, pred_idx, probs = learn.predict(image)
    return {
        'prediction': str(pred),
        'confidence': float(probs[pred_idx])
    }
