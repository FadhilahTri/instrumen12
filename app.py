import os
import json
import uuid

from flask import Flask, render_template, request, url_for
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMG_SIZE = (299, 299)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024  # 8 MB

# --- Load class names ---
CLASS_NAMES_PATH = os.path.join(BASE_DIR, 'model', 'class_names.json')
with open(CLASS_NAMES_PATH) as f:
    CLASS_NAMES = json.load(f)
NUM_CLASSES = len(CLASS_NAMES)

# --- Bangun ulang arsitektur model (harus sama persis dengan yang dipakai saat training) ---
# lalu load weights saja, biar tidak tergantung versi Keras yang menyimpan config arsitektur.
print('Membangun arsitektur model...')
base_model = Xception(weights=None, include_top=False, input_shape=(299, 299, 3))
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

WEIGHTS_PATH = os.path.join(BASE_DIR, 'model', 'instrument_classifier.weights.h5')
WEIGHTS_URL = os.environ.get('WEIGHTS_URL')  # set di environment variable saat deploy

if not os.path.exists(WEIGHTS_PATH) and WEIGHTS_URL:
    print(f'File weights tidak ditemukan di lokal, mendownload dari {WEIGHTS_URL} ...')
    import urllib.request
    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
    print('Download selesai.')

print('Loading weights...')
model.load_weights(WEIGHTS_PATH)
print(f'Model siap. Kelas: {CLASS_NAMES}')

# Deskripsi singkat tiap alat musik untuk ditampilkan di hasil
INSTRUMENT_INFO = {
    'clarinet': 'Alat musik tiup kayu (woodwind) bernada tunggal dengan reed tunggal.',
    'drums': 'Alat musik perkusi yang dimainkan dengan dipukul, biasa jadi pengatur ritme.',
    'flute': 'Alat musik tiup kayu tanpa reed, suara dihasilkan dari hembusan udara di lubang.',
    'guitar': 'Alat musik petik berdawai, populer di berbagai genre musik.',
    'harmonica': 'Alat musik tiup kecil yang dimainkan dengan mulut, populer di musik blues/folk.',
    'piano': 'Alat musik dengan tuts yang dimainkan dengan cara ditekan, menghasilkan nada dari senar dalam.',
    'saxaphone': 'Alat musik tiup logam (brass-bodied woodwind) yang populer di musik jazz.',
    'trombone': 'Alat musik tiup logam dengan slide untuk mengubah nada.',
    'trumpet': 'Alat musik tiup logam bernada tinggi, umum di musik jazz dan orkestra.',
    'violin': 'Alat musik gesek berdawai empat, bagian dari keluarga string orkestra.',
}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)[0]
    top_idx = int(np.argmax(preds))
    confidence = float(preds[top_idx]) * 100

    # top-3 prediksi untuk ditampilkan
    top3_idx = preds.argsort()[-3:][::-1]
    top3 = [
        {'label': CLASS_NAMES[i], 'confidence': round(float(preds[i]) * 100, 2)}
        for i in top3_idx
    ]

    return {
        'label': CLASS_NAMES[top_idx],
        'confidence': round(confidence, 2),
        'top3': top3,
        'description': INSTRUMENT_INFO.get(CLASS_NAMES[top_idx], ''),
    }


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', error='Tidak ada file yang diupload.')

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error='Belum ada file yang dipilih.')

    if not allowed_file(file.filename):
        return render_template('index.html', error='Format file harus PNG, JPG, atau JPEG.')

    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_name = f'{uuid.uuid4().hex}.{ext}'
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(save_path)

    result = predict_image(save_path)
    image_url = url_for('static', filename=f'uploads/{unique_name}')

    return render_template('index.html', result=result, image_url=image_url)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)