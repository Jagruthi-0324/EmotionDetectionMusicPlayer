import requests
import os

# List of potential URLs for the model
urls = [
    # Microsoft ONNX Runtime Test Data (High reliability)
    "https://github.com/microsoft/onnxruntime/resolve/main/onnxruntime/test/testdata/emotion-ferplus-8.onnx",
    "https://github.com/microsoft/onnxruntime/raw/main/onnxruntime/test/testdata/emotion-ferplus-8.onnx",
    "https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/test/testdata/emotion-ferplus-8.onnx?raw=true",
    
    # ONNX Model Zoo (Old location)
    "https://github.com/onnx/models/raw/main/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    
    # Hugging Face (If token issue, might fail, but worth trying without token)
    "https://formatted-downloads.huggingface.co/onnx-community/emotion-ferplus/resolve/main/emotion-ferplus-8.onnx"
]

def download_file(url, filename):
    try:
        print(f"Attempting download from: {url}")
        # User-Agent is often required to avoid 403/401
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(url, allow_redirects=True, headers=headers, stream=True)
        
        if response.status_code == 200:
            with open(filename, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Success! Downloaded {filename}")
            return True
        else:
            print(f"Failed with status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"Error: {e}")
        return False

# Try downloading
success = False
for url in urls:
    if download_file(url, "emotion-ferplus-8.onnx"):
        success = True
        break

if not success:
    print("All download attempts failed.")
else:
    print("Model ready.")
