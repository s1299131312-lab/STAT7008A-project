import ollama
from PIL import Image
import io
import base64

def _image_to_base64(image: Image.Image) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return img_str

def ask_vqa_question(image: Image.Image, question: str) -> str:
    try:
        img_b64 = _image_to_base64(image)
        response = ollama.chat(
            model="qwen3-vl:latest",
            messages=[
                {
                    "role": "user",
                    "content": question,
                    "images": [img_b64]
                }
            ]
        )
        answer = response["message"]["content"].strip()
        return answer
    
    except Exception as e:
        return (
            f"[VQA Error] Failed to get answer: {str(e)}. "
            "Please ensure Ollama is running and 'qwen-vl' model is installed."
        )