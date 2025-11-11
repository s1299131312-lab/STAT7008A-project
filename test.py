#任何想测试的代码在这里测试
from models.vqa import ask_vqa_question
from PIL import Image

img = Image.open("1.png")
ans = ask_vqa_question(img, "Is the heart enlarged?")
print(ans)