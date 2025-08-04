import cv2
import numpy as np
from matplotlib import pyplot as plt
import urllib.request

# Download a placeholder image
image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/1280px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg"
file_name = "starry_night.jpg"
urllib.request.urlretrieve(image_url, file_name)

# Load and process the image
img = cv2.imread(file_name)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img = cv2.resize(img, (600, 600))

gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

gray_blur = cv2.medianBlur(gray, 7)

edges = cv2.adaptiveThreshold(
    gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY, blockSize=9, C=2)

color = cv2.bilateralFilter(img, d=9, sigmaColor=250, sigmaSpace=250)

cartoon = cv2.bitwise_and(color, color, mask=edges)

titles = ["Original", "Edges", "Cartoon"]
images = [img, edges, cartoon]

plt.figure(figsize=(10,5))
for i in range(3):
    plt.subplot(1,3,i+1)
    plt.imshow(images[i], cmap='gray' if i==1 else None)
    plt.title(titles[i])
    plt.axis("off")
plt.tight_layout()
plt.show()