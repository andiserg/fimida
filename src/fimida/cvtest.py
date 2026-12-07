import cv2
import numpy as np

# Перевірка версії OpenCV
print(f"OpenCV version: {cv2.__version__}")

# Перевірка доступності модулів та алгоритмів
print("\nПеревірка алгоритмів виявлення особливостей:")
try:
    sift = cv2.SIFT_create()  # Новіша версія API
    print("- SIFT: Доступний")
except:
    try:
        sift = cv2.xfeatures2d.SIFT_create()  # Стара версія API
        print("- SIFT: Доступний (через xfeatures2d)")
    except:
        print("- SIFT: Недоступний")

try:
    surf = cv2.xfeatures2d.SURF_create()
    print("- SURF: Доступний")
except:
    print("- SURF: Недоступний")

try:
    orb = cv2.ORB_create()
    print("- ORB: Доступний")
except:
    print("- ORB: Недоступний")

# Перевірка хеш-алгоритмів
print("\nПеревірка хеш-алгоритмів:")
hash_algos = {
    "AverageHash": cv2.img_hash.AverageHash_create,
    "PHash": cv2.img_hash.PHash_create,
    "BlockMeanHash": cv2.img_hash.BlockMeanHash_create,
    "ColorMomentHash": cv2.img_hash.ColorMomentHash_create,
    "MarrHildrethHash": cv2.img_hash.MarrHildrethHash_create,
    "RadialVarianceHash": cv2.img_hash.RadialVarianceHash_create
}

for name, constructor in hash_algos.items():
    try:
        algo = constructor()
        print(f"- {name}: Доступний")
    except:
        print(f"- {name}: Недоступний")

# Базовий приклад використання
print("\nПриклад роботи з зображенням:")
try:
    # Створення тестового зображення
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[50:150, 50:150] = (255, 255, 255)

    # Обчислення хешу зображення
    avg_hash = cv2.img_hash.AverageHash_create()
    img_hash = avg_hash.compute(img)

    print(f"Хеш тестового зображення: {img_hash}")
    print("Базовий тест успішний!")
except Exception as e:
    print(f"Помилка при тестуванні: {e}")