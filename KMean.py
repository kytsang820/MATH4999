from sklearn.cluster import KMeans
import matplotlib.pylab as plt
import time
import numpy as np
from glob import glob
import cv2

image = plt.imread('temp.jpg')

temp = image.reshape((-1,3))

#show the result when k = 5, 10, 15 and their time spent
# fig, ax = plt.subplots(2,2)
# ax[0][0].imshow(image)
# for i in range(3):
#     StartTime = time.time()
#     kmeans = KMeans(n_clusters = 5 * (i + 1))
#     kmeans.fit(temp)

#     segmented_image = kmeans.cluster_centers_[kmeans.labels_]
#     segmented_image = segmented_image.reshape(image.shape)

#     ClusterTime = time.time() - StartTime

#     ax[(i + 1) // 2][(i + 1) % 2].imshow(segmented_image.astype(int))
#     ax[(i + 1) // 2][(i + 1) % 2].set_title(f"Image with K = {5 * (i + 1)}, time spent : {round(ClusterTime, 3)}")
# plt.tight_layout()
# plt.show()

#show the plot of k vs time spent
# K = np.arange(20) + 1
# fig, ax = plt.subplots(5,4)
# TimeSpent = np.empty_like(K, dtype = float)
# for i in K:
#     StartTime = time.time()
#     kmeans = KMeans(n_clusters = i)
#     kmeans.fit(temp)

#     segmented_image = kmeans.cluster_centers_[kmeans.labels_]
#     segmented_image = segmented_image.reshape(image.shape)

#     TimeSpent[i - 1] = time.time() - StartTime
#     ax[(i - 1) // 4][(i - 1) % 4].imshow(segmented_image.astype(int))
#     ax[(i - 1) // 4][(i - 1) % 4].set_title(f"K = {i}")
# plt.tight_layout()
# plt.show()

# plt.plot(K, TimeSpent)
# plt.title("K vs Time spent")
# plt.show()

# print(TimeSpent)

#same as above but with multiple images
X = 1200
Y = 800
ImgDirArr = glob('species/bird/Egret(白鷺)/*.JPG')
ImgArr = np.zeros((len(ImgDirArr), X, Y, 3), dtype = int)
for i in range(len(ImgDirArr)):
    temp = plt.imread(ImgDirArr[i])
    ImgArr[i] = cv2.resize(temp, (Y, X))
print("Finished loading images.")

K = np.arange(20) + 1
TimeSpent = np.empty_like(K, dtype = float)
for i in K:
    print(f"K = {i}")
    StartTime = time.time()
    kmeans = KMeans(n_clusters = i)

    for j in range(np.shape(ImgArr)[0]):
        temp = ImgArr[j].reshape((-1,3))
        kmeans.fit(temp)
        segmented_image = kmeans.cluster_centers_[kmeans.labels_]
        segmented_image = segmented_image.reshape(ImgArr[j].shape)

    TimeSpent[i - 1] = time.time() - StartTime

plt.plot(K, TimeSpent)
plt.title("K vs Time spent")
plt.show()

print(TimeSpent)