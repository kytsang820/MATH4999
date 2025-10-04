from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt

img = plt.imread("temp.jpg")

r = img[:,:,0].copy().astype(float)
g = img[:,:,1].copy().astype(float)
b = img[:,:,2].copy().astype(float)

r /= 255
g /= 255
b /= 255

pca_r = PCA(n_components = 50)
reduced_r = pca_r.fit_transform(r)
pca_g = PCA(n_components = 50)
reduced_g = pca_g.fit_transform(g)
pca_b = PCA(n_components = 50)
reduced_b = pca_b.fit_transform(b)

print(np.unique(reduced_b))

r = pca_r.inverse_transform(reduced_r)
g = pca_g.inverse_transform(reduced_g)
b = pca_b.inverse_transform(reduced_b)

repaired_img = np.array([r,g,b]).transpose([1,2,0])

fig, ax = plt.subplots(1,2)
ax[0].imshow(img)
ax[0].set_title('PCA img')
ax[0].axis('off')
ax[1].imshow(repaired_img)
ax[1].set_title('Repaired img')
ax[1].axis('off')
plt.show()