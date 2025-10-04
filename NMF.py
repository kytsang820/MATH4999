import numpy as np
from sklearn.decomposition import NMF
import matplotlib.pyplot as plt
from math import sqrt

X = plt.imread("temp.jpg")
model = NMF(n_components=int(sqrt(500)), init='random', random_state=0)
W0 = model.fit_transform(X[:,:,0])
H0 = model.components_
model = NMF(n_components=int(sqrt(500)),init='random', random_state=0)
W1 = model.fit_transform(X[:,:,1])
H1 = model.components_
model = NMF(n_components=int(sqrt(500)),init='random', random_state=0)
W2 = model.fit_transform(X[:,:,2])
H2 = model.components_

W = np.array([W0, W1, W2])
H = np.array([H0, H1, H2])
W = W.astype(int).transpose([2,1,0])
H = H.astype(int).transpose([2,1,0])
print(np.shape(W))
print(np.shape(H))

rev = np.array([np.matmul(H[:,:,0],W[:,:,0]), np.matmul(H[:,:,1],W[:,:,1]), np.matmul(H[:,:,2],W[:,:,2])])

fig, ax = plt.subplots(1,4)
ax[0].imshow(W)
ax[0].set_title("W")
ax[0].axis('off')
ax[1].imshow(H)
ax[1].set_title("H")
ax[1].axis('off')
ax[2].imshow(X)
ax[2].set_title("img")
ax[2].axis('off')
ax[3].imshow(rev.transpose([2,1,0]))
ax[3].set_title("product")
ax[3].axis('off')
plt.show()