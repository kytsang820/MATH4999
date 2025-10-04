import numpy as np
import cv2 as cv

img = cv.imread('DSC_2852(cropped).jpg')
img2 = cv.imread('DSC_4101(cropped).jpg')
# gray= cv.cvtColor(img,cv.COLOR_BGR2GRAY)

img = cv.resize(img, (500,500))
img2 = cv.resize(img2, (500,500))

sift = cv.SIFT_create()
kp = sift.detect(img,None)
sift2 = cv.SIFT_create()
kp2 = sift2.detect(img2,None)

print(kp[0].pt) #get the coordinate of the keypoint

# img=cv.drawKeypoints(img,kp,img)

# cv.imwrite('sift_keypoints.jpg',img)