For Team Fovea deep learning project, we sought out to create a foveated image approximation and reconstruction method. Originally we explored GANS - Generative Adversarial Networks for our reconstruction but after developing our image foveation method, we pursued image generation through auto encoders. This was primarily because autoencoders allowed a more direct method for inducing our foveated images into the model. 

Initially, Dietrich Kruse focused on the method for creating foveat images and Scott McElfresh focused on image reconstruction. Working through the process, we ended up collaborating on both to overcome challenges we were facing individually. 

Program Code Review:

After our library imports, the program starts with our image dataset creation. For our project we used the cat directory  of the Kaggle image library: https://www.kaggle.com/andrewmvd/animal-faces . This directory is comprised of 5153 images of cat faces. 


```python

path = './images/cat/'  # location of our image
rowcol = 64  # pixel dimensions for row and columns of our resized images
training_data = []  # temp list
savepath = './imgdb' # save path for .npy file
'''
# for generating our dataset
for img in os.listdir(path):
    # print(img.title())
    pic = cv2.imread(os.path.join(path, img))  # read the images in the path
    #pic = pic[:, :, ::-1]
    pic = cv2.resize(pic, (rowcol, rowcol))  # resize to square)
    pic = cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)  # convert images to RGB
    training_data.append(pic)  # append dataset

np.save(os.path.join(savepath, 'catcolor.npy'), np.array(training_data))  # save as .npy

X = np.load('./imgdb/catcolor.npy')
print(X.shape)
```
In this section we define our image resize (64x64 pixels), the savepath for our numpy dataset (/imgdb), and create a list to append images to.
Every image in the cat directory is a read in OpenCV, resized to 64 x 64, and gets converted from BGR to RGB (we're using OpenCV to read images but matplotlib.pylot.imshow to display images - the former operates in a BGR color space and the later in an RGB color space). These images are appended to a list and then saved as a numpy array that can be loaded as 'X'. 

Next we define our sparse method that creates our representation of a foveated image. The we define the fovea as the center of each image, perform a log polar transform on the image, record the inverse exponential distribution of pixels across the log polar transformed image, reverse the log polar transfom, and then alter the pixels we recorded. 

```python
def sparse(img, dist_scale):
    # Save Height and Width of Image to variables
    H = len(img[:, 0])
    W = len(img[0, :])

    # Set (x0, y0) to be pixel coordinates of the center of the image
    x0 = W / 2
    y0 = H / 2
    center = (x0, y0)

    # Calculate radius as the distance from the center of the image to the corner.
    r = np.sqrt(x0 ** 2 + y0 ** 2)

    # Initialize Variables
    size = (W, H)

    # Perform Log Polar Transform
    warp = cv2.warpPolar(img, size, center, r, 256)

    # Transform Log Polar back to Cartesian
    warp_recovered = cv2.warpPolar(warp, size, center, r, flags=256 + 16)

    a = dist_scale
    # Calculate y values using inverse exponential equation
    log_dist = np.zeros(len(linear_dist))
    for i in range(len(linear_dist)):
        log_dist[i] = np.exp(-a * linear_dist[i])

```
sparse takes in an image and dist_scale value as inputs. Sparse determines the image size and image center (our fovea). Then a radius is determined as the diagonal to the image corner. The radius is used in our cartesian reconstruction after a log polar transform is performed on the image. We determine the linear distribution across the image and the dist scale is a scaling factor for the distribution which gets transformed into an inverse exponential distribution