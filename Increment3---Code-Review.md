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
The method sparse takes in an image and dist_scale value as inputs. Sparse determines the image size and image center (our fovea). Then a radius is determined as the diagonal to the image corner. The radius is used in our cartesian reconstruction after a log polar transform is performed on the image. We determine the linear distribution across the image and the dist scale is a scaling factor for the distribution which gets transformed into an inverse exponential distribution.

In an ideal application, we would only be rendering the logarithmic distribution of an image and then process the remaining pixels with an algorithm, ideally resulting in rendering speed increase. That is the whole concept in a nutshell. We weren't able to develop this full system so we do an approximation where instead, we record the colors of our original image and fill the inverse log distribution randomly with those colors. Earlier in development, we were replacing those pixels with white, but the reconstruction used those values and generated images were very light. 

![light_reconstruction](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/light.png?raw=true "light_reconstruction")


```python
 # Deepcopy warped image to preserve original
    warp_sparse = deepcopy(warp)

    columns = W
    rows = H

   # Loop through num_pixels
    pix = []
    for x in range(rows):
        for y in range(columns):
            px = img[y, x]
            tempix = []
        for x in px:
            tempix.append(x)
        pix.append(tempix)

    # create our color set
    colorset = []
    for x in pix:
        if x not in colorset:
            colorset.append(x)

    pixrange = len(pix)
```
This section loops through the image and creates a list of the RGB values of each pixel. Next we get the pixels that would have been removed with our log distribution and their indices. Finally those pixels are replaced with the color values recorded in our color array list. To convert the RGB values to an integer, this formula is used:

   rgb = 65536 * red + 256 * green + blue

```python
    #print(random.randrange(0,pixrange,1))
    # Loop through columns of warped image
    for i in range(columns - 1):

        # Get desired number of pixels to replace based on exponential distribution
        num_pixels = round(rows - (rows * log_dist[i]))

        # Generate array of random pixel indices with length num_pixels
        random_pixels = np.round(random.sample(range(rows), k=num_pixels)).astype('int')


        # Convert desired pixels to colors from original image
        for j in range(len(random_pixels) - 1):
            pixInd = random.randrange(0, pixrange, 1)
            red = pix[pixInd][0]
            green = pix[pixInd][1]
            blue = pix[pixInd][2]
            rgb = 65536 * red + 256 * green + blue
            warp_sparse[random_pixels[j], i] = rgb

    # Recover image from sparse warp
    sparse_recovered = cv2.warpPolar(warp_sparse, size, center, r, flags=256 + 16)

    return sparse_recovered
```