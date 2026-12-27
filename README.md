# Assignment 6: MLP vs. CNN on image classification

In this assignment you train a multilayer perceptron (MLP) and a convolutional neural network (CNN) on the same image classification task, and compare their accuracy, parameter count, training time and typical errors.


**Aim:** Classify the 28×28 grayscale images of the [Fashion-MNIST dataset](https://www.kaggle.com/datasets/zalando-research/fashionmnist) into 10 clothing categories. It is harder than digit recognition, so the advantage of convolutions becomes visible, and it trains in a few minutes on a laptop CPU.

**Libraries:** Python 3.10 or newer, `torch`, `numpy`, `matplotlib`, and on top of what we used last week, also `torchvision`. Optional: `scikit-learn` for the confusion matrix. Install with `pip install torch torchvision numpy matplotlib scikit-learn`. 

This [playground example](https://gitlab.inf.unibz.it/iap2026/playground-convnets) on convolutional networks might be helpful.


## Task 1: Load data (3 points)

The first step is to load the data and prepare it so that both networks can use it. Read the `load_data` function in [starter.py](starter.py), and fill in the gaps marked by `FIXME`. This requires in particular to define a suitable normalization function.

1. The Fashion-MNIST dataset (from `torchvision.datasets.FashionMNIST`) should be loaded with 60,000 training and 10,000 test images.
2. The 60,000 training images should be further split into 50,000 for training and 10,000 for validation, using a fixed random seed.
3. The pixel values should be normalized, with mean and standard deviation computed on the training part only (see also [this blog post about image normalization](https://medium.com/@rohollah2afzali/why-do-we-normalize-images-aa51ec704d86)), and the sets wrapped in `DataLoader`s with batch size 128.
4. Next, plot a grid of 16-20 example images with their class names (see [show_some_images](https://gitlab.inf.unibz.it/iap2026/playground-convnets/-/blob/main/code.py?ref_type=heads#L76)), and count all class frequencies in the training set.
5. Write two or three sentences: Are the classes balanced? Which classes do you expect to be confusable, and why?

Note that the MLP receives each image as a flat vector of 784 values; the CNN receives it as a tensor of shape 1×28×28. This difference should be handled inside the models, not by preparing two separate datasets!


## Task 2: MLP baseline (6 points)

Next, we implement a fully connected network (MLP) and generic training code that Task 3 reuses.

1. Implement `MLP(nn.Module)` with `Flatten`, two hidden layers (256 and 128 units, ReLU) and a 10-unit output layer.
2. Complete `train_one_epoch(model, loader, optimizer, loss_fn)`, which should return the average loss and the fraction of correctly classified images, as well as `evaluate(model, loader, loss_fn)` in [starter.py](starter.py) which returns respective data by evaluating the model on the data in the `loader`. The same functions should work also for the `CNN` model below.
3. Train for 10 epochs with [`Adam`](https://arxiv.org/abs/1412.6980) with learning rate 1e-3, and cross-entropy loss (use the provided `fit` function, which should be applied to both models). Record training and validation loss and accuracy after every epoch.
4. Plot the learning curves (loss and accuracy per epoch, training and validation in one figure, as in [the plot_curves function](https://gitlab.inf.unibz.it/iap2026/playground-convnets/-/blob/main/code.py?ref_type=heads#L87)).
5. Report the number of trainable parameters (see [the count_parameters function](https://gitlab.inf.unibz.it/iap2026/playground-convnets/-/blob/main/code.py?ref_type=heads#L32)), and the total training time.

**Check.** A correct implementation reaches roughly 88 to 90% validation accuracy. If yours is substantially lower, look for a bug, perhaps a missing `optimizer.zero_grad()`, or a ReLU or softmax on the output.


## Task 3: Convolutional neural network (6 points)

Next, we implement a small CNN and train it with exactly the same code, optimizer and number of epochs as the MLP, to see which one works better!

1. Implement `CNN(nn.Module)` with the following architecture:
   - `Conv2d(1, 16, 3, padding=1)`, ReLU, `MaxPool2d(2)`
   - `Conv2d(16, 32, 3, padding=1)`, ReLU, `MaxPool2d(2)`
   - `Flatten`, `Linear(k, 64)`, ReLU, `Linear(64, 10)` (substitute `k` by the appropriate number)
2. Before training, pass one batch through the model and print the tensor shape after every layer, see [here](https://gitlab.inf.unibz.it/iap2026/playground-convnets/-/blob/main/code.py?ref_type=heads#L158). Determine which number `k` has to be chosen for the first linear layer, and explain why.
3. Train, plot the learning curves and report the parameter count and training time as in Task 2.


**Check.** The CNN should reach roughly 90-93% validation accuracy with about 106,000 parameters, compared with about 235,000 for the MLP above.

## Task 4: Fair comparison (7 points)

Now we evaluate both models on the so-far untouched test set!

1. Compute the test accuracy of both models, once, with the weights of the final epoch of the trainings above.
2. Fill in a results table (printed by your code, copied into your `SOLUTION` file):

| Model | Parameters | Training time (s) | Best validation accuracy | Test accuracy |
| --- | --- | --- | --- | --- |
| MLP |  |  |  |  |
| CNN |  |  |  |  |

3. Compute the 10×10 confusion matrix of each model on the test set (with `numpy`, or `sklearn.metrics.confusion_matrix`). You can also display them as [heatmaps](https://gitlab.inf.unibz.it/iap2026/playground-convnets/-/blob/main/code.py?ref_type=heads#L228).
4. Find the three most frequent confusions of each model and show four misclassified test images of each model with true and predicted label.
5. **Robustness experiment.** Shift every test image 3 pixels to the right (for example with `torch.roll(x, shifts=3, dims=-1)`, see the playground code) and evaluate both trained models again, without retraining. Report both accuracies.
6. **Repeatability.** Train each model with three different seeds and report mean and standard deviation of the test accuracy. A difference between models that is smaller than the standard deviation is not evidence of a better model.
7. **Plot the filters** in the first layer of the convolutional network, see the (incomplete) `plot_filters` function in `starter.py`.


## Task 5: Summary report (8 points)

Write a short report in your `SOLUTION` file that answers the following questions with reference to your own numbers and figures.

1. Which model performs better on the test set, and is the difference larger than the seed-to-seed variation from Task 4?
2. How do the two models compare in parameters and training time? Which is more efficient per parameter?
3. Compare the learning curves. Does either model overfit (training accuracy rising while validation accuracy remains the same or decreases)? At which epoch would you stop training?
4. Which classes are confused most often, and do both models make the same mistakes? Give a plausible reason.
5. What happened in the shift experiment, and why? Relate your answer to the structure of an MLP (every pixel has its own weights) and of a CNN (shared filters, pooling).
6. Try to explain for the filters plotted in Task 4.7 which feature they detect!
Why is this harder for later convolution layers?

## Optional Task 6 (1 bonus point)
If you get any clothes or shoes for Christmas, take a picture of it, convert it to 28x28 grayscale, invert it (to get a light item on black background) and try to classify it. Is it recognized?
(Add the pictures to your repo.)


## Submission

- Prepare a `SOLUTION.md` file or similar, and explain which team member(s) worked on which tasks.
- Please include all generated plots (in particular those mentioned in the instructions above).
- In your code, please fix random seeds (`torch.manual_seed`, `numpy.random.seed`) so that your results are reproducible.
